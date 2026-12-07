"""Evaluate PHP's released depth student on a motion set, as a baseline.

PHP releases a student policy as two ONNX files, ``depth_backbone.onnx`` and
``student.onnx``; ``svm download php-student`` fetches them. Like
SuperVisualMimic's vision interface it reads a depth image, a direction command
and proprioception and never the reference, so it is scored the same way: see
``evaluate.py``.

The files are read as weights and rebuilt as torch modules, which runs every
clip in one batch. Observations and actions follow PHP's
``DepthDistillationPolicy``. The robot is the env's: PHP's joint order, default
pose and PD gains are checked against it, and only the action scale differs.

PHP trained the student with the robot's limbs in view, depth noise and an
image 3 to 4 control steps late. The defaults here give it the same, each by
SuperVisualMimic's model of it; ``--sees-robot False --depth-noise False
--depth-lag "(0,0)"`` give it the analytic image of the terrain alone, clean
and on time. The student also reads the simulator's true state.

  svm baseline php-student                        the held-out clips, variant 8
  svm baseline php-student --clips php5 --commander.enabled True

PHP's student was trained on steps and 76 cm climbs, at a scale and cost its
authors do not publish: on the sixteen-kind set it marks scope, not a
comparison of methods.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import mjlab
import numpy as np
import onnx
import torch
import torch.nn as nn
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.torch import configure_torch_backends
from onnx import numpy_helper
from onnx.reference import ReferenceEvaluator
from tensordict import TensorDict

from supervisualmimic import paths
from supervisualmimic.scripts.common import expand_motion_file
from supervisualmimic.scripts.evaluate import (
  RolloutConfig,
  Steering,
  evaluate_clips,
  make_env,
  make_steering,
)
from supervisualmimic.tasks import MAIN_TASK
from supervisualmimic.tasks.sensing import SensorFeed
from supervisualmimic.terrain.command import TerrainMotionCommand, heading_of
from supervisualmimic.terrain.depth import DepthCamera, DepthCameraCfg
from supervisualmimic.terrain.depth_noise import EPISODE_NOISE_DIM, DepthNoiseCfg
from supervisualmimic.terrain.mesh_depth import MeshRobotCamera

_OBS_DIM = 140


def default_student_dir() -> Path:
  """Where ``svm download php-student`` puts PHP's two ONNX files."""
  return paths.external_dir() / "php_student"


_GRAVITY = (0.0, 0.0, -1.0)
_ACTION_LIMIT = 100.0
"""PHP clips the student's raw actions to this magnitude."""


@dataclass(kw_only=True)
class PhpStudentConfig(RolloutConfig):
  student_dir: str | None = None
  """Directory holding PHP's ``depth_backbone.onnx`` and ``student.onnx``.
  Without it, where ``svm download php-student`` puts them."""
  task: str = MAIN_TASK
  depth_lag: tuple[int, int] = (3, 4)
  """Inclusive range of control steps by which the student's depth image is
  late, drawn for every image."""
  sees_robot: bool = True
  """Whether the robot's own limbs are in the student's depth image."""
  depth_noise: bool = True
  """Whether the image carries a real camera's noise."""
  mesh_robot: bool = False
  """With the limbs in view: ray-cast them as their meshes, one robot at a time
  on the CPU, in place of capsules. PHP trained the student on meshes."""


def _read_onnx(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
  """Weights and metadata of an ONNX file."""
  model = onnx.load(str(path))
  weights = {
    init.name: torch.from_numpy(numpy_helper.to_array(init).copy())
    for init in model.graph.initializer
  }
  return weights, {prop.key: prop.value for prop in model.metadata_props}


class PhpStudent(nn.Module):
  """PHP's depth backbone and student actor, rebuilt from their ONNX files."""

  def __init__(self, student_dir: Path) -> None:
    super().__init__()
    weights, _ = _read_onnx(student_dir / "depth_backbone.onnx")
    # PHP's DepthOnlyFCBackbone58x87Small.
    self.backbone = nn.Sequential(
      nn.Conv2d(1, 16, 5, stride=2, padding=2),
      nn.ELU(),
      nn.Conv2d(16, 32, 3, stride=2, padding=1),
      nn.ELU(),
      nn.Conv2d(32, 64, 3, stride=2, padding=1),
      nn.ELU(),
      nn.AdaptiveAvgPool2d(1),
      nn.Flatten(),
      nn.Linear(64, 32),
      nn.ELU(),
    )
    self.backbone.load_state_dict(
      {name.removeprefix("image_compression."): w for name, w in weights.items()}
    )

    weights, self.metadata = _read_onnx(student_dir / "student.onnx")
    weights = {name.removeprefix("_actor."): w for name, w in weights.items()}
    layers: list[nn.Module] = []
    for index in sorted(
      int(name.split(".")[0]) for name in weights if "weight" in name
    ):
      if layers:
        layers.append(nn.ELU())
      out_features, in_features = weights[f"{index}.weight"].shape
      layers.append(nn.Linear(in_features, out_features))
    self.actor = nn.Sequential(*layers)
    self.actor.load_state_dict(weights)
    self._check_against_onnx(student_dir)

  def values(self, key: str) -> list[float]:
    """A per-joint list of the student's metadata."""
    return [float(value) for value in self.metadata[key].split(",")]

  def _check_against_onnx(self, student_dir: Path) -> None:
    """The rebuilt modules have to reproduce the two graphs."""
    rng = np.random.default_rng(0)
    depth = rng.uniform(-0.5, 0.5, size=(1, 58, 87)).astype(np.float32)
    obs = rng.normal(size=(1, _OBS_DIM)).astype(np.float32)
    backbone = ReferenceEvaluator(str(student_dir / "depth_backbone.onnx"))
    actor = ReferenceEvaluator(str(student_dir / "student.onnx"))
    latent = backbone.run(None, {"depth_image": depth})[0]
    time_step = np.zeros((1, 1), dtype=np.float32)
    action = actor.run(None, {"obs": obs, "time_step": time_step})[0]
    with torch.no_grad():
      latent_error = self.backbone(torch.from_numpy(depth)[:, None]).numpy() - latent
      action_error = self.actor(torch.from_numpy(obs)).numpy() - action
    if np.abs(latent_error).max() > 1e-4 or np.abs(action_error).max() > 1e-3:
      raise ValueError(
        f"{student_dir}: the rebuilt student differs from its ONNX files"
      )


class PhpStudentPolicy:
  """PHP's student driving the env's robot. It reads the simulator's state, not
  the env's observation groups."""

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    student: PhpStudent,
    camera: DepthCamera,
    depth_lag: tuple[int, int] = (0, 0),
    hold: Steering | None = None,
  ) -> None:
    command = env.command_manager.get_term("motion")
    if not isinstance(command, TerrainMotionCommand):
      raise ValueError("PHP's student needs an env with box terrain")
    self._env = env
    self._command = command
    self._robot = robot = env.scene["robot"]
    self._student = student
    self._camera = camera
    self._torso = robot.body_names.index(student.metadata["anchor_body_name"])
    self._gravity = torch.tensor(_GRAVITY, device=env.device).expand(env.num_envs, 3)

    # The student commands joint targets around its default pose, and so does
    # the env's action term: an env action is the student's action rescaled.
    term = env.action_manager.get_term("joint_pos")
    self._check_robot(student, term._offset[0])
    scale = torch.tensor(student.values("action_scale"), device=env.device)
    self._to_env_action = scale / term._scale[0]

    self._feed = SensorFeed(depth_lag, EPISODE_NOISE_DIM)
    self._hold = hold
    self._last_action = torch.zeros(env.num_envs, len(scale), device=env.device)
    self.depth_image: torch.Tensor | None = None

  def _check_robot(self, student: PhpStudent, action_offset: torch.Tensor) -> None:
    """The env's robot has to be the one the student was trained on."""
    robot, model = self._robot, self._env.sim.mj_model
    joint_names = student.metadata["joint_names"].split(",")
    if list(robot.joint_names) != joint_names:
      raise ValueError("the env's joints are not the student's, in its order")
    default = torch.tensor(student.values("default_joint_pos"))
    if (robot.data.default_joint_pos[0].cpu() - default).abs().max() > 1e-3:
      raise ValueError("the env's default pose is not the student's")
    if (action_offset.cpu() - default).abs().max() > 1e-3:
      raise ValueError("the env's actions are not offsets from the default pose")
    gains = {
      model.actuator(i).name.split("/")[-1]: (
        model.actuator_gainprm[i, 0],
        -model.actuator_biasprm[i, 2],
      )
      for i in range(model.nu)
    }
    for name, kp, kd in zip(
      joint_names, student.values("kp"), student.values("kd"), strict=True
    ):
      # The metadata keeps three decimals.
      if abs(gains[name][0] - kp) > 2e-3 or abs(gains[name][1] - kd) > 2e-3:
        raise ValueError(f"{name}: the env's PD gains are not the student's")

  def reset(self) -> None:
    self._feed.clear()
    if self._hold is not None:
      self._hold.reset()
    self._last_action.zero_()
    self.depth_image = None

  def __call__(self, obs: TensorDict) -> torch.Tensor:
    data, command = self._robot.data, self._command
    root_pos = data.root_link_pos_w - self._env.scene.env_origins
    aux_state = torch.cat([root_pos, data.root_link_quat_w], dim=-1)
    self._feed.advance(aux_state, data.joint_pos)
    seen_aux, seen_joints, episode_noise = self._feed.read()
    image = self._camera(seen_aux, seen_joints, command.terrain_ids, episode_noise)
    cfg = self._camera.cfg
    depth = image.view(-1, 1, cfg.height, cfg.width)
    self.depth_image = depth[:, 0]
    direction = command.direction[command.time_steps]
    if self._hold is not None:
      yaw = heading_of(command.robot_anchor_quat_w)
      direction = self._hold(direction, yaw, image, seen_aux, seen_joints)
    student_obs = torch.cat(
      [
        self._last_action,
        data.root_link_ang_vel_b,
        data.joint_pos - data.default_joint_pos,
        data.joint_vel,
        quat_apply_inverse(data.body_link_quat_w[:, self._torso], self._gravity),
        direction,
        self._student.backbone(depth),
      ],
      dim=-1,
    )
    action = self._student.actor(student_obs).clamp(-_ACTION_LIMIT, _ACTION_LIMIT)
    self._last_action = action
    return action * self._to_env_action


def evaluate_php_student(task_id: str, cfg: PhpStudentConfig) -> dict:
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  if cfg.motion_file is None:
    cfg.motion_file = paths.clips(cfg.clips, "test")
    paths.require_clips(cfg.motion_file)
  student_dir = Path(cfg.student_dir or default_student_dir()).expanduser()
  if not (student_dir / "student.onnx").is_file():
    raise SystemExit(
      f"[ERROR] PHP's student is not in {student_dir}.\n"
      "        Fetch it with `uv run svm download php-student`."
    )
  student = PhpStudent(student_dir).to(device).eval()

  env, deviation_rules = make_env(
    task_id,
    expand_motion_file(cfg.motion_file),
    cfg,
    follows_reference=False,
    device=device,
  )
  base_env = env.unwrapped
  command = cast(TerrainMotionCommand, base_env.command_manager.get_term("motion"))
  # The default camera is PHP's.
  camera_cfg = DepthCameraCfg(
    sees_robot=cfg.sees_robot, noise=DepthNoiseCfg(enabled=cfg.depth_noise)
  )
  camera_type = MeshRobotCamera if cfg.mesh_robot else DepthCamera
  camera = camera_type(base_env, command.terrain_table, camera_cfg)
  hold = make_steering(base_env, cfg)
  policy = PhpStudentPolicy(base_env, student, camera, cfg.depth_lag, hold)
  header = {
    "interface": "vision",
    "policy": "php_student",
    "sees_robot": cfg.sees_robot,
    "mesh_robot": cfg.mesh_robot,
    "depth_noise": cfg.depth_noise,
    "depth_lag": list(cfg.depth_lag),
    "commander": cfg.commander.enabled,
  }
  return evaluate_clips(env, policy, cfg, deviation_rules, header)


def main(argv: list[str] | None = None) -> None:
  cfg = tyro.cli(
    PhpStudentConfig, args=argv, description=__doc__, config=mjlab.TYRO_FLAGS
  )
  evaluate_php_student(cfg.task, cfg)


if __name__ == "__main__":
  main()
