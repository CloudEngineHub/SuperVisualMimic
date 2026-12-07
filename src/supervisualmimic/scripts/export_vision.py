"""Export a depth policy so that it runs outside the training simulator.

  svm export --checkpoint-dir logs/SuperVisualMimic-G1/<run> --out deploy/<name>

The flags are those of ``svm eval``. Written to ``--out``:

  model.mjb    the compiled MuJoCo model of the evaluation env: the robot, the
               ground and the pool of boxes, as one env has them
  policy.onnx  ``(history, depth, command) -> action`` for one robot
  meta.json    what the model file does not say: how an action becomes joint
               targets, where the proprioception is read, the camera and the
               capsules that stand in for the robot's limbs in its image
  trace.npz    the first ``--trace-steps`` control steps of the clips in the
               training simulator, to check a runner against: the state the
               policy acted on, what it was given and what it answered
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn as nn
from tensordict import TensorDict

from supervisualmimic.models import HistoryGoalEncoder, MultiEncoderAE
from supervisualmimic.scripts.common import parse_checkpoint_config
from supervisualmimic.scripts.evaluate import (
  EvaluateConfig,
  Policy,
  evaluate_clips,
  load_policy,
)
from supervisualmimic.terrain.body_shape import fit_body_capsules
from supervisualmimic.terrain.boxes import padding_boxes
from supervisualmimic.terrain.command import DIRECTION_TURN_RATE, TerrainMotionCommand
from supervisualmimic.terrain.depth import DepthCamera
from supervisualmimic.terrain.depth_noise import DepthNoiseCfg
from supervisualmimic.terrain.obstacles import BOX_POOL_SIZE, box_name

COMMAND_NAMES = (
  "stand",
  "walk forward",
  "walk left 45",
  "walk left 90",
  "walk right 45",
  "walk right 90",
  "run forward",
  "run left 45",
  "run left 90",
  "run right 45",
  "run right 90",
  "backward",
  "unused",
  "unused",
  "unused",
)


@dataclass
class ExportConfig(EvaluateConfig):
  out: str = "deploy"
  """Directory the files are written to."""
  trace_steps: int = 250
  """Control steps of every clip that go into the trace."""


class VisionPolicy(nn.Module):
  """The actor behind its vision interface, as one network."""

  def __init__(self, actor: MultiEncoderAE) -> None:
    super().__init__()
    encoder = actor.encoders["vision"]
    assert isinstance(encoder, HistoryGoalEncoder)
    self.obs_normalizer = actor.obs_normalizer
    self.encoder = encoder
    self.decoder = actor.decoder

  def forward(
    self, history: torch.Tensor, depth: torch.Tensor, command: torch.Tensor
  ) -> torch.Tensor:
    """``history`` (B, frames, obs), newest last; ``depth`` (B, pixels) in the
    camera's scale; ``command`` (B, directions) one-hot."""
    history = self.obs_normalizer(history)
    goal = torch.cat([depth, command], dim=-1)
    latent = torch.tanh(self.encoder(goal, history))
    return self.decoder(torch.cat([latent, history.flatten(start_dim=1)], dim=-1))


class _Traced:
  """A policy that keeps what it was given and what it answered."""

  def __init__(self, policy: Policy, clean_camera: DepthCamera, steps: int) -> None:
    self._policy = policy
    self._camera = clean_camera
    self._steps = steps
    self.log: dict[str, list[np.ndarray]] = {}
    self.depth_image: torch.Tensor | None = None

  def reset(self) -> None:
    self._policy.reset()

  def _record(self, **values: Any) -> None:
    for key, value in values.items():
      array = torch.as_tensor(value).detach().cpu().numpy().copy()
      self.log.setdefault(key, []).append(array)

  def __call__(self, obs: TensorDict) -> torch.Tensor:
    inner: Any = self._policy
    env, command = inner._env, inner._command
    assert isinstance(command, TerrainMotionCommand)
    frames = command.time_steps.clone()
    action = self._policy(obs)
    self.depth_image = self._policy.depth_image
    if len(self.log.get("action", ())) >= self._steps:
      return action
    representation = inner._wm.representation
    full_state = obs["full_state"]
    joints = representation.joint_pos(representation.represent(full_state))
    aux = representation.extract_aux_state(full_state)
    data = env.sim.data
    if not self.log:
      model = env.sim.model
      self._record(
        boxes=command.boxes, mocap_pos=data.mocap_pos, mocap_quat=data.mocap_quat
      )
      self._record(geom_size=model.geom_size)
    assert self._policy.depth_image is not None
    self._record(
      qpos=data.qpos,
      qvel=data.qvel,
      ctrl=data.ctrl,
      actor_obs=obs["actor"],
      depth_seen=self._policy.depth_image.flatten(start_dim=1),
      depth_clean=self._camera(aux, joints, command.terrain_ids),
      command=command.direction[frames].argmax(dim=-1),
      frame=frames,
      action=action,
    )
    return action


def _world(value: Any, count: int) -> np.ndarray:
  """The first world's copy of a model field, which the env may hold per world."""
  array = torch.as_tensor(value).detach().cpu().numpy()
  return array[0] if array.shape[0] != count or array.ndim == 3 else array


def _nominal_model(env: Any) -> mujoco.MjModel:
  """The compiled model with the first env's values of the fields that the
  randomization events write per env."""
  model = copy.copy(env.sim.mj_model)
  model.geom_friction[:] = _world(env.sim.model.geom_friction, model.ngeom)
  model.body_ipos[:] = _world(env.sim.model.body_ipos, model.nbody)
  return model


def _meta(env: Any, model: mujoco.MjModel, cfg: ExportConfig) -> dict:
  robot = env.scene["robot"]
  joint_ids = [int(j) for j in robot.indexing.joint_ids]
  actuator_of = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
  term = env.action_manager.get_term("joint_pos")
  body_ids = [int(b) for b in robot.indexing.body_ids]

  def body(name: str) -> int:
    (found,) = [b for b in body_ids if model.body(b).name.split("/")[-1] == name]
    return found

  camera = cfg.runner.tasks.vision.camera
  camera_body = body(camera.body)
  capsules = (
    fit_body_capsules(model, [b for b in body_ids if b != camera_body])
    if camera.sees_robot
    else None
  )
  boxes = [model.body(f"{box_name(slot)}/box").id for slot in range(BOX_POOL_SIZE)]
  return {
    "mujoco": mujoco.__version__,
    "control_dt": env.step_dt,
    "decimation": env.cfg.decimation,
    "joint_names": list(robot.joint_names),
    "joint_qpos_adr": [int(model.jnt_qposadr[j]) for j in joint_ids],
    "joint_dof_adr": [int(model.jnt_dofadr[j]) for j in joint_ids],
    "joint_actuator": [actuator_of[j] for j in joint_ids],
    "default_joint_pos": robot.data.default_joint_pos[0].tolist(),
    # The gains of the position actuators, for the motors of the real robot.
    "stiffness": [float(model.actuator_gainprm[actuator_of[j], 0]) for j in joint_ids],
    "damping": [float(-model.actuator_biasprm[actuator_of[j], 2]) for j in joint_ids],
    "action_scale": term._scale[0].tolist(),
    "root_body": body("pelvis"),
    "gyro_adr": int(model.sensor("robot/imu_ang_vel").adr[0]),
    "obs_terms": list(env.observation_manager.active_terms["actor"]),
    "obs_dim": int(env.observation_manager.group_obs_dim["actor"][0]),
    "history_length": cfg.runner.history_length,
    "camera": {
      "body": camera_body,
      "pos": list(camera.pos),
      "pitch": camera.pitch,
      "height": camera.height,
      "width": camera.width,
      "focal": list(camera.focal),
      "center": list(camera.center),
      "near": camera.near,
      "far": camera.far,
      "lag": list(cfg.runner.tasks.vision.lag),
    },
    "capsules": None
    if capsules is None
    else {
      "bodies": capsules.bodies,
      "start": capsules.start.tolist(),
      "end": capsules.end.tolist(),
      "radius": capsules.radius.tolist(),
    },
    "boxes": {
      "bodies": boxes,
      "mocap": [int(model.body_mocapid[b]) for b in boxes],
      "geoms": [int(model.body_geomadr[b]) for b in boxes],
      "parked": padding_boxes(1)[0].tolist(),
    },
    "commands": list(COMMAND_NAMES),
    "command_turn_rate": list(DIRECTION_TURN_RATE),
  }


def export(task_id: str, cfg: ExportConfig) -> None:
  if cfg.interface != "vision":
    raise ValueError("only a policy with the vision interface can be exported")
  out = Path(cfg.out).expanduser()
  out.mkdir(parents=True, exist_ok=True)
  env, policy, deviation_rules, header = load_policy(task_id, cfg)
  base_env = env.unwrapped
  inner: Any = policy

  model = _nominal_model(base_env)
  mujoco.mj_saveModel(model, str(out / "model.mjb"))
  meta = _meta(base_env, model, cfg) | {"task": task_id, "evaluation": header}

  network = VisionPolicy(copy.deepcopy(inner._actor).cpu().eval()).eval()
  camera = cfg.runner.tasks.vision.camera
  samples = (
    torch.zeros(1, meta["history_length"], meta["obs_dim"]),
    torch.zeros(1, camera.height * camera.width),
    torch.zeros(1, len(COMMAND_NAMES)),
  )
  torch.onnx.export(
    network,
    samples,
    str(out / "policy.onnx"),
    export_params=True,
    opset_version=18,
    input_names=["history", "depth", "command"],
    output_names=["action"],
    dynamic_axes={},
    dynamo=False,
  )

  command = base_env.command_manager.get_term("motion")
  assert isinstance(command, TerrainMotionCommand)
  clean = DepthCamera(
    base_env, command.terrain_table, replace(camera, noise=DepthNoiseCfg())
  )
  traced = _Traced(policy, clean, cfg.trace_steps)
  names = list(command.motion.motion_names)
  meta["trace_clips"] = names[: env.num_envs]
  evaluate_clips(env, traced, cfg, deviation_rules, header)
  np.savez_compressed(
    out / "trace.npz", **{key: np.stack(value) for key, value in traced.log.items()}
  )
  (out / "meta.json").write_text(json.dumps(meta, indent=1))
  print(f"[INFO] Exported to {out}")


def main(argv: list[str] | None = None) -> None:
  task, cfg = parse_checkpoint_config(ExportConfig, argv, __doc__)
  export(task, cfg)


if __name__ == "__main__":
  main()
