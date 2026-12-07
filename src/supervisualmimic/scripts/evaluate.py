"""Evaluate a trained policy on every clip of a set, in the training simulator.

  svm eval --checkpoint-dir logs/<task>/<run>
  svm eval --checkpoint-dir logs/<task>/<run>/snapshots/50000
  svm eval --checkpoint-dir <run> --commander.enabled True --video-dir videos

The model is built from ``run.json`` of the checkpoint's run, so no flag has to
repeat how it was trained; ``--recipe <name>`` says it for a checkpoint that
has none. Without ``--motion-file`` the clips are the held-out part of
``--clips``, played on terrain variant 8, which training never uses.

Each clip plays once from its first frame with nominal physics: foot friction
1.0, no domain randomization and no proprioceptive noise. A tracker
(``--interface motion``) fails a clip when the rollout triggers a training
termination (anchor height or tilt) and succeeds when it reaches the clip's
last frame. A clip's normalized return is the undiscounted reward sum of the
episode over the largest value that sum can take for the clip.

``--interface vision`` evaluates the depth-and-direction policy, which does not
see the reference. Its episodes run to the end of the clip whatever happens, and
a clip counts as completed when the robot ends it where the reference does:
within the training termination thresholds of the reference's final height and
tilt and within ``--goal-radius`` of its final position. ``strayed`` counts the
clips on which a training termination rule was broken at any step, which is the
failure criterion the tracker is held to, and ``lost`` the clips that end with
one broken. Each clip's final ``distance`` is saved, so completion can be
recomputed for another radius. Position error builds up over a clip, so two
errors that do not are saved too, averaged over the clip: ``heading_error``, the
angle between the robot's heading and the reference's, and ``velocity_error``,
the distance between their velocities along the ground. For clips long enough
to cross several obstacles, ``on_course`` is the share of the clip the robot
spends within ``--course-radius`` of the reference at its height and tilt.

On clips with box terrain the obstacles are scored by themselves, as PHP scores
its policy: ``obstacles`` is how many the reference crosses and ``crossed`` how
many of them the robot crossed (see ``supervisualmimic.terrain.crossing``);
``crossed_mask`` says which, bit ``m`` for the ``m``-th obstacle of the clip. The
summary counts the clips on which the robot crossed them all, and those on which
it was also on its feet at the end, which is to say not ``lost``.

By default the policy gets its clip's direction commands by the clock, as they
were recorded. ``--commander.enabled True`` gives them as a person steering the
robot would, by where the robot is (see ``supervisualmimic.terrain.commander``). The
robot is then scored against the point of the reference's path it has reached,
not against where the reference is at that time, and has ``time_limit`` times
the clip's length to reach the end. A clip it does not reach the end of is not
``finished``: its ``distance`` is then to the point it got to, not to the end.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, NamedTuple, Protocol, cast

import mediapy as media
import mjlab.tasks  # noqa: F401
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand, _resolve_motion_file
from mjlab.tasks.tracking.tracking_env_cfg import VELOCITY_RANGE
from mjlab.utils.lab_api.math import quat_error_magnitude, yaw_quat
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from PIL import Image, ImageDraw, ImageFont
from tensordict import TensorDict

from supervisualmimic import recipes
from supervisualmimic.models import MultiEncoderAE
from supervisualmimic.runners.run_config import (
  check_representation_matches,
  load_runner_cfg,
)
from supervisualmimic.runners.runner import (
  WorldModel,
  build_actor,
  build_world_model,
)
from supervisualmimic.scripts.common import (
  CheckpointConfig,
  expand_motion_file,
  parse_checkpoint_config,
)
from supervisualmimic.tasks.action_delay import DELAY_EVENT, delay_actions
from supervisualmimic.tasks.sensing import SensorFeed
from supervisualmimic.tasks.task_spec import (
  SenseGoal,
  build_actor_obs_td,
  make_sensor_feed,
)
from supervisualmimic.terrain.boxes import padding_boxes
from supervisualmimic.terrain.command import (
  DIRECTION_DIM,
  TerrainMotionCommand,
  TerrainMotionCommandCfg,
  heading_of,
)
from supervisualmimic.terrain.commander import Commander, CommanderCfg
from supervisualmimic.terrain.crossing import CrossingCfg, Crossings, find_obstacles
from supervisualmimic.terrain.depth import DepthCamera, DepthCameraCfg
from supervisualmimic.terrain.mesh_depth import MeshRobotCamera
from supervisualmimic.terrain.obstacles import BOX_POOL_SIZE, box_entity_cfgs
from supervisualmimic.utils.wandb_artifacts import download_model_dir


@dataclass
class RolloutConfig:
  """How clips are played and scored, whatever policy drives the robot."""

  motion_file: str | None = None
  """Clips to evaluate: a path, a glob, a comma list or a packed directory.
  Without it, the held-out part of ``clips``."""
  clips: str = recipes.DEFAULT_CLIPS
  """A clip set in ``data/``: its ``test`` part is evaluated."""
  variant: int = recipes.HELD_OUT_VARIANT
  """Terrain variant every clip is played on, of the ten a clip comes with.
  Training uses 0 to 7; 8 and 9 are never seen."""
  goal_radius: float = 0.5
  """Without the reference: how close to the reference's final position, in
  metres along the ground, the robot has to end a clip to complete it."""
  course_radius: float = 1.0
  """Without the reference: how close to the reference, in metres along the
  ground, the robot is on its course."""
  crossing: CrossingCfg = field(default_factory=CrossingCfg)
  """Without the reference: when a robot has crossed an obstacle."""
  max_envs: int = 4096
  """Clips simulated at once; larger motion sets run in chunks of this size."""
  box_shift: float = 0.0
  """Metres every box is moved along the reference's direction of travel: the
  obstacle comes later (positive) or sooner than the reference expects."""
  box_height_scale: float = 1.0
  """Factor on every box's height."""
  box_pool: int = BOX_POOL_SIZE
  """Boxes an env can hold. Courses longer than those of training bring more
  boxes than its pool of 16; the spare ones are parked underground."""
  push_speed: float = 0.0
  """Pushes every 1 to 3 s: the root's velocity jumps by up to this many m/s
  sideways and forward, and on the other axes in the proportions of mjlab's
  tracking task, whose pushes are 0.5. 0 gives no pushes."""
  action_lag: int = 0
  """Physics steps by which every joint target reaches the motors late (see
  ``tasks/action_delay.py``); the control step has ``decimation`` of them."""
  nominal_sim: bool = True
  """Foot friction 1.0 and no domain randomization. False keeps the training
  randomization ranges."""
  device: str | None = None
  output_file: str | None = None
  """Optional JSON path for the summary and the per-clip results."""
  commander: CommanderCfg = field(default_factory=CommanderCfg)
  """Without the reference: give the direction commands by where the robot is on
  the reference's path, as a person steering it would, not by the clock."""
  path_file: str | None = None
  """Without the reference: optional ``.npz`` path for the path of every clip,
  one ``(steps, 7)`` array per clip name: per step the robot's position along
  the ground and the reference's, then the robot's heading and the
  reference's, in metres and radians, and the frame of the clip the reference
  is at, which with the commander is the point the robot has reached."""
  video_dir: str | None = None
  """Optional directory for one ``<clip>.mp4`` per clip. The camera follows the
  robot and the translucent robot is the reference motion. A policy that reads a
  depth image has it inset in the top-right corner. One encoder stays open per
  running clip, so keep ``max_envs`` modest on large motion sets."""
  video_stride: int = 2
  """Control steps per video frame: 2 gives 25 fps at the 50 Hz control rate."""
  video_width: int = 1280
  video_height: int = 720


@dataclass
class EvaluateConfig(RolloutConfig, CheckpointConfig):
  wandb_path: str | None = None
  """In place of ``checkpoint_dir``, a W&B run ``entity/project/run_id``: loads
  its config and its latest checkpoint."""
  interface: Literal["auto", "motion", "vision"] = "auto"
  """Which of the actor's encoders drives the robot: ``vision`` reads the depth
  image and the direction command, ``motion`` the reference (the tracker).
  ``auto`` is ``vision`` for a policy that has it."""
  hide_boxes: bool = False
  """Vision interface: the camera sees bare ground although the boxes are still
  there, which shows how much the policy relies on its depth image."""
  mesh_robot: bool = False
  """Vision interface with the robot in view: its bodies are ray-cast as their
  meshes, one robot at a time on the CPU, in place of the capsules of training.
  This shows what the capsules cost; it is slow."""


class _EnvRenderer(OffscreenRenderer):
  """Offscreen renderer that frames one chosen env per image."""

  def image(self, env: ManagerBasedRlEnv, env_id: int) -> np.ndarray:
    self._env_ids = (env_id,)
    self.update(env.sim.data, debug_vis_callback=env.update_visualizers)
    return self.render()


class _DepthInset:
  """Puts the depth image a policy acts on in the top-right corner of its video
  frame: near is bright, far is dark, and one depth pixel is one square block."""

  _CAPTION = "depth image the policy sees"

  def __init__(
    self, image_shape: tuple[int, int], frame_shape: tuple[int, int]
  ) -> None:
    frame_height, frame_width = frame_shape
    # A third of the frame's height, as far as the frame's width allows.
    self._zoom = max(
      1,
      min(frame_height // (3 * image_shape[0]), frame_width // (2 * image_shape[1])),
    )
    self._margin = margin = max(4, frame_height // 45)
    self._border = max(1, self._zoom // 2)
    width = self._zoom * image_shape[1] + 2 * self._border
    self._left = max(0, frame_width - margin - width)

    # The caption is drawn once, centred under the image.
    font = ImageFont.load_default(size=max(10, frame_height // 36))
    _, _, right, bottom = font.getbbox(self._CAPTION)
    gap = margin // 4
    strip = Image.new("L", (width, int(bottom) + 2 * gap), 0)
    start = (max(0, (width - int(right)) // 2), gap)
    ImageDraw.Draw(strip).text(start, self._CAPTION, 255, font)
    self._caption = np.repeat(np.asarray(strip)[..., None], 3, axis=-1)

  def tiles(self, depth_image: torch.Tensor) -> np.ndarray:
    """Depth images (N, h, w) in the camera's ``[-0.5, 0.5]`` scale as RGB tiles
    (N, H, W, 3): the image in a white frame over the caption."""
    shade = ((0.5 - depth_image).clamp(0.0, 1.0) * 255.0).to(torch.uint8)
    shade = shade.repeat_interleave(self._zoom, 1).repeat_interleave(self._zoom, 2)
    b = self._border
    image = torch.nn.functional.pad(shade, (b, b, b, b), value=255)
    image = image[..., None].expand(-1, -1, -1, 3).cpu().numpy()
    caption = np.broadcast_to(self._caption, (image.shape[0], *self._caption.shape))
    return np.concatenate([image, caption], axis=1)

  def paste(self, frame: np.ndarray, tile: np.ndarray) -> None:
    """Write ``tile`` into ``frame``, cut to what fits."""
    region = frame[self._margin :, self._left :][: tile.shape[0], : tile.shape[1]]
    region[:] = tile[: region.shape[0], : region.shape[1]]


class _ClipRecorder:
  """Writes the rollout of each env to its own MP4."""

  def __init__(self, env: ManagerBasedRlEnv, cfg: RolloutConfig) -> None:
    assert cfg.video_dir is not None
    self._env = env
    self.directory = Path(os.path.expanduser(cfg.video_dir))
    self.directory.mkdir(parents=True, exist_ok=True)
    self._stride = cfg.video_stride
    self._shape = (cfg.video_height, cfg.video_width)
    self._fps = 1.0 / (env.step_dt * cfg.video_stride)
    viewer_cfg = replace(
      env.cfg.viewer,
      width=cfg.video_width,
      height=cfg.video_height,
      max_extra_envs=0,
    )
    self._renderer = _EnvRenderer(
      model=env.sim.mj_model,
      cfg=viewer_cfg,
      scene=env.scene,
      sim_model=env.sim.model,
      expanded_fields=env.sim.expanded_fields,
    )
    self._renderer.initialize()
    self._writers: dict[int, media.VideoWriter] = {}
    self._inset: _DepthInset | None = None

  def start(self, names: Sequence[str]) -> None:
    """Open one video for each of the first ``len(names)`` envs."""
    for env_id, name in enumerate(names):
      writer = media.VideoWriter(
        self.directory / f"{name}.mp4", shape=self._shape, fps=self._fps
      )
      self._writers[env_id] = writer.__enter__()

  def capture(
    self, step: int, done: torch.Tensor, depth_image: torch.Tensor | None = None
  ) -> None:
    """Add the current frame of every env still running; finish the others.
    ``depth_image`` (num_envs, height, width), the image the policy acts on in
    this frame, is inset in it."""
    finished = done.nonzero().flatten().tolist()
    for env_id in finished:
      writer = self._writers.pop(env_id, None)
      if writer is not None:
        writer.close()
    if step % self._stride != 0 or not self._writers:
      return
    tiles = None
    if depth_image is not None:
      if self._inset is None:
        image_shape = (depth_image.shape[1], depth_image.shape[2])
        self._inset = _DepthInset(image_shape, self._shape)
      tiles = self._inset.tiles(depth_image)
    for env_id, writer in self._writers.items():
      frame = self._renderer.image(self._env, env_id)
      if tiles is not None:
        assert self._inset is not None
        self._inset.paste(frame, tiles[env_id])
      writer.add_image(frame)

  def finish(self) -> None:
    for writer in self._writers.values():
      writer.close()
    self._writers.clear()

  def close(self) -> None:
    self.finish()
    self._renderer.close()


def _disable_randomization(env_cfg: ManagerBasedRlEnvCfg) -> None:
  """Foot friction 1.0, no CoM offset and no encoder bias in every env. The
  events stay in the config: the world model's sim context is read from them."""
  events = env_cfg.events
  events["foot_friction"].params["ranges"] = (1.0, 1.0)
  events["base_com"].params["ranges"] = {axis: (0.0, 0.0) for axis in range(3)}
  events["encoder_bias"].params["bias_range"] = (0.0, 0.0)


def _count_clips(motion_file: str | list[str]) -> int:
  files = _resolve_motion_file(motion_file)
  if len(files) == 1 and os.path.isdir(files[0]):
    return len(np.load(os.path.join(files[0], "motion_ends.npy")))
  return len(files)


def _reset_to_frames(
  env: ManagerBasedRlEnv, command: MotionCommand, frames: torch.Tensor
) -> None:
  """Put env ``i`` on the exact reference state at ``frames[i]``. This is
  ``MotionCommand.reset_to_frame`` with one frame per env."""
  env_ids = torch.arange(env.num_envs, device=env.device)
  motion = command.motion
  command.set_time_steps(env_ids, frames)
  command._write_reference_state_to_sim(
    env_ids,
    motion.root_pos_w[frames] + env.scene.env_origins,
    motion.root_quat_w[frames],
    motion.root_lin_vel_w[frames],
    motion.root_ang_vel_w[frames],
    motion.joint_pos[frames],
    motion.joint_vel[frames],
  )
  if isinstance(command, TerrainMotionCommand):
    command.sync_terrain(env_ids)
  env.scene.write_data_to_sim()
  env.sim.forward()
  env.sim.sense()
  command.update_relative_body_poses()
  env.observation_manager.compute(update_history=True)


_PATH_CHUNK = 1 << 17
"""Reference frames whose bodies are computed at once."""


def _reference_paths(
  command: MotionCommand, first_frames: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """The path of the reference's anchor along the ground from each of
  ``first_frames`` (B,) to the end of its clip, in the env's own frame: the
  positions (B, T, 2) and headings (B, T) in radians, padded with each clip's
  last, and the frame counts (B,)."""
  motion = command.motion
  clips = torch.searchsorted(motion.motion_ends, first_frames, right=True)
  ends = motion.motion_ends[clips]
  lengths = ends - first_frames
  steps = torch.arange(int(lengths.max()), device=first_frames.device)
  frames = torch.minimum(first_frames[:, None] + steps, ends[:, None] - 1)
  anchor = command.motion_anchor_body_index
  path, heading = [], []
  for chunk in frames.flatten().split(_PATH_CHUNK):
    body_pos, body_quat = motion.body_state(chunk)[:2]
    path.append(body_pos[:, anchor, :2])
    heading.append(heading_of(body_quat[:, anchor]))
  shape = frames.shape
  return torch.cat(path).view(*shape, 2), torch.cat(heading).view(shape), lengths


class _Deviation:
  """How far each env's robot is from its hidden reference, by the rules that
  end a training episode, and which obstacles of its clip it has crossed."""

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    rules: dict,
    cfg: RolloutConfig,
    crossings: Crossings | None = None,
  ) -> None:
    self._env = env
    self._command = cast(MotionCommand, env.command_manager.get_term("motion"))
    self._first_frames = self._command.time_steps.clone()
    self._rules = rules
    self._goal_radius = cfg.goal_radius
    self._course_radius = cfg.course_radius
    self.crossings = crossings
    self.strayed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    self.off = self.strayed.clone()
    self.distance = torch.zeros(env.num_envs, device=env.device)
    # Sums over the recorded steps, and their count.
    self._heading = torch.zeros(env.num_envs, device=env.device)
    self._velocity = torch.zeros(env.num_envs, device=env.device)
    self._off_steps = torch.zeros(env.num_envs, device=env.device)
    self._on_course_steps = torch.zeros(env.num_envs, device=env.device)
    self._steps = torch.zeros(env.num_envs, device=env.device)
    self._path: list[torch.Tensor] | None = [] if cfg.path_file else None

  def update(self, active: torch.Tensor) -> None:
    """Record the current state of the ``active`` envs."""
    off = torch.zeros_like(active)
    for rule in self._rules.values():
      off |= rule.func(self._env, **rule.params)
    command = self._command
    offset = command.anchor_pos_w[:, :2] - command.robot_anchor_pos_w[:, :2]
    self.strayed |= active & off
    self.off = torch.where(active, off, self.off)
    self.distance = torch.where(active, offset.norm(dim=-1), self.distance)
    heading = quat_error_magnitude(
      yaw_quat(command.anchor_quat_w), yaw_quat(command.robot_anchor_quat_w)
    )
    velocity = command.anchor_lin_vel_w[:, :2] - command.robot_anchor_lin_vel_w[:, :2]
    self._heading += torch.where(active, heading, 0.0)
    self._velocity += torch.where(active, velocity.norm(dim=-1), 0.0)
    self._off_steps += active & off
    near = offset.norm(dim=-1) < self._course_radius
    self._on_course_steps += active & ~off & near
    self._steps += active
    if self.crossings is not None:
      origins = self._env.scene.env_origins[:, :2]
      self.crossings.update(command.robot_anchor_pos_w[:, :2] - origins, active)
    if self._path is not None:
      row = [
        command.robot_anchor_pos_w[:, :2],
        command.anchor_pos_w[:, :2],
        heading_of(command.robot_anchor_quat_w).unsqueeze(-1),
        heading_of(command.anchor_quat_w).unsqueeze(-1),
        (command.time_steps - self._first_frames).unsqueeze(-1),
      ]
      self._path.append(torch.cat(row, dim=-1).cpu())

  @property
  def path(self) -> torch.Tensor | None:
    """The recorded steps (steps, num_envs, 7): the robot's position along the
    ground, the reference's, the robot's heading, the reference's and the
    frame of its clip the reference is at. None unless paths are kept."""
    return None if self._path is None else torch.stack(self._path)

  @property
  def completed(self) -> torch.Tensor:
    """Whether the last recorded state is where the reference was."""
    return ~self.off & (self.distance < self._goal_radius)

  @property
  def stray_share(self) -> torch.Tensor:
    """Share of the recorded steps at which the robot was off the reference's
    height or tilt: small for one that is briefly early or late over an
    obstacle, large for one that fell."""
    return self._off_steps / self._steps.clamp(min=1.0)

  @property
  def on_course(self) -> torch.Tensor:
    """Share of the recorded steps at which the robot was near the reference
    along the ground, at its height and tilt."""
    return self._on_course_steps / self._steps.clamp(min=1.0)

  @property
  def heading_error(self) -> torch.Tensor:
    """Angle in radians between the robot's heading and the reference's,
    averaged over the recorded steps."""
    return self._heading / self._steps.clamp(min=1.0)

  @property
  def velocity_error(self) -> torch.Tensor:
    """Distance in m/s between the robot's velocity along the ground and the
    reference's, averaged over the recorded steps."""
    return self._velocity / self._steps.clamp(min=1.0)


def _swap_camera(
  sense_goal: SenseGoal,
  env: ManagerBasedRlEnv,
  camera_cfg: DepthCameraCfg,
  hide_boxes: bool,
  mesh_robot: bool,
) -> SenseGoal:
  """``sense_goal`` with the depth image of another camera in place of its own:
  one that sees bare ground where the boxes are, or the robot as its meshes."""
  command = env.command_manager.get_term("motion")
  assert isinstance(command, TerrainMotionCommand)
  table = command.terrain_table
  if hide_boxes:
    table = padding_boxes(table.shape[1], table.device).expand_as(table).contiguous()
  camera_type = MeshRobotCamera if mesh_robot else DepthCamera
  camera = camera_type(env, table, camera_cfg)

  def sense(motion_times, aux_state, joint_pos, terrain_ids, episode_noise):
    goal = sense_goal(motion_times, aux_state, joint_pos, terrain_ids, episode_noise)
    goal[:, : camera.num_pixels] = camera(
      aux_state, joint_pos, terrain_ids, episode_noise
    )
    return goal

  return sense


class Steering(Protocol):
  """Gives a policy its direction commands in place of the clip's."""

  def reset(self) -> None:
    """Forget the previous rollout; the env has just been put on its clips."""

  def __call__(
    self,
    direction: torch.Tensor,
    yaw: torch.Tensor,
    depth: torch.Tensor,
    aux_state: torch.Tensor,
    joint_pos: torch.Tensor,
  ) -> torch.Tensor:
    """The one-hot commands (B, DIRECTION_DIM) to give in place of the clip's
    ``direction``, for robots heading ``yaw`` (B,) radians whose camera shows
    ``depth`` (B, num_pixels) from root pose ``aux_state`` and ``joint_pos``."""
    ...


class Operator:
  """The commander at the controls of an env's robots. Besides giving their
  commands it keeps each env's reference at the point of the route its robot
  has reached: the robot is scored against that point, and the episode ends
  when it reaches the route's end."""

  def __init__(
    self, env: ManagerBasedRlEnv, cfg: CommanderCfg, crossing: CrossingCfg
  ) -> None:
    command = env.command_manager.get_term("motion")
    if not isinstance(command, TerrainMotionCommand):
      raise ValueError("the commander needs an env with direction commands")
    self._env = env
    self._command = command
    self._commander = Commander(cfg, env.step_dt, env.device)
    self._commands = command.direction.argmax(dim=-1)
    self._gap = round(crossing.gap / env.step_dt)
    self._first = torch.zeros_like(command.time_steps)
    self._ended = torch.zeros_like(command.time_steps, dtype=torch.bool)

  def reset(self) -> None:
    command = self._command
    self._first = first = command.time_steps.clone()
    path, heading, lengths = _reference_paths(command, first)
    steps = torch.arange(path.shape[1], device=first.device)
    frames = first[:, None] + torch.minimum(steps, lengths[:, None] - 1)
    obstacles = find_obstacles(path, lengths, command.boxes, self._gap)
    commands = self._commands[frames]
    self._commander.reset(path, heading, commands, lengths, obstacles)
    self._ended = torch.zeros_like(first, dtype=torch.bool)

  def __call__(
    self,
    direction: torch.Tensor,
    yaw: torch.Tensor,
    depth: torch.Tensor | None = None,
    aux_state: torch.Tensor | None = None,
    joint_pos: torch.Tensor | None = None,
  ) -> torch.Tensor:
    command, commander = self._command, self._commander
    origins = self._env.scene.env_origins[:, :2]
    frame, index = commander(command.robot_anchor_pos_w[:, :2] - origins, yaw)
    # An env whose robot has reached the end starts another clip by itself.
    driven = ~self._ended
    frames = torch.where(driven, self._first + frame, command.time_steps)
    command.set_time_steps(slice(None), frames)
    command.update_relative_body_poses()
    self._ended |= frame >= commander.last
    held = torch.nn.functional.one_hot(index, DIRECTION_DIM).to(direction.dtype)
    return torch.where(driven[:, None], held, direction)


class _TrackingError:
  """How far the robot's bodies are from the reference's, averaged over the
  steps of a clip: ``body_global`` where they are in the world, ``body_local``
  with the reference moved onto the robot's anchor, both in metres, and
  ``joint`` the joint angles in radians."""

  def __init__(self, command: MotionCommand) -> None:
    self._command = command
    zeros = torch.zeros(command.num_envs, device=command.device)
    self._sums = {"body_global": zeros.clone(), "body_local": zeros.clone()}
    self._sums["joint"] = zeros.clone()
    self._steps = zeros.clone()

  def update(self, active: torch.Tensor) -> None:
    command = self._command
    robot = command.robot_body_pos_w
    errors = {
      "body_global": (robot - command.body_pos_w).norm(dim=-1).mean(dim=-1),
      "body_local": (robot - command.body_pos_relative_w).norm(dim=-1).mean(dim=-1),
      "joint": (command.robot_joint_pos - command.joint_pos).abs().mean(dim=-1),
    }
    for name, error in errors.items():
      self._sums[name] += torch.where(active, error, 0.0)
    self._steps += active

  def means(self) -> dict[str, torch.Tensor]:
    return {
      f"{name}_error": total / self._steps.clamp_min(1.0)
      for name, total in self._sums.items()
    }


class _Vision(NamedTuple):
  """What the actor's vision interface needs to drive the robot."""

  sense_goal: SenseGoal
  feed: SensorFeed
  """What the camera reads of the robot: its state some steps ago."""
  image_shape: tuple[int, int]
  """Height and width of the depth image that opens the sensed goal."""
  hold: Steering | None = None
  """Gives the direction commands that close the sensed goal, when set."""


class Policy(Protocol):
  """What drives the robot: a map from the env's observations to an action."""

  depth_image: torch.Tensor | None
  """The depth image (num_envs, height, width) behind the last action, in the
  camera's ``[-0.5, 0.5]`` scale. None for a policy without a camera."""

  def reset(self) -> None:
    """Forget the previous rollout; the env has just been put on its clips."""

  def __call__(self, obs: TensorDict) -> torch.Tensor: ...


class _ActorPolicy:
  """The trained actor behind one of its interfaces: the motion interface reads
  the reference, and with ``vision`` the vision interface drives instead."""

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    actor: MultiEncoderAE,
    wm: WorldModel,
    vision: _Vision | None = None,
  ) -> None:
    self._env = env
    self._command = cast(MotionCommand, env.command_manager.get_term("motion"))
    self._actor = actor
    self._wm = wm
    self._vision = vision
    self._sim_ctx: torch.Tensor | None = None
    self._history: torch.Tensor | None = None
    self.depth_image: torch.Tensor | None = None

  def reset(self) -> None:
    self._sim_ctx = self._wm.sim_context.read(self._env)
    self._history = None
    self.depth_image = None
    if self._vision is not None:
      self._vision.feed.clear()
      if self._vision.hold is not None:
        self._vision.hold.reset()

  def __call__(self, obs: TensorDict) -> torch.Tensor:
    representation = self._wm.representation
    proprio = representation.actor_obs_mode == "proprio"
    rep_state = representation.represent(obs["full_state"])
    sensor = representation.compute_actor_sensor(
      rep_state, self._sim_ctx, sim_actor_obs=obs["actor"] if proprio else None
    )
    # A fresh window repeats the first frame, like the training reset padding.
    if self._history is None:
      self._history = sensor.unsqueeze(1).repeat(1, self._actor.history_length, 1)
    else:
      self._history = torch.cat([self._history[:, 1:], sensor.unsqueeze(1)], dim=1)
    if self._vision is None:
      goal = {"motion": representation.extract_actor_goal(obs["goal"])}
    else:
      command = self._command
      assert isinstance(command, TerrainMotionCommand)
      sense_goal, feed, (height, width), hold = self._vision
      feed.advance(
        representation.extract_aux_state(obs["full_state"]),
        representation.joint_pos(rep_state),
      )
      seen_aux, seen_joints, episode_noise = feed.read()
      sensed = sense_goal(
        command.time_steps, seen_aux, seen_joints, command.terrain_ids, episode_noise
      )
      if hold is not None:
        image, direction = sensed[:, : height * width], sensed[:, height * width :]
        yaw = heading_of(command.robot_anchor_quat_w)
        direction[:] = hold(direction, yaw, image, seen_aux, seen_joints)
      goal = {"vision": sensed}
      self.depth_image = sensed[:, : height * width].view(-1, height, width)
    return self._actor(build_actor_obs_td(goal, self._history))


def _rollout(
  env: RslRlVecEnvWrapper,
  policy: Policy,
  first_frames: torch.Tensor,
  limits: torch.Tensor,
  cfg: RolloutConfig,
  recorder: _ClipRecorder | None = None,
  deviation_rules: dict | None = None,
) -> dict[str, torch.Tensor]:
  """Play every env from ``first_frames`` to the end of its first episode, or
  for the ``limits`` (num_envs,) steps it has to get there.

  Returns, per env, whether it ``failed``, its ``return`` (reward sum) and its
  ``steps``. An env that has finished keeps stepping but is not scored.
  ``recorder`` films each env until its episode ends.

  A policy that tracks the reference fails when a termination ends the episode.
  One that does not see the reference runs on an env without those terminations:
  ``deviation_rules`` holds them, a clip fails unless the robot completes it,
  and ``strayed``, ``stray_share`` (the share of its steps off the reference's
  height or tilt), ``on_course`` (the share within ``cfg.course_radius`` of it
  and on them), ``lost`` (off them at the end), the final ``distance`` and the
  clip's mean ``heading_error`` and ``velocity_error`` are returned too, with
  whether the env ``finished`` its clip within its steps, and with
  ``cfg.path_file`` the ``path`` (steps, num_envs, 7) of ``_Deviation``.

  Over box terrain either policy is also scored on the clip's ``obstacles`` and
  how many the robot ``crossed``. A tracker's terminations are on height and
  tilt: one that stops in front of a box its reference vaults does not fail,
  and this is where it shows.
  """
  base_env = env.unwrapped
  command = cast(MotionCommand, base_env.command_manager.get_term("motion"))
  num_envs, device = env.num_envs, base_env.device

  done = torch.zeros(num_envs, dtype=torch.bool, device=device)
  finished = torch.zeros(num_envs, dtype=torch.bool, device=device)
  terminated = torch.zeros(num_envs, dtype=torch.bool, device=device)
  returns = torch.zeros(num_envs, device=device)
  steps = torch.zeros(num_envs, dtype=torch.long, device=device)

  deviation: _Deviation | None = None
  with torch.inference_mode():
    env.reset()
    _reset_to_frames(base_env, command, first_frames)
    obs = env.get_observations()
    policy.reset()
    crossings = None
    if isinstance(command, TerrainMotionCommand):
      path, _, lengths = _reference_paths(command, first_frames)
      gap = round(cfg.crossing.gap / base_env.step_dt)
      obstacles = find_obstacles(path, lengths, command.boxes, gap)
      crossings = Crossings(obstacles, command.boxes, cfg.crossing.beyond)
    if deviation_rules is not None:
      deviation = _Deviation(base_env, deviation_rules, cfg, crossings)
    tracking = _TrackingError(command)

    for step in range(int(limits.max())):
      # The policy acts first, so that a frame shows the image it acted on.
      action = policy(obs)
      tracking.update(~done)
      if recorder is not None:
        recorder.capture(step, done, policy.depth_image)
      if deviation is not None:
        deviation.update(~done)
      elif crossings is not None:
        origins = base_env.scene.env_origins[:, :2]
        crossings.update(command.robot_anchor_pos_w[:, :2] - origins, ~done)
      obs, rewards, dones, _ = env.step(action)

      active = ~done
      returns += torch.where(active, rewards, 0.0)
      steps += active
      ended = active & dones.bool()
      terminated |= ended & base_env.termination_manager.terminated
      finished |= ended
      done |= ended | (steps >= limits)
      if done.all():
        break

  if recorder is not None:
    recorder.finish()
  # An env that ran out of steps did not reach its clip's last frame.
  result = {"failed": terminated | ~finished, "return": returns, "steps": steps}
  result.update(tracking.means())
  if deviation is not None:
    result["failed"] |= ~deviation.completed
    result["finished"] = finished
    result["strayed"] = deviation.strayed
    result["stray_share"] = deviation.stray_share
    result["on_course"] = deviation.on_course
    result["lost"] = deviation.off
    result["distance"] = deviation.distance
    result["heading_error"] = deviation.heading_error
    result["velocity_error"] = deviation.velocity_error
    if (path := deviation.path) is not None:
      result["path"] = path
  if crossings is not None:
    result["obstacles"] = crossings.count
    result["crossed"] = crossings.crossed
    result["crossed_mask"] = crossings.crossed_mask
  return result


def make_steering(env: ManagerBasedRlEnv, cfg: RolloutConfig) -> Steering | None:
  """What gives a vision policy its direction commands in place of the clip's:
  ``cfg``'s commander, or nothing."""
  if not cfg.commander.enabled:
    return None
  return Operator(env, cfg.commander, cfg.crossing)


def make_env(
  task_id: str,
  motion_file: str | list[str],
  cfg: RolloutConfig,
  follows_reference: bool,
  device: str,
) -> tuple[RslRlVecEnvWrapper, dict | None]:
  """One env per clip of ``motion_file``, up to ``cfg.max_envs``.

  A policy that does not see the reference is not held to it step by step: its
  episodes run to the clip's end, and the termination rules that would end them
  are returned to be scored instead.
  """
  env_cfg = load_env_cfg(task_id, play=True)
  command_cfg = env_cfg.commands["motion"]
  assert isinstance(command_cfg, MotionCommandCfg)
  command_cfg.motion_file = motion_file
  if isinstance(command_cfg, TerrainMotionCommandCfg):
    command_cfg.variants = (cfg.variant,)
    command_cfg.box_shift = cfg.box_shift
    command_cfg.box_height_scale = cfg.box_height_scale
    if cfg.box_pool > command_cfg.box_pool_size:
      env_cfg.scene.entities.update(box_entity_cfgs(cfg.box_pool))
      command_cfg.box_pool_size = cfg.box_pool
  if cfg.nominal_sim:
    _disable_randomization(env_cfg)
  if cfg.action_lag > 0:
    lag = (cfg.action_lag, cfg.action_lag)
    if DELAY_EVENT in env_cfg.events:
      env_cfg.events[DELAY_EVENT].params["lag_range"] = lag
    else:
      # A policy trained without delay: its world model reads no lag.
      delay_actions(env_cfg, lag, event="action_lag_test")
  if cfg.push_speed > 0.0:
    scale = cfg.push_speed / VELOCITY_RANGE["x"][1]
    env_cfg.events["push_robot"] = EventTermCfg(
      func=envs_mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(1.0, 3.0),
      params={
        "velocity_range": {
          axis: (lo * scale, hi * scale) for axis, (lo, hi) in VELOCITY_RANGE.items()
        }
      },
    )
  deviation_rules = None
  if not follows_reference:
    deviation_rules = {
      name: env_cfg.terminations.pop(name) for name in ("anchor_pos", "anchor_ori")
    }
    # Nor is it held to the reference's place along the ground.
    env_cfg.terminations.pop("anchor_far", None)
  env_cfg.scene.num_envs = min(_count_clips(motion_file), cfg.max_envs)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
  return env, deviation_rules


def evaluate_clips(
  env: RslRlVecEnvWrapper,
  policy: Policy,
  cfg: RolloutConfig,
  deviation_rules: dict | None,
  header: dict,
) -> dict:
  """Play every clip of the env's motion set once with ``policy``, print the
  summary and return it with the per-clip results after the ``header`` entries.
  Closes the env."""
  base_env = env.unwrapped
  device = base_env.device
  command = cast(MotionCommand, base_env.command_manager.get_term("motion"))
  motion = command.motion
  ends = motion.motion_ends
  starts = torch.cat([ends.new_zeros(1), ends[:-1]])
  frames = ends - starts
  num_clips, num_envs = ends.numel(), env.num_envs
  max_step_reward = base_env.step_dt * sum(
    term.weight for term in env.cfg.rewards.values() if term.weight > 0.0
  )

  names = motion.motion_names
  recorder = _ClipRecorder(base_env, cfg) if cfg.video_dir is not None else None

  chunks: list[dict[str, torch.Tensor]] = []
  paths: dict[str, np.ndarray] = {}
  num_failed = 0
  print(f"[INFO] Evaluating {num_clips} clips, {num_envs} at a time")
  for lo in range(0, num_clips, num_envs):
    clip_ids = torch.arange(lo, min(lo + num_envs, num_clips), device=device)
    count = clip_ids.numel()
    # A short last chunk replays its first clip in the spare envs, unscored.
    slots = torch.cat([clip_ids, clip_ids[:1].expand(num_envs - count)])
    if recorder is not None:
      recorder.start(names[lo : lo + count])
    limits = frames[slots]
    if cfg.commander.enabled:
      limits = (limits * cfg.commander.time_limit).ceil().long()
    chunk = _rollout(env, policy, starts[slots], limits, cfg, recorder, deviation_rules)
    if (path := chunk.pop("path", None)) is not None:
      for slot, clip in enumerate(clip_ids.tolist()):
        paths[names[clip]] = path[: int(chunk["steps"][slot]), slot].numpy()
    chunks.append({key: value[:count] for key, value in chunk.items()})
    num_failed += int(chunks[-1]["failed"].sum())
    note = f", {num_failed} failed" if deviation_rules is None else ""
    print(f"[INFO] {lo + count}/{num_clips} clips played{note}")
  if recorder is not None:
    recorder.close()
    print(f"[INFO] Videos saved to {recorder.directory}")
  env.close()
  scores = {key: torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]}
  failed, returns, steps = (
    scores.pop("failed"),
    scores.pop("return"),
    scores.pop("steps"),
  )

  # An episode from the first frame takes one step per frame: the step scored
  # against the clip's last frame ends it.
  full_steps = frames
  normalized = returns / (max_step_reward * full_steps)
  failed_ids = failed.nonzero().flatten().tolist()
  results = {
    **header,
    "variant": cfg.variant,
    "num_clips": num_clips,
    "failed": len(failed_ids),
    "failed_clips": [names[i] for i in failed_ids],
    "normalized_return": normalized.mean().item(),
    "normalized_return_frame_weighted": (
      returns.sum() / (max_step_reward * full_steps.sum())
    ).item(),
    "per_clip": {
      name: {
        "failed": bool(f),
        "normalized_return": r,
        "steps": s,
        "full_steps": n,
      }
      for name, f, r, s, n in zip(
        names,
        failed.tolist(),
        normalized.tolist(),
        steps.tolist(),
        full_steps.tolist(),
        strict=True,
      )
    },
  }
  # The other per-clip scores: the crossings, and those of a policy that does
  # not see the reference.
  for key, values in scores.items():
    for name, value in zip(names, values.tolist(), strict=True):
      results["per_clip"][name][key] = value
  if "strayed" in scores:
    results["strayed"] = int(scores["strayed"].sum())
    results["lost"] = int(scores["lost"].sum())
    results["unfinished"] = int((~scores["finished"]).sum())
    results["median_distance"] = scores["distance"].median().item()
    results["median_heading_error"] = scores["heading_error"].median().item()
    results["median_velocity_error"] = scores["velocity_error"].median().item()
    results["mean_on_course"] = scores["on_course"].mean().item()
  for name in ("body_global_error", "body_local_error", "joint_error"):
    results[f"mean_{name}"] = scores[name].mean().item()
  if "obstacles" in scores:
    has_obstacles = scores["obstacles"] > 0
    crossed_all = has_obstacles & (scores["crossed"] == scores["obstacles"])
    results["clips_with_obstacles"] = int(has_obstacles.sum())
    results["crossed_all"] = int(crossed_all.sum())
    # A tracker that was not on its feet at the end has failed.
    down = scores["lost"] if "lost" in scores else failed
    results["crossed_all_on_feet"] = int((crossed_all & ~down).sum())

  print("\n" + "=" * 60)
  print(f"  clips:                     {num_clips}")
  if "strayed" not in results:
    print(f"  failed:                    {results['failed']}")
  else:
    # A policy that does not see the reference "fails" a clip that it does not
    # end where the reference does; its score is the crossings below.
    print(
      f"  ended off the reference's end: {results['failed']}"
      f" (over {cfg.goal_radius:g} m away, or lost)"
    )
    print(f"  strayed from reference:    {results['strayed']}")
    print(f"  lost at the end:           {results['lost']}")
    if cfg.commander.enabled:
      print(f"  out of time before the end: {results['unfinished']}")
    print(f"  median final distance:     {results['median_distance']:.2f} m")
    print(f"  median heading error:      {results['median_heading_error']:.3f} rad")
    print(f"  median velocity error:     {results['median_velocity_error']:.3f} m/s")
    print(f"  mean share on course:      {results['mean_on_course']:.3f}")
  if results.get("clips_with_obstacles"):
    print(f"  clips with obstacles:      {results['clips_with_obstacles']}")
    print(f"  crossed them all:          {results['crossed_all']}")
    print(f"  and on its feet at the end: {results['crossed_all_on_feet']}")
  print(
    f"  mean body error:           {results['mean_body_global_error']:.3f} m in the"
    f" world, {results['mean_body_local_error']:.3f} m about the anchor"
  )
  print(f"  normalized return (clips): {results['normalized_return']:.4f}")
  print(
    f"  normalized return (frames): {results['normalized_return_frame_weighted']:.4f}"
  )
  worst = normalized.argsort()[:10].tolist()
  print("  lowest normalized return:")
  off = "off end" if "strayed" in results else "FAILED"
  for i in worst:
    mark = off if failed[i] else "ok"
    print(
      f"    {normalized[i].item():.4f}  {mark:<7}  {names[i]} "
      f"({steps[i].item()}/{full_steps[i].item()} steps)"
    )
  print("=" * 60)
  if results.get("clips_with_obstacles"):
    print(
      f"[INFO] Score: {results['crossed_all_on_feet']} of"
      f" {results['clips_with_obstacles']} clips with obstacles crossed, the robot"
      " on its feet at the end"
    )

  if cfg.path_file and paths:
    path_file = Path(os.path.expanduser(cfg.path_file))
    path_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path_file, **paths)  # type: ignore[arg-type]
  if cfg.output_file:
    output_path = Path(os.path.expanduser(cfg.output_file))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2))
    print(f"[INFO] Results saved to {output_path}")
  return results


def load_policy(
  task_id: str, cfg: EvaluateConfig
) -> tuple[RslRlVecEnvWrapper, Policy, dict | None, dict]:
  """The env of ``cfg``'s clips and the checkpoint's policy behind the chosen
  interface, with the termination rules to score instead of enforce and the
  header that describes the setup in a results file."""
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  if (cfg.wandb_path is None) == (cfg.checkpoint_dir is None):
    raise ValueError("pass exactly one of --wandb-path and --checkpoint-dir")

  if cfg.wandb_path is not None:
    import wandb

    print(f"[INFO] Connecting to W&B run: {cfg.wandb_path}")
    run = wandb.Api().run(cfg.wandb_path)
    runner_cfg = load_runner_cfg(run.config)
    model_dir = download_model_dir(run)
  else:
    assert cfg.checkpoint_dir is not None
    runner_cfg = cfg.runner
    if "MaxCoord" in task_id and runner_cfg.representation == "gencoord":
      runner_cfg.representation = "maxcoord"
    model_dir = Path(os.path.expanduser(cfg.checkpoint_dir))
  check_representation_matches(task_id, runner_cfg.representation)
  if cfg.interface == "auto":
    cfg.interface = "vision" if runner_cfg.tasks.vision.enabled else "motion"

  if cfg.motion_file is None:
    raise ValueError("pass --motion-file")
  motion_file = expand_motion_file(cfg.motion_file)

  env, deviation_rules = make_env(
    task_id,
    motion_file,
    cfg,
    follows_reference=cfg.interface == "motion",
    device=device,
  )
  base_env = env.unwrapped

  wm = build_world_model(runner_cfg, env, device)
  wm.load_bundle(torch.load(model_dir / "world_model.pt", map_location=device))
  actor = build_actor(runner_cfg, wm, device, env=env)
  actor.set_slot_mix({cfg.interface: 1.0})
  actor.load_state_dict(torch.load(model_dir / "actor.pt", map_location=device))
  actor.eval()
  vision = None
  camera_cfg = runner_cfg.tasks.vision.camera
  if cfg.interface == "vision":
    spec = next(ts for ts in actor.task_specs if ts.name == "vision")
    sense_goal, feed = spec.sense_goal, make_sensor_feed([spec])
    assert sense_goal is not None and feed is not None
    if cfg.hide_boxes or cfg.mesh_robot:
      sense_goal = _swap_camera(
        sense_goal, base_env, camera_cfg, cfg.hide_boxes, cfg.mesh_robot
      )
    image_shape = (camera_cfg.height, camera_cfg.width)
    vision = _Vision(sense_goal, feed, image_shape, make_steering(base_env, cfg))

  header = {
    "interface": cfg.interface,
    "hide_boxes": cfg.hide_boxes,
    "sees_robot": camera_cfg.sees_robot,
    "mesh_robot": cfg.mesh_robot,
    "depth_noise": camera_cfg.noise.enabled,
    "depth_lag": list(runner_cfg.tasks.vision.lag),
    "commander": cfg.commander.enabled,
  }
  return env, _ActorPolicy(base_env, actor, wm, vision), deviation_rules, header


def evaluate(task_id: str, cfg: EvaluateConfig) -> dict:
  env, policy, deviation_rules, header = load_policy(task_id, cfg)
  return evaluate_clips(env, policy, cfg, deviation_rules, header)


def main(argv: list[str] | None = None) -> None:
  task, cfg = parse_checkpoint_config(EvaluateConfig, argv, __doc__)
  evaluate(task, cfg)


if __name__ == "__main__":
  main()
