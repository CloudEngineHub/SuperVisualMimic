"""Play clips with an exported depth policy in plain MuJoCo.

``svm export`` takes the policy and the model out of the training simulator,
which is MuJoCo-Warp on the GPU. This script runs them in MuJoCo's
own engine on the CPU, with nothing of the training code between the simulator
and the policy: the proprioception, the depth image and the joint targets are
built here from the simulator's state alone. Clips are scored as ``evaluate.py``
scores a policy that does not see the reference, with commands by the clock.

  svm sim2sim --deploy deploy/<name>

plays the held-out clips of ``--clips``, or those of ``--motion-file``.

``--check-trace`` compares this runner with the trace the export recorded in
the training simulator instead: observation, image, action and joint targets on
the recorded states, and how fast the two simulators part from one state under
the same actions.
"""

from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
import torch
import tyro

from supervisualmimic.paths import DEFAULT_CLIPS, held_out_clips
from supervisualmimic.terrain.boxes import pad_boxes
from supervisualmimic.terrain.crossing import CrossingCfg, Crossings, find_obstacles
from supervisualmimic.terrain.depth_noise import (
  EPISODE_NOISE_DIM,
  DepthNoise,
  DepthNoiseCfg,
  image_offset,
)

_NO_HIT = 1.0e3
"""Distance reported along a ray that meets nothing."""
_VISUAL_GROUP = 2
"""Geom group of the robot's visual meshes."""


@dataclass
class Sim2SimConfig:
  deploy: str
  """Directory written by ``svm export``."""
  motion_file: str | None = None
  """Glob of the clips to play. Without it, the held-out part of ``clips``."""
  clips: str = DEFAULT_CLIPS
  """A clip set in ``data/``."""
  variant: int = 8
  """Terrain variant every clip is played on; training never uses 8 and 9."""
  robot_in_image: Literal["capsules", "meshes", "none"] = "capsules"
  """How the robot's own limbs get into its depth image: as the capsules of
  training, ray-cast as the model's geoms, or not at all."""
  noise: bool = True
  """Whether the image has the camera noise the policy was trained with."""
  foot_friction: float | None = None
  """Friction of the robot's feet; the exported model's when None."""
  gain_scale: float = 1.0
  """Factor on the stiffness and damping of every actuator."""
  payload: float = 0.0
  """Kilograms added to the body the camera rides on, the torso."""
  action_delay: int = 0
  """Control steps by which the joint targets reach the actuators late."""
  timestep: float | None = None
  """Physics step in seconds; the control step stays what it was."""
  elliptic: bool = False
  """Elliptic friction cones in place of the pyramids of training."""
  crossing: CrossingCfg = field(default_factory=CrossingCfg)
  anchor_height: float = 0.25
  """Metres off the reference's height from which a robot is off it."""
  anchor_tilt: float = 0.8
  """Difference of the projected gravity from which a robot is off it."""
  workers: int = 8
  seed: int = 0
  output_file: str | None = None
  """Optional JSON path for the summary and the per-clip results."""
  video_dir: str | None = None
  """Optional directory for one ``<clip>.mp4`` per clip, depth image inset."""
  check_trace: bool = False
  """Compare this runner with the export's trace instead of playing clips."""


def _rotation(quat: np.ndarray) -> np.ndarray:
  """Rotation matrix of a ``(w, x, y, z)`` quaternion."""
  matrix = np.empty(9)
  mujoco.mju_quat2Mat(matrix, quat.astype(np.float64))
  return matrix.reshape(3, 3)


def cast_rays(
  origin: np.ndarray, directions: np.ndarray, boxes: np.ndarray
) -> np.ndarray:
  """Distance (R,) along each ray from ``origin`` (3,) along unit ``directions``
  (R, 3) to the nearest of ``boxes`` (K, 10) or to the ground plane."""
  w, z = boxes[:, 3], boxes[:, 6]
  cos, sin = w * w - z * z, 2.0 * w * z
  rel = origin - boxes[:, 0:3]
  origin_x = cos * rel[:, 0] + sin * rel[:, 1]
  origin_y = -sin * rel[:, 0] + cos * rel[:, 1]
  origin_z = rel[:, 2]
  dir_x = cos * directions[:, 0:1] + sin * directions[:, 1:2]
  dir_y = -sin * directions[:, 0:1] + cos * directions[:, 1:2]
  dir_z = directions[:, 2:3]
  half = 0.5 * boxes[:, 7:10]

  def slab(o: np.ndarray, d: np.ndarray, h: np.ndarray):
    inv = 1.0 / np.where(np.abs(d) < 1e-9, 1e-9, d)
    t1, t2 = (-h - o) * inv, (h - o) * inv
    return np.minimum(t1, t2), np.maximum(t1, t2)

  enter_x, leave_x = slab(origin_x, dir_x, half[:, 0])
  enter_y, leave_y = slab(origin_y, dir_y, half[:, 1])
  enter_z, leave_z = slab(origin_z, dir_z, half[:, 2])
  enter = np.maximum(np.maximum(enter_x, enter_y), enter_z).clip(min=0.0)
  leave = np.minimum(np.minimum(leave_x, leave_y), leave_z)
  to_box = np.where(leave >= enter, enter, _NO_HIT).min(axis=1)
  down = directions[:, 2]
  to_ground = np.where(
    down < -1e-6, (-origin[2] / np.minimum(down, -1e-6)).clip(min=0.0), _NO_HIT
  )
  return np.minimum(to_box, to_ground)


def cast_rays_at_capsules(
  origin: np.ndarray,
  directions: np.ndarray,
  start: np.ndarray,
  end: np.ndarray,
  radius: np.ndarray,
) -> np.ndarray:
  """Distance (R,) along each ray to the nearest capsule with end centres
  ``start`` and ``end`` (C, 3) and ``radius`` (C,)."""
  axis = end - start
  rel = origin - start
  radius_sq = radius * radius
  axis_sq = (axis * axis).sum(axis=1)
  axis_origin = (axis * rel).sum(axis=1)
  origin_sq = (rel * rel).sum(axis=1)
  axis_dir = directions @ axis.T
  origin_dir = directions @ rel.T

  a = axis_sq - axis_dir * axis_dir
  b = axis_sq * origin_dir - axis_origin * axis_dir
  c = axis_sq * origin_sq - axis_origin * axis_origin - radius_sq * axis_sq
  h = b * b - a * c
  t = (-b - np.sqrt(h.clip(min=0.0))) / a.clip(min=1e-12)
  along = axis_origin + t * axis_dir
  on_side = (
    (h >= 0.0) & (a > 1e-6 * axis_sq) & (t > 0.0) & (along > 0.0) & (along < axis_sq)
  )
  nearest = np.where(on_side, t, _NO_HIT)
  end_dir = origin_dir - axis_dir
  end_sq = origin_sq - 2.0 * axis_origin + axis_sq
  for b, c in ((origin_dir, origin_sq - radius_sq), (end_dir, end_sq - radius_sq)):
    h = b * b - c
    root = np.sqrt(h.clip(min=0.0))
    meets = (h >= 0.0) & (root >= b)
    nearest = np.minimum(nearest, np.where(meets, (-b - root).clip(min=0.0), _NO_HIT))
  return nearest.min(axis=1)


class Player:
  """One robot in plain MuJoCo, driven by an exported policy."""

  def __init__(self, cfg: Sim2SimConfig) -> None:
    import onnxruntime

    directory = Path(cfg.deploy).expanduser()
    self.cfg = cfg
    self.meta = meta = json.loads((directory / "meta.json").read_text())
    self.model = model = mujoco.MjModel.from_binary_path(str(directory / "model.mjb"))
    self.data = mujoco.MjData(model)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    self._session = onnxruntime.InferenceSession(
      str(directory / "policy.onnx"), options, providers=["CPUExecutionProvider"]
    )
    if cfg.foot_friction is not None:
      for geom in range(model.ngeom):
        if "foot" in model.geom(geom).name:
          model.geom_friction[geom, 0] = cfg.foot_friction
    model.actuator_gainprm[:, 0] *= cfg.gain_scale
    model.actuator_biasprm[:, 1:3] *= cfg.gain_scale
    torso = meta["camera"]["body"]
    heavier = (model.body_mass[torso] + cfg.payload) / model.body_mass[torso]
    model.body_mass[torso] *= heavier
    model.body_inertia[torso] *= heavier
    if cfg.elliptic:
      model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    self._qpos_adr = np.array(meta["joint_qpos_adr"])
    self._dof_adr = np.array(meta["joint_dof_adr"])
    self._actuator = np.array(meta["joint_actuator"])
    self._default = np.array(meta["default_joint_pos"])
    self._scale = np.array(meta["action_scale"])
    self._root = meta["root_body"]
    self._gyro = meta["gyro_adr"]
    self._frames = meta["history_length"]
    self._substeps = meta["decimation"]
    if cfg.timestep is not None:
      self._substeps = round(meta["control_dt"] / cfg.timestep)
      model.opt.timestep = meta["control_dt"] / self._substeps
    self.num_actions = len(self._default)

    camera = meta["camera"]
    self._camera = camera
    (fx, fy), (cx, cy) = camera["focal"], camera["center"]
    v, u = np.meshgrid(
      np.arange(camera["height"]) + 0.5, np.arange(camera["width"]) + 0.5, indexing="ij"
    )
    rays = np.stack([np.ones_like(u), -(u - cx) / fx, -(v - cy) / fy], axis=-1)
    rays = rays.reshape(-1, 3)
    self._ray_cos = 1.0 / np.linalg.norm(rays, axis=1)
    c, s = math.cos(camera["pitch"]), math.sin(camera["pitch"])
    mount = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    self._rays = (rays * self._ray_cos[:, None]) @ mount.T
    self._mount_pos = np.array(camera["pos"])
    self._lag = tuple(camera["lag"])
    capsules = meta["capsules"]
    self._capsules = None
    if capsules is not None and cfg.robot_in_image == "capsules":
      self._capsules = (
        np.array(capsules["bodies"]),
        np.array(capsules["start"]),
        np.array(capsules["end"]),
        np.array(capsules["radius"]),
      )
    # Rays at the model's own geoms meet what a camera would: the visual ones.
    self._robot_geoms = np.zeros(mujoco.mjNGROUP, dtype=np.uint8)
    self._robot_geoms[_VISUAL_GROUP] = 1
    self._noise_cfg = DepthNoiseCfg(enabled=True)
    shape = (camera["height"], camera["width"])
    self._noise = DepthNoise(self._noise_cfg, camera["far"], shape)
    self._rng = np.random.default_rng(cfg.seed)
    self.boxes = np.zeros((0, 10))
    self.reset_buffers()

  def reset_buffers(self) -> None:
    self._history: np.ndarray | None = None
    self._images: list[np.ndarray] = []
    self._last_action = np.zeros(self.num_actions)
    self._pending: list[np.ndarray] = []
    self._episode_noise = self._rng.uniform(-1.0, 1.0, EPISODE_NOISE_DIM)
    self.image: np.ndarray | None = None

  def place_boxes(self, boxes: np.ndarray, offset: np.ndarray | None = None) -> None:
    """Give the pool the ``boxes`` (K, 10): position, quaternion and size."""
    model, slots = self.model, self.meta["boxes"]
    boxes = np.asarray(boxes, dtype=np.float64).copy()
    if offset is not None:
      boxes[:, 0:3] += offset
    for box, mocap, geom, body in zip(
      boxes, slots["mocap"], slots["geoms"], slots["bodies"], strict=True
    ):
      half = 0.5 * box[7:10]
      model.geom_size[geom] = half
      model.geom_rbound[geom] = np.linalg.norm(half)
      model.geom_aabb[geom] = np.concatenate([np.zeros(3), half])
      # The engine's tree over a body's geoms was built for the boxes as compiled.
      node = model.body_bvhadr[body]
      if node >= 0:
        model.bvh_aabb[node] = np.concatenate([np.zeros(3), half])
      self.data.mocap_pos[mocap] = box[0:3]
      self.data.mocap_quat[mocap] = box[3:7]
    self.boxes = boxes

  def set_state(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
    self.data.qpos[:] = qpos
    self.data.qvel[:] = qvel
    mujoco.mj_forward(self.model, self.data)

  def reset(self, clip: Any, frame: int = 0) -> None:
    """Put the robot on the reference state of ``clip`` at ``frame``."""
    model, data = self.model, self.data
    mujoco.mj_resetData(model, data)
    self.place_boxes(self.boxes)
    qpos, qvel = data.qpos.copy(), data.qvel.copy()
    quat = clip["root_quat_w"][frame].astype(np.float64)
    qpos[0:3], qpos[3:7] = clip["root_pos_w"][frame], quat
    qpos[self._qpos_adr] = clip["joint_pos"][frame]
    qvel[0:3] = clip["root_lin_vel_w"][frame]
    # A free joint's angular velocity is in the body's own frame.
    qvel[3:6] = _rotation(quat).T @ clip["root_ang_vel_w"][frame]
    qvel[self._dof_adr] = clip["joint_vel"][frame]
    self.set_state(qpos, qvel)
    self.reset_buffers()

  def proprioception(self) -> np.ndarray:
    """``[projected gravity, angular velocity, joint positions, joint
    velocities, last action]`` as the policy was trained on."""
    data = self.data
    gravity = _rotation(data.qpos[3:7]).T @ np.array([0.0, 0.0, -1.0])
    return np.concatenate(
      [
        gravity,
        data.sensordata[self._gyro : self._gyro + 3],
        data.qpos[self._qpos_adr] - self._default,
        data.qvel[self._dof_adr],
        self._last_action,
      ]
    )

  def depth(self, noisy: bool) -> np.ndarray:
    """The depth image (pixels,) of the current state, in the camera's scale."""
    data, camera = self.data, self._camera
    rotation = data.xmat[camera["body"]].reshape(3, 3)
    mount_pos, rays = self._mount_pos, self._rays
    if noisy:
      noise, cfg = self._episode_noise, self._noise_cfg
      mount_pos = mount_pos + noise[0:3] * cfg.mount_shift
      tilt = np.empty(4)
      mujoco.mju_euler2Quat(tilt, noise[3:6] * np.array(cfg.mount_tilt), "xyz")
      rays = rays @ _rotation(tilt).T
    origin = data.xpos[camera["body"]] + rotation @ mount_pos
    directions = rays @ rotation.T
    distance = cast_rays(origin, directions, self.boxes)
    if self._capsules is not None:
      bodies, start, end, radius = self._capsules
      matrices = data.xmat[bodies].reshape(-1, 3, 3)
      positions = data.xpos[bodies]
      distance = np.minimum(
        distance,
        cast_rays_at_capsules(
          origin,
          directions,
          positions + np.einsum("cij,cj->ci", matrices, start),
          positions + np.einsum("cij,cj->ci", matrices, end),
          radius,
        ),
      )
    elif self.cfg.robot_in_image == "meshes":
      distance = np.minimum(distance, self._cast_at_geoms(origin, directions))
    metres = (distance * self._ray_cos).clip(camera["near"], camera["far"])
    if noisy:
      image = torch.from_numpy(metres).float().view(1, camera["height"], -1)
      offset = image_offset(torch.from_numpy(self._episode_noise).float()[None])
      metres = self._noise(image, offset).flatten().numpy().astype(np.float64)
    return (metres - camera["near"]) / (camera["far"] - camera["near"]) - 0.5

  def _cast_at_geoms(self, origin: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Distance (R,) along each ray to the robot's geoms as the engine has
    them, the body the camera rides on left out."""
    count = directions.shape[0]
    geom = np.zeros(count, dtype=np.int32)
    distance = np.zeros(count)
    mujoco.mj_multiRay(
      self.model,
      self.data,
      origin,
      directions.flatten(),
      self._robot_geoms,
      0,
      self._camera["body"],
      geom,
      distance,
      None,
      count,
      mujoco.mjMAXVAL,
    )
    return np.where(distance < 0.0, _NO_HIT, distance)

  def act(self, command: int) -> np.ndarray:
    """One control step under direction ``command``; returns the action."""
    obs = self.proprioception()
    if self._history is None:
      self._history = np.repeat(obs[None], self._frames, axis=0)
    else:
      self._history = np.concatenate([self._history[1:], obs[None]])
    # The camera reports late: the image is of the state some steps ago.
    low, high = self._lag
    image = self.depth(noisy=False)
    if not self._images:
      self._images = [image] * (high + 1)
    else:
      self._images = [*self._images[1:], image]
    seen = self._images[high - int(self._rng.integers(low, high + 1))]
    if self.cfg.noise:
      seen = self._renoise(seen)
    self.image = seen
    action = self.policy(self._history, seen, command)
    self.apply(action)
    return action

  def _renoise(self, image: np.ndarray) -> np.ndarray:
    """``image`` with the camera's noise but for the shift of its mount."""
    camera = self._camera
    span = camera["far"] - camera["near"]
    metres = torch.from_numpy((image + 0.5) * span + camera["near"]).float()
    offset = image_offset(torch.from_numpy(self._episode_noise).float()[None])
    noisy = self._noise(metres.view(1, camera["height"], -1), offset).flatten()
    return (noisy.numpy().astype(np.float64) - camera["near"]) / span - 0.5

  def policy(self, history: np.ndarray, image: np.ndarray, command: int) -> np.ndarray:
    one_hot = np.zeros((1, len(self.meta["commands"])), dtype=np.float32)
    one_hot[0, command] = 1.0
    (action,) = self._session.run(
      ["action"],
      {
        "history": history[None].astype(np.float32),
        "depth": image[None].astype(np.float32),
        "command": one_hot,
      },
    )
    return action[0].astype(np.float64)

  def targets(self, action: np.ndarray) -> np.ndarray:
    """The actuators' position targets for ``action``."""
    ctrl = np.zeros(self.model.nu)
    ctrl[self._actuator] = self._default + self._scale * action
    return ctrl

  def apply(self, action: np.ndarray) -> None:
    """Hold ``action`` for one control step of the simulator."""
    # Targets on their way to the actuators; a fresh episode holds its pose.
    self._pending.append(self.targets(action))
    if len(self._pending) > self.cfg.action_delay:
      self.data.ctrl[:] = self._pending.pop(0)
    else:
      self.data.ctrl[:] = self.targets(np.zeros(self.num_actions))
    for _ in range(self._substeps):
      mujoco.mj_step(self.model, self.data)
    # Sensors and kinematics of the state the step ended in.
    mujoco.mj_forward(self.model, self.data)
    self._last_action = action


class _Recorder:
  """Films the robot from beside it, with its depth image in the corner."""

  def __init__(self, player: Player, path: Path, stride: int = 2) -> None:
    import imageio.v2 as imageio

    self._player = player
    # The parked boxes make the model a kilometre deep, and the renderer's
    # clipping planes follow its size.
    player.model.stat.extent = 5.0
    player.model.stat.center[:] = 0.0
    self._renderer = mujoco.Renderer(player.model, 480, 854)
    self._camera = mujoco.MjvCamera()
    self._camera.distance, self._camera.elevation, self._camera.azimuth = 4.0, -12.0, 90
    fps = round(1.0 / (player.meta["control_dt"] * stride))
    self._writer = imageio.get_writer(path, fps=fps, macro_block_size=1)
    self._stride = stride
    self._step = 0

  def frame(self) -> None:
    self._step += 1
    if self._step % self._stride:
      return
    player = self._player
    self._camera.lookat[:] = player.data.xpos[player.meta["root_body"]]
    self._renderer.update_scene(player.data, self._camera)
    frame = self._renderer.render().copy()
    if player.image is not None:
      camera = player.meta["camera"]
      grey = (0.5 - player.image.reshape(camera["height"], -1)).clip(0.0, 1.0)
      inset = np.kron((grey * 255).astype(np.uint8), np.ones((2, 2), dtype=np.uint8))
      frame[8 : 8 + inset.shape[0], -8 - inset.shape[1] : -8] = inset[..., None]
    self._writer.append_data(frame)

  def close(self) -> None:
    self._writer.close()
    self._renderer.close()


def play_clip(player: Player, path: str) -> dict:
  """Play one clip by the clock and score it."""
  cfg = player.cfg
  clip = np.load(path, allow_pickle=False)
  name = Path(path).stem
  dt = player.meta["control_dt"]
  pool = len(player.meta["boxes"]["bodies"])
  terrain = clip["terrain_boxes"] if "terrain_boxes" in clip.files else None
  boxes = (
    torch.zeros(0, 10) if terrain is None else torch.from_numpy(terrain[:, cfg.variant])
  )
  boxes = pad_boxes(boxes, pool)
  player.boxes = boxes.numpy().astype(np.float64)
  player.reset(clip)

  frames = clip["joint_pos"].shape[0]
  path_xy = torch.from_numpy(clip["root_pos_w"][:, :2]).float()[None]
  lengths = torch.tensor([frames])
  obstacles = find_obstacles(
    path_xy, lengths, boxes[None], round(cfg.crossing.gap / dt)
  )
  crossings = Crossings(obstacles, boxes[None], cfg.crossing.beyond)
  commands = clip["vel_cmd"].argmax(axis=1)
  recorder = None
  if cfg.video_dir is not None:
    directory = Path(cfg.video_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    recorder = _Recorder(player, directory / f"{name}.mp4")

  root_positions = clip["root_pos_w"]
  root_rotations = clip["root_quat_w"]

  def off(frame: int) -> bool:
    """Whether the robot is off the reference's height or tilt at ``frame``."""
    quat, reference = player.data.qpos[3:7], root_rotations[frame]
    upright = 1.0 - 2.0 * (quat[1] ** 2 + quat[2] ** 2)
    reference_upright = 1.0 - 2.0 * (reference[1] ** 2 + reference[2] ** 2)
    height = abs(player.data.qpos[2] - root_positions[frame, 2])
    return bool(
      height > cfg.anchor_height or abs(upright - reference_upright) > cfg.anchor_tilt
    )

  strayed, lost, lowest = False, False, math.inf
  active = torch.ones(1, dtype=torch.bool)
  for step in range(frames - 1):
    player.act(int(commands[step]))
    lost = off(step + 1)
    strayed |= lost
    lowest = min(lowest, float(player.data.qpos[2]))
    crossings.update(torch.from_numpy(player.data.qpos[None, 0:2]).float(), active)
    if recorder is not None:
      recorder.frame()
  if recorder is not None:
    recorder.close()
  distance = float(np.linalg.norm(player.data.qpos[0:2] - clip["root_pos_w"][-1, :2]))
  return {
    "name": name,
    "obstacles": int(crossings.count[0]),
    "crossed": int(crossings.crossed[0]),
    "strayed": strayed,
    "lost": lost,
    "distance": distance,
    "lowest_pelvis": lowest,
  }


_player: Player | None = None


def _start(cfg: Sim2SimConfig) -> None:
  global _player
  torch.set_num_threads(1)
  cfg.seed += os.getpid()
  _player = Player(cfg)


def _play(path: str) -> dict:
  assert _player is not None
  return play_clip(_player, path)


def play(cfg: Sim2SimConfig) -> dict:
  motion_file = held_out_clips(cfg.motion_file, cfg.clips)
  paths = sorted(glob.glob(os.path.expanduser(motion_file)))
  if not paths:
    raise FileNotFoundError(motion_file)
  workers = max(1, min(cfg.workers, len(paths)))
  with get_context("spawn").Pool(workers, initializer=_start, initargs=(cfg,)) as pool:
    rows = pool.map(_play, paths, chunksize=1)
  with_obstacles = [row for row in rows if row["obstacles"] > 0]
  crossed = [row for row in with_obstacles if row["crossed"] == row["obstacles"]]
  print("=" * 60)
  print(f"  clips:                     {len(rows)}")
  print(f"  strayed from reference:    {sum(row['strayed'] for row in rows)}")
  print(f"  lost at the end:           {sum(row['lost'] for row in rows)}")
  print(
    f"  median final distance:     {np.median([r['distance'] for r in rows]):.2f} m"
  )
  print(f"  clips with obstacles:      {len(with_obstacles)}")
  print(f"  crossed them all:          {len(crossed)}")
  print(f"  and on its feet at the end: {sum(not row['lost'] for row in crossed)}")
  print("=" * 60)
  results = {
    "simulator": f"mujoco {mujoco.__version__}",
    "robot_in_image": cfg.robot_in_image,
    "depth_noise": cfg.noise,
    "variant": cfg.variant,
    "foot_friction": cfg.foot_friction,
    "gain_scale": cfg.gain_scale,
    "payload": cfg.payload,
    "action_delay": cfg.action_delay,
    "timestep": cfg.timestep,
    "elliptic": cfg.elliptic,
    "per_clip": {row.pop("name"): row for row in rows},
  }
  if cfg.output_file:
    output = Path(cfg.output_file).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
    print(f"[INFO] Results saved to {output}")
  return results


def check_trace(cfg: Sim2SimConfig) -> None:
  """Compare the runner with what the export recorded in the training simulator."""
  player = Player(cfg)
  # Read every array once: an archive decompresses a member on each access.
  with np.load(Path(cfg.deploy).expanduser() / "trace.npz") as archive:
    trace = {key: archive[key] for key in archive.files}
  steps, envs = trace["action"].shape[:2]
  slots = player.meta["boxes"]
  worst = {"observation": 0.0, "image": 0.0, "action": 0.0, "targets": 0.0}
  pixels = {"count": 0, "off": 0}

  def place(env: int) -> None:
    """The boxes the env had, where the training simulator had them."""
    boxes = np.zeros((len(slots["mocap"]), 10))
    boxes[:, 0:3] = trace["mocap_pos"][0, env]
    boxes[:, 3:7] = trace["mocap_quat"][0, env]
    boxes[:, 7:10] = 2.0 * trace["geom_size"][0, env][slots["geoms"]]
    player.place_boxes(boxes)

  for env in range(envs):
    place(env)
    history = None
    for step in range(steps):
      player.set_state(trace["qpos"][step, env], trace["qvel"][step, env])
      obs = player.proprioception()
      if step > 0:
        obs[-player.num_actions :] = trace["action"][step - 1, env]
      recorded = trace["actor_obs"][step, env]
      worst["observation"] = max(worst["observation"], np.abs(obs - recorded).max())
      image = player.depth(noisy=False)
      error = np.abs(image - trace["depth_clean"][step, env])
      # A pixel on a silhouette falls on either side of it in single precision.
      worst["image"] = max(worst["image"], float(np.median(error)))
      pixels["count"] += error.size
      pixels["off"] += int((error > 0.01).sum())
      row = recorded[None]
      history = (
        np.repeat(row, player._frames, axis=0)
        if history is None
        else np.concatenate([history[1:], row])
      )
      action = player.policy(
        history, trace["depth_seen"][step, env], int(trace["command"][step, env])
      )
      worst["action"] = max(
        worst["action"], np.abs(action - trace["action"][step, env]).max()
      )
      if step + 1 < steps:
        targets = player.targets(trace["action"][step, env])
        worst["targets"] = max(
          worst["targets"], np.abs(targets - trace["ctrl"][step + 1, env]).max()
        )
  print("largest difference from the training simulator on its own states")
  print(f"  proprioception:                 {worst['observation']:.2e}")
  print(f"  depth image, median pixel:      {worst['image']:.2e}")
  share = pixels["off"] / pixels["count"]
  print(f"  depth pixels off by over 0.01:  {share:.2%}")
  print(f"  action of the exported network: {worst['action']:.2e}")
  print(f"  joint targets:                  {worst['targets']:.2e} rad")

  print("the same actions from the same state: how far the simulators part")
  print("  after steps   joints (rad)   pelvis (m)")
  marks = [1, 5, 10, 25, 50, 100]
  parted = {mark: [0.0, 0.0] for mark in marks}
  for env in range(envs):
    place(env)
    for first in range(0, steps - max(marks) - 1, 25):
      player.set_state(trace["qpos"][first, env], trace["qvel"][first, env])
      for step in range(1, max(marks) + 1):
        player.apply(trace["action"][first + step - 1, env].astype(np.float64))
        if step in parted:
          recorded = trace["qpos"][first + step, env]
          joints = np.abs(player.data.qpos[7:] - recorded[7:]).max()
          pelvis = np.linalg.norm(player.data.qpos[0:3] - recorded[0:3])
          parted[step][0] = max(parted[step][0], joints)
          parted[step][1] = max(parted[step][1], pelvis)
  for mark in marks:
    print(f"  {mark:>11}   {parted[mark][0]:>12.4f}   {parted[mark][1]:>10.4f}")


def main(argv: list[str] | None = None) -> None:
  cfg = tyro.cli(Sim2SimConfig, args=argv, description=__doc__)
  if cfg.check_trace:
    check_trace(cfg)
  else:
    play(cfg)


if __name__ == "__main__":
  main()
