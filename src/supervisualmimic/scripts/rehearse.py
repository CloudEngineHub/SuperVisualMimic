"""Rehearse the deployment: the robot's control code against plain MuJoCo.

``robot/g1_deploy`` is the code that runs on the robot. Here it runs unchanged
against a simulated robot and a simulated camera that speak its interfaces:

- the robot reports the IMU's quaternion and gyroscope and the motors'
  positions and velocities in the SDK's order, and turns a motor command
  (targets with gains) into torque at every physics step, the command taking
  effect ``--loop-latency`` after the state it answers was read;
- the camera delivers frames of a real camera's size at ``--camera-fps``,
  ``--camera-latency`` after they were taken, with the robot's own meshes in
  view; the controller turns them into the policy's image.

Clips are played and scored as ``sim2sim.py`` plays and scores them, commands
by the clock. With an ideal camera and no latency the score should equal
``sim2sim.py --robot-in-image meshes``: what differs is the deployment code.

  svm rehearse --deploy deploy/<name>

plays the held-out clips of ``--clips``, or those of ``--motion-file``.
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np
import torch
import tyro

from supervisualmimic.paths import DEFAULT_CLIPS, held_out_clips
from supervisualmimic.scripts.sim2sim import Player, Sim2SimConfig, cast_rays
from supervisualmimic.terrain.boxes import pad_boxes
from supervisualmimic.terrain.crossing import CrossingCfg, Crossings, find_obstacles

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "robot"))
from g1_deploy.controller import POLICY, STAND, Controller, ControllerCfg  # noqa: E402
from g1_deploy.interface import (  # noqa: E402
  G1_MOTORS,
  Camera,
  DepthFrame,
  Intrinsics,
  LowCmd,
  LowState,
  Robot,
)
from g1_deploy.policy import Policy  # noqa: E402

_PARKED = -100.0
"""Boxes of the pool that a clip does not use lie far below this height."""
_MAX_RANGE = 10.0
"""Metres beyond which the simulated camera has no reading."""
_MIN_RANGE = 0.17
"""Metres within which it has none either."""


@dataclass
class RehearseConfig:
  deploy: str
  """Directory written by ``svm export``."""
  motion_file: str | None = None
  """Glob of the clips to play. Without it, the held-out part of ``clips``."""
  clips: str = DEFAULT_CLIPS
  """A clip set in ``data/``."""
  variant: int = 8
  """Terrain variant every clip is played on; training never uses 8 and 9."""
  camera_size: tuple[int, int] = (424, 240)
  """Width and height of the camera's frames."""
  camera_hfov: float = 89.5
  """Its horizontal field of view in degrees; the pixels are square."""
  camera_fps: float = 30.0
  camera_latency: float = 0.03
  """Seconds from the taking of a frame to its arrival at the controller."""
  camera_noise: bool = False
  """Depth noise that grows with the square of the distance, missing pixels at
  depth edges and nothing closer than 17 cm: a stand-in for a stereo camera,
  not a calibrated model of one."""
  image_age: float | None = 0.07
  """Seconds: the controller gives the policy the frame taken nearest to this
  long ago; None gives it the newest."""
  loop_latency: float = 0.0
  """Seconds from the reading of a state to the moment the command computed
  from it reaches the motors."""
  obstacles_only: bool = False
  """Skip the clips without an obstacle on their way; the score counts the
  others alone."""
  stand_first: float = 0.0
  """Seconds the controller holds the default pose in ``stand`` before the
  policy starts."""
  foot_friction: float | None = None
  """Friction of the robot's feet; the exported model's when None."""
  gain_scale: float = 1.0
  """Factor by which the motors' real gains differ from the commanded ones."""
  payload: float = 0.0
  """Kilograms added to the torso."""
  timestep: float | None = None
  """Physics step in seconds; the control step stays what it was."""
  crossing: CrossingCfg = field(default_factory=CrossingCfg)
  anchor_height: float = 0.25
  """Metres off the reference's height from which a robot is off it."""
  anchor_tilt: float = 0.8
  """Difference of the projected gravity from which a robot is off it."""
  workers: int = 16
  seed: int = 0
  output_file: str | None = None
  """Optional JSON path for the summary and the per-clip results."""


class SimRobot(Robot):
  """The simulated robot behind the low-level interface."""

  def __init__(self, player: Player, latency: float, gain_scale: float) -> None:
    self._player, self._latency, self._gain_scale = player, latency, gain_scale
    meta = player.meta
    # Each motor's joint in the exported model.
    joints = [meta["joint_names"].index(name) for name in G1_MOTORS]
    self._qpos = np.array(meta["joint_qpos_adr"])[joints]
    self._dof = np.array(meta["joint_dof_adr"])[joints]
    self._actuator = np.array(meta["joint_actuator"])[joints]
    self._gyro = meta["gyro_adr"]
    self._pending: list[tuple[float, LowCmd]] = []

  def reset(self, hold: LowCmd) -> None:
    """Start an episode with ``hold`` in force: the robot was under control
    before the policy took over."""
    self._pending.clear()
    self._apply(hold)

  def read(self) -> LowState:
    model, data = self._player.model, self._player.data
    # Sensors and kinematics of the state the last step ended in.
    mujoco.mj_forward(model, data)
    return LowState(
      stamp=data.time,
      quaternion=data.qpos[3:7].copy(),
      gyroscope=data.sensordata[self._gyro : self._gyro + 3].copy(),
      q=data.qpos[self._qpos].copy(),
      dq=data.qvel[self._dof].copy(),
    )

  def write(self, command: LowCmd) -> None:
    self._pending.append((self._player.data.time + self._latency, command))

  def _apply(self, command: LowCmd) -> None:
    model, data, actuator = self._player.model, self._player.data, self._actuator
    stiffness = command.kp * self._gain_scale
    damping = command.kd * self._gain_scale
    model.actuator_gainprm[actuator, 0] = stiffness
    model.actuator_biasprm[actuator, 1] = -stiffness
    model.actuator_biasprm[actuator, 2] = -damping
    data.ctrl[actuator] = command.q
    data.qfrc_applied[self._dof] = damping * command.dq + command.tau

  def step(self) -> None:
    """One physics step, under the commands that have reached the motors."""
    data = self._player.data
    while self._pending and self._pending[0][0] <= data.time + 1e-9:
      self._apply(self._pending.pop(0)[1])
    mujoco.mj_step(self._player.model, data)


class SimCamera(Camera):
  """A depth camera on the simulated robot's torso, where the policy's is."""

  def __init__(
    self, player: Player, cfg: RehearseConfig, rng: np.random.Generator
  ) -> None:
    self._player, self._cfg, self._rng = player, cfg, rng
    width, height = cfg.camera_size
    focal = 0.5 * width / math.tan(math.radians(0.5 * cfg.camera_hfov))
    self.intrinsics = Intrinsics(
      width, height, focal, focal, 0.5 * (width - 1), 0.5 * (height - 1)
    )
    v, u = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    k = self.intrinsics
    # The mount looks along x with y to the left and z up.
    rays = np.stack(
      [np.ones(u.shape), -(u - k.cx) / k.fx, -(v - k.cy) / k.fy], axis=-1
    ).reshape(-1, 3)
    self._cos = 1.0 / np.linalg.norm(rays, axis=1)
    camera = player.meta["camera"]
    c, s = math.cos(camera["pitch"]), math.sin(camera["pitch"])
    mount = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    self._rays = (rays * self._cos[:, None]) @ mount.T
    self._period = 1.0 / cfg.camera_fps
    self._under_way: list[DepthFrame] = []
    self._arrived: list[DepthFrame] = []
    self._next = 0.0

  def reset(self) -> None:
    """Start an episode: the camera has been running, at its own phase, while
    the robot stood where it is."""
    self._under_way, self._arrived = [], []
    self._next = float(self._rng.uniform(0.0, self._period))
    still = self._image()
    for back in range(12, 0, -1):
      frame = DepthFrame(self._next - back * self._period, still)
      # The last of them are still on their way when the episode starts.
      late = frame.stamp + self._cfg.camera_latency > 0.0
      (self._under_way if late else self._arrived).append(frame)

  def _image(self) -> np.ndarray:
    """The frame (height, width) of the current state, in millimetres."""
    player, camera = self._player, self._player.meta["camera"]
    data = player.data
    mujoco.mj_kinematics(player.model, data)
    rotation = data.xmat[camera["body"]].reshape(3, 3)
    origin = data.xpos[camera["body"]] + rotation @ np.array(camera["pos"])
    directions = self._rays @ rotation.T
    used = player.boxes[:, 2] > _PARKED
    # A parked box is out of sight; one of them stands in where a clip has none.
    boxes = player.boxes[used] if used.any() else player.boxes[:1]
    distance = np.minimum(
      cast_rays(origin, directions, boxes), player._cast_at_geoms(origin, directions)
    )
    depth = distance * self._cos
    width, height = self._cfg.camera_size
    if self._cfg.camera_noise:
      depth = self._noisy(depth.reshape(height, width)).reshape(-1)
    depth = np.where((depth < _MIN_RANGE) | (depth > _MAX_RANGE), 0.0, depth)
    return np.rint(depth * 1000.0).astype(np.uint16).reshape(height, width)

  def _noisy(self, depth: np.ndarray) -> np.ndarray:
    rng = self._rng
    # A stereo camera's error: a fixed error in disparity is one in depth that
    # grows with its square (0.08 pixels at a 5 cm baseline).
    per_square_metre = 0.08 / (self.intrinsics.fx * 0.05)
    noisy = depth + rng.standard_normal(depth.shape) * per_square_metre * depth**2
    # Half of the pixels at a jump in depth have no reading.
    jump = np.zeros(depth.shape, dtype=bool)
    jump[:, 1:] |= np.abs(np.diff(depth, axis=1)) > 0.3
    jump[1:, :] |= np.abs(np.diff(depth, axis=0)) > 0.3
    return np.where(jump & (rng.random(depth.shape) < 0.5), 0.0, noisy)

  def capture(self) -> None:
    """Take a frame if one is due at the simulator's time."""
    now = self._player.data.time
    if now + 1e-9 < self._next:
      return
    self._under_way.append(DepthFrame(now, self._image()))
    self._next += self._period

  def poll(self) -> list[DepthFrame]:
    now = self._player.data.time
    ready = self._cfg.camera_latency
    arrived = self._arrived + [f for f in self._under_way if f.stamp + ready <= now]
    self._under_way = [f for f in self._under_way if f.stamp + ready > now]
    self._arrived = []
    return arrived


class Stage:
  """The simulated robot and camera with the robot's controller on them."""

  def __init__(self, cfg: RehearseConfig) -> None:
    self.cfg = cfg
    self.player = player = Player(
      Sim2SimConfig(
        deploy=cfg.deploy,
        robot_in_image="meshes",
        foot_friction=cfg.foot_friction,
        payload=cfg.payload,
        timestep=cfg.timestep,
        seed=cfg.seed,
      )
    )
    self.rng = np.random.default_rng(cfg.seed)
    self.policy = Policy(cfg.deploy)
    self.robot = SimRobot(player, cfg.loop_latency, cfg.gain_scale)
    self.camera = SimCamera(player, cfg, self.rng)
    self.controller = Controller(
      self.policy,
      self.robot,
      self.camera,
      ControllerCfg(image_age=cfg.image_age, stand_time=max(cfg.stand_first, 1e-3)),
      log=lambda line: None,
    )
    self.controller.follow_remote = False

  def play(self, path: str) -> dict:
    """Play one clip by the clock and score it."""
    cfg, player, controller = self.cfg, self.player, self.controller
    robot, camera, policy = self.robot, self.camera, self.policy
    clip = np.load(path, allow_pickle=False)
    dt = player.meta["control_dt"]
    pool = len(player.meta["boxes"]["bodies"])
    terrain = clip["terrain_boxes"] if "terrain_boxes" in clip.files else None
    boxes = (
      torch.zeros(0, 10)
      if terrain is None
      else torch.from_numpy(terrain[:, cfg.variant])
    )
    boxes = pad_boxes(boxes, pool)
    player.boxes = boxes.numpy().astype(np.float64)
    player.reset(clip)
    robot.reset(policy.pose_command(robot.read().q[policy.motors]))
    camera.reset()
    controller.frames.clear()

    frames = clip["joint_pos"].shape[0]
    path_xy = torch.from_numpy(clip["root_pos_w"][:, :2]).float()[None]
    obstacles = find_obstacles(
      path_xy, torch.tensor([frames]), boxes[None], round(cfg.crossing.gap / dt)
    )
    crossings = Crossings(obstacles, boxes[None], cfg.crossing.beyond)
    if cfg.obstacles_only and int(crossings.count[0]) == 0:
      return {"name": Path(path).stem, "obstacles": 0, "skipped": True}
    commands = clip["vel_cmd"].argmax(axis=1)
    data = player.data

    def control_step() -> None:
      controller.tick(data.time)
      for _ in range(player._substeps):
        camera.capture()
        robot.step()

    if cfg.stand_first > 0.0:
      controller.stand(data.time)
      for _ in range(round(cfg.stand_first / dt)):
        control_step()
      assert controller.mode == STAND
    controller.start_policy()

    def off(frame: int) -> bool:
      quat, reference = data.qpos[3:7], clip["root_quat_w"][frame]
      upright = 1.0 - 2.0 * (quat[1] ** 2 + quat[2] ** 2)
      reference_upright = 1.0 - 2.0 * (reference[1] ** 2 + reference[2] ** 2)
      height = abs(data.qpos[2] - clip["root_pos_w"][frame, 2])
      return bool(
        height > cfg.anchor_height or abs(upright - reference_upright) > cfg.anchor_tilt
      )

    strayed, lost, ages, spent = False, False, [], []
    active = torch.ones(1, dtype=torch.bool)
    for step in range(frames - 1):
      controller.command = int(commands[step])
      started = time.perf_counter()
      controller.tick(data.time)
      spent.append(time.perf_counter() - started)
      if controller.mode != POLICY:
        lost = True
        break
      ages.append(data.time - controller.frame.stamp)
      for _ in range(player._substeps):
        camera.capture()
        robot.step()
      lost = off(step + 1)
      strayed |= lost
      crossings.update(torch.from_numpy(data.qpos[None, 0:2]).float(), active)
    return {
      "name": Path(path).stem,
      "obstacles": int(crossings.count[0]),
      "crossed": int(crossings.crossed[0]),
      "strayed": strayed,
      "lost": lost,
      "stopped": controller.stopped,
      "distance": float(np.linalg.norm(data.qpos[0:2] - clip["root_pos_w"][-1, :2])),
      "image_age": [float(np.min(ages)), float(np.mean(ages)), float(np.max(ages))],
      "tick_ms": float(1e3 * np.median(spent)),
    }


def ensure_gains(deploy: str) -> None:
  """Give an export from before the motor gains were part of ``meta.json`` the
  gains of its own model."""
  directory = Path(deploy).expanduser()
  meta = json.loads((directory / "meta.json").read_text())
  if "stiffness" in meta:
    return
  model = mujoco.MjModel.from_binary_path(str(directory / "model.mjb"))
  actuators = np.array(meta["joint_actuator"])
  meta["stiffness"] = model.actuator_gainprm[actuators, 0].tolist()
  meta["damping"] = (-model.actuator_biasprm[actuators, 2]).tolist()
  (directory / "meta.json").write_text(json.dumps(meta, indent=2))
  print(f"[INFO] Added the motor gains of model.mjb to {directory / 'meta.json'}")


_stage: Stage | None = None


def _start(cfg: RehearseConfig) -> None:
  global _stage
  torch.set_num_threads(1)
  cfg.seed += os.getpid()
  _stage = Stage(cfg)


def _play(path: str) -> dict:
  assert _stage is not None
  return _stage.play(path)


def rehearse(cfg: RehearseConfig) -> dict:
  motion_file = held_out_clips(cfg.motion_file, cfg.clips)
  paths = sorted(glob.glob(os.path.expanduser(motion_file)))
  if not paths:
    raise FileNotFoundError(motion_file)
  ensure_gains(cfg.deploy)
  workers = max(1, min(cfg.workers, len(paths)))
  # One thread per worker: the workers are the parallelism.
  for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
  with get_context("spawn").Pool(workers, initializer=_start, initargs=(cfg,)) as pool:
    rows = pool.map(_play, paths, chunksize=1)
  skipped = [row for row in rows if row.get("skipped")]
  rows = [row for row in rows if not row.get("skipped")]
  with_obstacles = [row for row in rows if row["obstacles"] > 0]
  crossed = [row for row in with_obstacles if row["crossed"] == row["obstacles"]]
  ages = np.array([row["image_age"] for row in rows])
  print("=" * 60)
  print(f"  clips:                     {len(rows)}")
  if skipped:
    print(f"  skipped, no obstacle:      {len(skipped)}")
  print(
    f"  stopped by the controller: {sum(row['stopped'] is not None for row in rows)}"
  )
  print(f"  strayed from reference:    {sum(row['strayed'] for row in rows)}")
  print(f"  lost at the end:           {sum(row['lost'] for row in rows)}")
  print(
    f"  median final distance:     {np.median([r['distance'] for r in rows]):.2f} m"
  )
  print(f"  clips with obstacles:      {len(with_obstacles)}")
  print(f"  crossed them all:          {len(crossed)}")
  print(f"  and on its feet at the end: {sum(not row['lost'] for row in crossed)}")
  print(
    f"  age of the policy's image:  {1e3 * ages[:, 0].min():.0f} to "
    f"{1e3 * ages[:, 2].max():.0f} ms, mean {1e3 * ages[:, 1].mean():.0f} ms"
  )
  print(
    f"  one tick of the controller: {np.median([r['tick_ms'] for r in rows]):.2f} ms"
  )
  print("=" * 60)
  results = {
    "simulator": f"mujoco {mujoco.__version__}",
    "variant": cfg.variant,
    "camera_size": list(cfg.camera_size),
    "camera_hfov": cfg.camera_hfov,
    "camera_fps": cfg.camera_fps,
    "camera_latency": cfg.camera_latency,
    "camera_noise": cfg.camera_noise,
    "image_age": cfg.image_age,
    "loop_latency": cfg.loop_latency,
    "stand_first": cfg.stand_first,
    "foot_friction": cfg.foot_friction,
    "gain_scale": cfg.gain_scale,
    "payload": cfg.payload,
    "timestep": cfg.timestep,
    "per_clip": {row.pop("name"): row for row in rows},
  }
  if cfg.output_file:
    output = Path(cfg.output_file).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
    print(f"[INFO] Results saved to {output}")
  return results


def main(argv: list[str] | None = None) -> None:
  rehearse(tyro.cli(RehearseConfig, args=argv, description=__doc__))


if __name__ == "__main__":
  main()
