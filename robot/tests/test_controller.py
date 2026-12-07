"""Tests for g1_deploy.controller, g1_deploy.policy and the interface."""

from __future__ import annotations

import struct

import numpy as np
import pytest
from g1_deploy.controller import (
  DAMPING,
  POLICY,
  STAND,
  Controller,
  ControllerCfg,
  command_from_sticks,
)
from g1_deploy.interface import (
  G1_MOTORS,
  REMOTE_KEYS,
  Camera,
  DepthFrame,
  Intrinsics,
  LowCmd,
  LowState,
  Remote,
  Robot,
  parse_remote,
)
from g1_deploy.policy import gravity_in_body

NAMES = [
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
]
CAMERA = {
  "height": 58,
  "width": 87,
  "focal": [47.464, 53.465],
  "center": [43.5, 28.0],
  "near": 0.3,
  "far": 3.0,
}


def _key(name: str) -> int:
  return 1 << REMOTE_KEYS.index(name)


def test_gravity_in_the_pelvis_frame():
  assert np.allclose(gravity_in_body(np.array([1.0, 0, 0, 0])), [0, 0, -1])
  # Pitched forward by 90 degrees about y: gravity points along the body's x.
  half = np.sqrt(0.5)
  assert np.allclose(gravity_in_body(np.array([half, 0, half, 0])), [1, 0, 0])
  # Rolled by 90 degrees about x: gravity points along -y.
  assert np.allclose(gravity_in_body(np.array([half, half, 0, 0])), [0, -1, 0])


def test_the_remote_bytes_are_read_as_the_sdk_packs_them():
  data = bytearray(40)
  struct.pack_into("<H", data, 2, _key("A") | _key("start"))
  struct.pack_into("<3f", data, 4, 0.25, -0.5, 0.75)  # lx, rx, ry
  struct.pack_into("<f", data, 20, 1.0)  # ly
  remote = parse_remote(bytes(data))
  assert (remote.lx, remote.rx, remote.ry, remote.ly) == (0.25, -0.5, 0.75, 1.0)
  assert remote.pressed("A") and remote.pressed("start") and not remote.pressed("B")


@pytest.mark.parametrize(
  ("ly", "rx", "name"),
  [
    (0.0, 0.0, "stand"),
    (0.0, 1.0, "stand"),
    (0.5, 0.0, "walk forward"),
    (0.5, 0.5, "walk right 45"),
    (0.5, -0.9, "walk left 90"),
    (1.0, 0.1, "run forward"),
    (1.0, -0.5, "run left 45"),
    (0.9, 0.8, "run right 90"),
    (-0.6, 0.9, "backward"),
  ],
)
def test_sticks_choose_among_the_trained_directions(ly, rx, name):
  remote = Remote(ly=ly, rx=rx)
  assert NAMES[command_from_sticks(remote, ControllerCfg(), NAMES)] == name


class _Policy:
  """Stands in for the exported network: the action is the command's index."""

  commands = NAMES
  camera = CAMERA
  motors = np.arange(len(G1_MOTORS))
  default = np.linspace(-0.5, 0.5, len(G1_MOTORS))

  def __init__(self) -> None:
    self.resets, self.images = 0, []

  def reset(self) -> None:
    self.resets += 1

  def act(self, state, image, command):
    self.images.append(image)
    return np.full(len(G1_MOTORS), float(command))

  def pose_command(self, pose):
    count = len(G1_MOTORS)
    return LowCmd(
      pose.copy(), np.zeros(count), np.ones(count), np.ones(count), np.zeros(count)
    )

  def command(self, action):
    return self.pose_command(self.default + action)


class _Robot(Robot):
  def __init__(self) -> None:
    self.now, self.remote, self.sent = 0.0, Remote(), []
    self.q = np.zeros(len(G1_MOTORS))

  def read(self) -> LowState:
    return LowState(
      self.now,
      np.array([1.0, 0, 0, 0]),
      np.zeros(3),
      self.q,
      np.zeros(len(G1_MOTORS)),
      self.remote,
    )

  def write(self, command: LowCmd) -> None:
    self.sent.append(command)


class _Camera(Camera):
  intrinsics = Intrinsics(424, 240, 213.9, 213.9, 211.5, 119.5)

  def __init__(self) -> None:
    self.frames = []

  def frame(self, stamp: float, metres: float) -> None:
    depth = np.full((240, 424), round(metres * 1000.0), dtype=np.uint16)
    self.frames.append(DepthFrame(stamp, depth))

  def poll(self):
    frames, self.frames = self.frames, []
    return frames


def _controller(**cfg):
  policy, robot, camera = _Policy(), _Robot(), _Camera()
  controller = Controller(
    policy, robot, camera, ControllerCfg(**cfg), log=lambda line: None
  )
  return controller, policy, robot, camera


def test_it_starts_in_damping_and_holds_nothing():
  controller, _, robot, _ = _controller()
  command = controller.tick(0.0)
  assert controller.mode == DAMPING
  assert np.all(command.kp == 0.0) and np.all(command.kd == 8.0)
  assert robot.sent == [command]


def test_the_remote_walks_it_through_the_modes():
  controller, policy, robot, camera = _controller(stand_time=1.0)
  robot.q = np.ones(len(G1_MOTORS))
  # A does nothing before the robot stands.
  robot.remote = Remote(keys=_key("A"))
  controller.tick(0.0)
  assert controller.mode == DAMPING
  robot.remote = Remote(keys=_key("start"))
  first = controller.tick(1.0)
  assert controller.mode == STAND and np.allclose(first.q, 1.0)
  robot.remote = Remote()
  half = controller.tick(1.5)
  assert np.allclose(half.q, 0.5 + 0.5 * policy.default)
  assert np.allclose(controller.tick(9.0).q, policy.default)
  camera.frame(9.0, 1.0)
  robot.now = 9.02
  robot.remote = Remote(keys=_key("A"), ly=1.0)
  command = controller.tick(9.02)
  assert controller.mode == POLICY and policy.resets == 1
  assert np.allclose(command.q, policy.default + NAMES.index("run forward"))
  robot.remote = Remote(keys=_key("select"))
  assert np.all(controller.tick(9.04).kp == 0.0) and controller.mode == DAMPING


def test_the_policy_gets_the_frame_of_the_asked_age():
  controller, policy, robot, camera = _controller(image_age=0.07)
  controller.start_policy()
  for index in range(8):  # frames every 20 ms whose depth tells their time
    camera.frame(0.02 * index, 1.0 + 0.1 * index)
  robot.now = 0.14
  controller.tick(0.14)
  seen = (policy.images[-1][0] + 0.5) * 2.7 + 0.3
  # 70 ms before 140 ms lies between the frames of 60 and 80 ms: the older.
  assert seen == pytest.approx(1.3)
  assert controller.frame.stamp == pytest.approx(0.06)
  newest, _, robot2, camera2 = _controller(image_age=None)
  newest.start_policy()
  camera2.frame(0.0, 1.0)
  camera2.frame(0.1, 2.0)
  robot2.now = 0.14
  newest.tick(0.14)
  assert newest.frame.stamp == pytest.approx(0.1)


def test_a_quiet_camera_or_a_stale_state_ends_the_policy():
  controller, _, robot, camera = _controller()
  controller.start_policy()
  controller.tick(0.0)  # no frame has ever come
  assert controller.mode == DAMPING and controller.stopped == "no fresh depth image"
  camera.frame(0.0, 1.0)
  controller.start_policy()
  robot.now = 0.1
  controller.tick(0.1)
  assert controller.mode == POLICY
  robot.now = 0.3
  controller.tick(0.3)  # the last frame is 300 ms old
  assert controller.mode == DAMPING
  camera.frame(1.0, 1.0)
  controller.start_policy()
  robot.now = 0.9  # the robot's state is 100 ms behind the clock
  controller.tick(1.0)
  assert controller.stopped == "the robot's state is stale"
