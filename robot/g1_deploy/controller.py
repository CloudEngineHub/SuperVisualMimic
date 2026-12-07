"""The control loop of the robot: one ``tick`` per control step.

A tick reads the robot's state, takes the camera frame of the right age, runs
the policy and writes the motor command. The loop that calls it keeps the
time; nothing here sleeps or reads a clock, so the same code runs on the robot
and against a simulated one.

Three modes. ``damping`` resists motion and holds nothing; the controller
starts there and returns there whenever something is wrong. ``stand`` moves
the joints to the policy's default pose over a few seconds. ``policy`` hands
the motors to the policy. On the remote: ``start`` stands the robot up, ``A``
starts the policy, ``select`` returns to damping.

There is no check on the robot's tilt or its joint speeds: the motions include
rolls and vaults, which no such limit tells from a fall.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from g1_deploy.depth import DepthProcessor, FrameBuffer
from g1_deploy.interface import Camera, DepthFrame, LowCmd, Remote, Robot
from g1_deploy.policy import Policy

DAMPING, STAND, POLICY = "damping", "stand", "policy"


@dataclass
class ControllerCfg:
  image_age: Optional[float] = 0.07
  """Seconds: the policy is given the frame taken nearest to this long ago. It
  was trained on images 3 to 4 control steps (60 to 80 ms) old. None gives it
  the newest frame."""
  image_timeout: float = 0.25
  """Seconds without a frame newer than this end the policy."""
  state_timeout: float = 0.05
  """Seconds: a robot state older than this ends the policy."""
  stand_time: float = 3.0
  """Seconds over which ``stand`` moves the joints to the default pose."""
  damping: float = 8.0
  """The velocity gain of every motor in ``damping``."""
  walk_stick: float = 0.2
  """Left stick forward beyond which the robot walks."""
  run_stick: float = 0.75
  """Left stick forward beyond which it runs."""
  turn_stick: float = 0.25
  """Right stick sideways beyond which it turns at 45 degrees a second."""
  sharp_turn_stick: float = 0.75
  """Right stick sideways beyond which it turns at 90 degrees a second."""


def command_from_sticks(remote: Remote, cfg: ControllerCfg, names: list) -> int:
  """The index in ``names`` of the direction the remote's sticks ask for: left
  stick forward to walk or run and back to walk backward, right stick sideways
  to turn while moving forward."""
  if remote.ly < -cfg.walk_stick:
    return names.index("backward")
  if remote.ly < cfg.walk_stick:
    return names.index("stand")
  gait = "run" if remote.ly >= cfg.run_stick else "walk"
  turn = abs(remote.rx)
  if turn < cfg.turn_stick:
    return names.index(f"{gait} forward")
  side = "right" if remote.rx > 0.0 else "left"
  rate = 90 if turn >= cfg.sharp_turn_stick else 45
  return names.index(f"{gait} {side} {rate}")


class Controller:
  def __init__(
    self,
    policy: Policy,
    robot: Robot,
    camera: Camera,
    cfg: Optional[ControllerCfg] = None,
    log: Callable[[str], None] = print,
  ) -> None:
    self.policy, self.robot, self.camera = policy, robot, camera
    self.cfg = cfg or ControllerCfg()
    self._log = log
    self._depth = DepthProcessor(policy.camera, camera.intrinsics)
    if self._depth.covered < 1.0:
      log(
        f"the camera sees only {self._depth.covered:.1%} of the policy's image; "
        "the rest reads as nothing"
      )
    self.frames = FrameBuffer()
    self.mode = DAMPING
    self.command = policy.commands.index("stand")
    """The direction the policy is given; the remote's sticks set it."""
    self.follow_remote = True
    self.stopped: Optional[str] = None
    """Why the controller last left the policy on its own, if it did."""
    self.image: Optional[np.ndarray] = None
    """The image the policy was last given, and the frame it came from."""
    self.frame: Optional[DepthFrame] = None
    self._stand_from: Optional[np.ndarray] = None
    self._stand_start = 0.0
    self._keys = 0

  def damp(self, reason: Optional[str] = None) -> None:
    if reason is not None and self.mode != DAMPING:
      self.stopped = reason
      self._log(f"to damping: {reason}")
    self.mode = DAMPING

  def stand(self, now: float) -> None:
    self.mode, self._stand_from, self._stand_start = STAND, None, now

  def start_policy(self) -> None:
    self.policy.reset()
    self.mode, self.stopped = POLICY, None

  def _read_remote(self, remote: Optional[Remote], now: float) -> None:
    if remote is None:
      return
    # Buttons act when they go down, not while they are held.
    fresh = Remote(keys=remote.keys & ~self._keys)
    self._keys = remote.keys
    if fresh.pressed("select"):
      self.damp()
    elif fresh.pressed("start"):
      self.stand(now)
    elif fresh.pressed("A") and self.mode == STAND:
      self.start_policy()
    if self.follow_remote:
      self.command = command_from_sticks(remote, self.cfg, self.policy.commands)

  def _damping_command(self) -> LowCmd:
    count = len(self.policy.motors)
    command = LowCmd(*(np.zeros(count) for _ in range(5)))
    command.kd[:] = self.cfg.damping
    return command

  def _stand_command(self, state_q: np.ndarray, now: float) -> LowCmd:
    if self._stand_from is None:
      self._stand_from = state_q[self.policy.motors].copy()
    share = min(1.0, (now - self._stand_start) / self.cfg.stand_time)
    pose = (1.0 - share) * self._stand_from + share * self.policy.default
    return self.policy.pose_command(pose)

  def _image(self, now: float) -> Optional[np.ndarray]:
    """The policy's image at ``now``, or None when the camera has gone quiet."""
    frames, cfg = self.frames, self.cfg
    newest = frames.newest
    if newest is None or now - newest.stamp > cfg.image_timeout:
      return None
    frame = newest if cfg.image_age is None else frames.nearest(now - cfg.image_age)
    if frame is not self.frame:
      self.frame, self.image = frame, self._depth(frame)
    return self.image

  def tick(self, now: float) -> LowCmd:
    """One control step at time ``now`` on the clock of the robot's states and
    the camera's frames."""
    state = self.robot.read()
    self.frames.extend(self.camera.poll())
    self._read_remote(state.remote, now)
    if self.mode == POLICY:
      image = self._image(now)
      if now - state.stamp > self.cfg.state_timeout:
        self.damp("the robot's state is stale")
      elif image is None:
        self.damp("no fresh depth image")
    if self.mode == POLICY:
      command = self.policy.command(self.policy.act(state, image, self.command))
    elif self.mode == STAND:
      command = self._stand_command(state.q, now)
    else:
      command = self._damping_command()
    self.robot.write(command)
    return command
