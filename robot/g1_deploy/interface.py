"""The robot and its camera as the controller sees them.

``LowState`` and ``LowCmd`` carry what a policy needs of Unitree's low-level
messages of the same names, in the SDK's conventions: 29 motors in the SDK's
order, quaternions as (w, x, y, z), the gyroscope in the IMU's own frame, and
a motor that turns a command into the torque
``kp * (q - q_now) + kd * (dq - dq_now) + tau``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

G1_MOTORS = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)
"""The 29-DoF G1's motors in the order of the SDK's ``motor_state``."""

REMOTE_KEYS = (
  "R1",
  "L1",
  "start",
  "select",
  "R2",
  "L2",
  "F1",
  "F2",
  "A",
  "B",
  "X",
  "Y",
  "up",
  "right",
  "down",
  "left",
)
"""The wireless remote's buttons, by their bit in its key word."""


@dataclass
class Remote:
  """The wireless remote: sticks in (-1, 1), forward and right positive."""

  lx: float = 0.0
  ly: float = 0.0
  rx: float = 0.0
  ry: float = 0.0
  keys: int = 0

  def pressed(self, name: str) -> bool:
    return bool(self.keys >> REMOTE_KEYS.index(name) & 1)


def parse_remote(data: bytes) -> Remote:
  """The ``wireless_remote`` bytes of a ``LowState`` message."""
  (keys,) = struct.unpack_from("<H", data, 2)
  lx, rx, ry = struct.unpack_from("<3f", data, 4)
  (ly,) = struct.unpack_from("<f", data, 20)
  return Remote(lx=lx, ly=ly, rx=rx, ry=ry, keys=keys)


@dataclass
class LowState:
  stamp: float
  """Seconds on the clock the controller runs by, when the state was measured."""
  quaternion: np.ndarray
  """(4,) orientation of the pelvis IMU in the world, (w, x, y, z)."""
  gyroscope: np.ndarray
  """(3,) angular velocity in the IMU's frame, rad/s."""
  q: np.ndarray
  """(29,) motor positions in rad, in the order of ``G1_MOTORS``."""
  dq: np.ndarray
  """(29,) motor velocities in rad/s."""
  remote: Optional[Remote] = None


@dataclass
class LowCmd:
  """Position, velocity and torque targets with the gains of every motor."""

  q: np.ndarray
  dq: np.ndarray
  kp: np.ndarray
  kd: np.ndarray
  tau: np.ndarray


@dataclass
class Intrinsics:
  """A pinhole camera. ``cx`` and ``cy`` are in pixel indices: the centre of
  the first pixel is at 0."""

  width: int
  height: int
  fx: float
  fy: float
  cx: float
  cy: float


@dataclass
class DepthFrame:
  stamp: float
  """Seconds on the controller's clock when the image was taken."""
  depth: np.ndarray
  """(height, width) distances along the optical axis in ``scale`` metres; 0
  where the camera has no reading."""
  scale: float = 0.001


class Robot:
  """What the controller needs of a robot."""

  def read(self) -> LowState:
    raise NotImplementedError

  def write(self, command: LowCmd) -> None:
    raise NotImplementedError


class Camera:
  """What the controller needs of a depth camera."""

  intrinsics: Intrinsics

  def poll(self) -> List[DepthFrame]:
    """The frames that have arrived since the last call, oldest first."""
    raise NotImplementedError
