"""An exported policy and the observation it was trained on.

Reads ``policy.onnx`` and ``meta.json`` of a directory that
``export_vision.py`` wrote. The observation is rebuilt here from the robot's
low-level state alone: gravity in the pelvis frame, the gyroscope, joint
positions relative to the default pose, joint velocities and the last action,
over the last ``history_length`` control steps.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from g1_deploy.interface import G1_MOTORS, LowCmd, LowState

_OBS_TERMS = ["projected_gravity", "base_ang_vel", "joint_pos", "joint_vel", "actions"]


def gravity_in_body(quaternion: np.ndarray) -> np.ndarray:
  """The unit vector along gravity in the frame of a body with orientation
  ``quaternion`` (w, x, y, z)."""
  w, x, y, z = quaternion / np.linalg.norm(quaternion)
  return np.array(
    [2.0 * (w * y - x * z), -2.0 * (y * z + w * x), 2.0 * (x * x + y * y) - 1.0]
  )


class Policy:
  def __init__(self, directory: str, threads: int = 1) -> None:
    import onnxruntime

    root = Path(directory).expanduser()
    self.meta = meta = json.loads((root / "meta.json").read_text())
    if meta["obs_terms"] != _OBS_TERMS:
      raise ValueError(f"this runner builds {_OBS_TERMS}, not {meta['obs_terms']}")
    if "stiffness" not in meta:
      raise ValueError(
        f"{root / 'meta.json'} has no motor gains: export the policy again"
      )
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    self._session = onnxruntime.InferenceSession(
      str(root / "policy.onnx"), options, providers=["CPUExecutionProvider"]
    )
    # The policy's joints, each by the index of its motor.
    self.motors = np.array([G1_MOTORS.index(name) for name in meta["joint_names"]])
    if sorted(self.motors.tolist()) != list(range(len(G1_MOTORS))):
      raise ValueError("the policy does not drive every motor exactly once")
    self.default = np.array(meta["default_joint_pos"])
    self.scale = np.array(meta["action_scale"])
    self.stiffness = np.array(meta["stiffness"])
    self.damping = np.array(meta["damping"])
    self.num_actions = len(self.default)
    self.commands = list(meta["commands"])
    self.control_dt = float(meta["control_dt"])
    self.camera = meta["camera"]
    self._frames = int(meta["history_length"])
    self.reset()

  def reset(self) -> None:
    """Forget the past: the next observation fills the whole history."""
    self._history: Optional[np.ndarray] = None
    self.last_action = np.zeros(self.num_actions)

  def observe(self, state: LowState) -> np.ndarray:
    return np.concatenate(
      [
        gravity_in_body(state.quaternion),
        state.gyroscope,
        state.q[self.motors] - self.default,
        state.dq[self.motors],
        self.last_action,
      ]
    )

  def act(self, state: LowState, image: np.ndarray, command: int) -> np.ndarray:
    """One control step: the action for ``state``, the depth ``image`` (pixels,)
    in the policy's scale and the index ``command`` of a direction."""
    obs = self.observe(state)
    if self._history is None:
      self._history = np.repeat(obs[None], self._frames, axis=0)
    else:
      self._history = np.concatenate([self._history[1:], obs[None]])
    one_hot = np.zeros((1, len(self.commands)), dtype=np.float32)
    one_hot[0, command] = 1.0
    (action,) = self._session.run(
      ["action"],
      {
        "history": self._history[None].astype(np.float32),
        "depth": image[None].astype(np.float32),
        "command": one_hot,
      },
    )
    self.last_action = action[0].astype(np.float64)
    return self.last_action

  def pose_command(self, pose: np.ndarray) -> LowCmd:
    """The motor command that holds the joints at ``pose``, given in the
    policy's joint order, with the gains the policy was trained with."""
    count = len(G1_MOTORS)
    command = LowCmd(*(np.zeros(count) for _ in range(5)))
    command.q[self.motors] = pose
    command.kp[self.motors] = self.stiffness
    command.kd[self.motors] = self.damping
    return command

  def command(self, action: np.ndarray) -> LowCmd:
    """The motor command of ``action``."""
    return self.pose_command(self.default + self.scale * action)
