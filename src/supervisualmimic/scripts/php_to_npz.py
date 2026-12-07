"""Convert PHP (Perceptive Humanoid Parkour) motion/terrain pairs to SuperVisualMimic clips.

A PHP training bundle holds ``<name>_motion.npz`` in the Holosoma layout (root
pose packed into ``joint_pos``) next to ``<name>_terrain.npy``, the box obstacles
the motion was generated on. PHP's motion matching writes the same pairs with
the motion in its tracking layout (joints and bodies in its own order, no
names), which is read too. Each pair becomes one ``<prefix>__<name>.npz`` with
the motion fields ``MotionLoader`` reads plus:

- ``terrain_boxes`` ``(num_boxes, num_variants, 10)``: per box and terrain
  variant, ``[center(3), quat_wxyz(4), full_size(3)]`` in the motion's world
  frame. A clip on open ground has zero boxes.
- ``vel_cmd`` ``(T, 15)``: PHP's one-hot direction command per frame.

  svm convert --input data/php_bundles/motions-low-climb-76 \
    --output-dir data/my_clips --prefix low_climb_76
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import tyro

_MOTION_SUFFIX = "_motion.npz"
_TERRAIN_SUFFIX = "_terrain.npy"

_LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_WAIST = ("waist_yaw", "waist_roll", "waist_pitch")
_ARM = (
  "shoulder_pitch",
  "shoulder_roll",
  "shoulder_yaw",
  "elbow",
  "wrist_roll",
  "wrist_pitch",
  "wrist_yaw",
)
_G1_JOINT_NAMES = tuple(
  f"{name}_joint"
  for name in (
    *(f"left_{joint}" for joint in _LEG),
    *(f"right_{joint}" for joint in _LEG),
    *_WAIST,
    *(f"left_{joint}" for joint in _ARM),
    *(f"right_{joint}" for joint in _ARM),
  )
)
"""The G1's joints in the order of its MuJoCo model, which the clips use."""
# fmt: off
_TRACKING_JOINT_ORDER = (
  0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24,
  18, 25, 19, 26, 20, 27, 21, 28,
)
# fmt: on
"""The index into ``_G1_JOINT_NAMES`` of each joint of PHP's tracking layout
(``_JOINT_MAPPING`` in its ``motion_matching/utils/tracking_format.py``). Its
first body is the pelvis, the robot's root."""


def _continuous_quat(quat: np.ndarray) -> np.ndarray:
  """Unit quaternions with a consistent sign along time, starting at ``w >= 0``."""
  quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
  flips = np.sum(quat[1:] * quat[:-1], axis=-1) < 0.0
  sign = np.where(np.cumsum(flips) % 2 == 1, -1.0, 1.0)
  quat = np.concatenate([quat[:1], quat[1:] * sign[:, None]])
  return quat if quat[0, 0] >= 0.0 else -quat


def _read_holosoma(motion: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
  """The root and joint fields of a motion with the root packed into its joints."""
  joint_pos, joint_vel = motion["joint_pos"], motion["joint_vel"]
  num_joints = len(motion["joint_names"])
  if joint_pos.shape[1] != 7 + num_joints or joint_vel.shape[1] != 6 + num_joints:
    raise ValueError("the motion is not in the Holosoma layout")
  return {
    "joint_names": motion["joint_names"],
    "root_pos_w": joint_pos[:, 0:3],
    "root_quat_w": joint_pos[:, 3:7],
    # Holosoma stores the root twist in the world frame, like the body twists.
    "root_lin_vel_w": joint_vel[:, 0:3],
    "root_ang_vel_w": joint_vel[:, 3:6],
    "joint_pos": joint_pos[:, 7:],
    "joint_vel": joint_vel[:, 6:],
  }


def _read_tracking(motion: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
  """The root and joint fields of a motion in PHP's tracking layout."""
  order = np.array(_TRACKING_JOINT_ORDER)
  if motion["joint_pos"].shape[1] != len(order):
    raise ValueError("the motion is not in PHP's tracking layout")
  joint_pos = np.empty_like(motion["joint_pos"])
  joint_vel = np.empty_like(motion["joint_vel"])
  joint_pos[:, order] = motion["joint_pos"]
  joint_vel[:, order] = motion["joint_vel"]
  return {
    "joint_names": np.array(_G1_JOINT_NAMES),
    "root_pos_w": motion["body_pos_w"][:, 0],
    "root_quat_w": motion["body_quat_w"][:, 0],
    "root_lin_vel_w": motion["body_lin_vel_w"][:, 0],
    "root_ang_vel_w": motion["body_ang_vel_w"][:, 0],
    "joint_pos": joint_pos,
    "joint_vel": joint_vel,
  }


def deepest_sink(body_pos_w: np.ndarray, boxes: np.ndarray) -> float:
  """The deepest, in metres, that a body origin of ``body_pos_w`` (T, N, 3) gets
  inside a box of ``boxes`` (num_boxes, num_variants, 10), over all variants.
  Negative when every origin stays clear of every box."""
  if boxes.shape[0] == 0:
    return -np.inf
  points = body_pos_w.reshape(-1, 1, 1, 3).astype(np.float64)
  # Into each box's frame: rotate by the conjugate of its quaternion.
  offset = points - boxes[None, :, :, 0:3]
  w, xyz = boxes[None, :, :, 3:4], -boxes[None, :, :, 4:7]
  twist = 2.0 * np.cross(xyz, offset)
  local = offset + w * twist + np.cross(xyz, twist)
  inside = boxes[None, :, :, 7:10] / 2.0 - np.abs(local)
  return float(inside.min(axis=-1).max())


def convert_pair(
  motion_path: str, terrain_path: str, max_sink: float | None = None
) -> dict[str, np.ndarray] | None:
  """The clip of one motion/terrain pair, or None when the reference sinks more
  than ``max_sink`` metres into one of its boxes: motion matching places each
  skill's boxes without looking at where else the motion goes."""
  motion = np.load(motion_path, allow_pickle=False)
  try:
    read = _read_holosoma if "joint_names" in motion.files else _read_tracking
    fields = read(motion)
  except ValueError as error:
    raise ValueError(f"{motion_path}: {error}") from error

  boxes = np.load(terrain_path, allow_pickle=False)
  if boxes.ndim != 3 or boxes.shape[2] != 10:
    raise ValueError(f"{terrain_path}: expected (boxes, variants, 10)")
  if max_sink is not None and deepest_sink(motion["body_pos_w"], boxes) > max_sink:
    return None

  out = {
    "fps": motion["fps"].astype(np.float64),
    **fields,
    "root_quat_w": _continuous_quat(fields["root_quat_w"]),
    "terrain_boxes": boxes,
  }
  out = {
    k: v.astype(np.float32) if v.dtype == np.float64 and k != "fps" else v
    for k, v in out.items()
  }
  if "vel_cmd" in motion.files:
    out["vel_cmd"] = motion["vel_cmd"].astype(np.float32)
  return out


def convert(
  input: str,
  output_dir: str,
  prefix: str,
  overwrite: bool = False,
  max_sink: float | None = None,
  max_boxes: int | None = None,
) -> None:
  """Convert every motion/terrain pair in the bundle directory ``input``.
  ``prefix`` keeps clip names unique across bundles. Pairs whose reference
  sinks more than ``max_sink`` metres into a box, or with more than
  ``max_boxes`` boxes, are left out; PHP's released bundles stay within 0.013."""
  source = os.path.expanduser(input)
  motions = sorted(glob.glob(os.path.join(source, f"*{_MOTION_SUFFIX}")))
  if not motions:
    raise ValueError(f"no *{_MOTION_SUFFIX} files in {source}")
  out_dir = Path(os.path.expanduser(output_dir))
  out_dir.mkdir(parents=True, exist_ok=True)

  frames = 0
  box_counts: list[int] = []
  left_out: list[str] = []
  for motion_path in motions:
    name = os.path.basename(motion_path)[: -len(_MOTION_SUFFIX)]
    terrain_path = motion_path[: -len(_MOTION_SUFFIX)] + _TERRAIN_SUFFIX
    target = out_dir / f"{prefix}__{name}.npz"
    if target.exists() and not overwrite:
      continue
    arrays = convert_pair(motion_path, terrain_path, max_sink)
    too_many = (
      arrays is not None
      and max_boxes is not None
      and arrays["terrain_boxes"].shape[0] > max_boxes
    )
    if arrays is None or too_many:
      left_out.append(f"{name} ({'boxes' if too_many else 'sinks'})")
      continue
    np.savez(target, **arrays)
    frames += arrays["joint_pos"].shape[0]
    box_counts.append(arrays["terrain_boxes"].shape[0])

  if box_counts:
    print(
      f"[INFO] {prefix}: {len(box_counts)} clips, {frames} frames "
      f"({frames / 50 / 60:.1f} min), boxes per clip "
      f"{min(box_counts)}-{max(box_counts)} -> {out_dir}"
    )
  else:
    print(f"[INFO] {prefix}: nothing to convert (all outputs exist)")
  if left_out:
    print(f"[INFO] {prefix}: left out {len(left_out)}: {', '.join(left_out)}")


def main(argv: list[str] | None = None) -> None:
  tyro.cli(convert, args=argv)


if __name__ == "__main__":
  main()
