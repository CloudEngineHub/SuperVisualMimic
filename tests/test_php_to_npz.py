"""Tests for the conversion of PHP motion/terrain pairs."""

from pathlib import Path

import numpy as np

from supervisualmimic.scripts.php_to_npz import (
  _G1_JOINT_NAMES,
  _TRACKING_JOINT_ORDER,
  convert_pair,
  deepest_sink,
)

_FRAMES = 6


def _write_pair(directory: Path, motion: dict[str, np.ndarray]) -> tuple[str, str]:
  directory.mkdir()
  motion_path, terrain_path = directory / "a_motion.npz", directory / "a_terrain.npy"
  np.savez(motion_path, fps=np.array([50]), **motion)
  np.save(terrain_path, np.zeros((2, 10, 10)))
  return str(motion_path), str(terrain_path)


def test_both_layouts_of_one_motion_convert_to_the_same_clip(tmp_path: Path) -> None:
  rng = np.random.default_rng(0)
  joints = len(_G1_JOINT_NAMES)
  joint_pos = rng.normal(size=(_FRAMES, joints)).astype(np.float32)
  joint_vel = rng.normal(size=(_FRAMES, joints)).astype(np.float32)
  root_pos = rng.normal(size=(_FRAMES, 3)).astype(np.float32)
  root_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (_FRAMES, 1))
  root_twist = rng.normal(size=(_FRAMES, 6)).astype(np.float32)

  holosoma = {
    "joint_names": np.array(_G1_JOINT_NAMES),
    "joint_pos": np.concatenate([root_pos, root_quat, joint_pos], axis=1),
    "joint_vel": np.concatenate([root_twist, joint_vel], axis=1),
  }
  # PHP's tracking layout: its own joint order, and the root as the first body.
  order = np.array(_TRACKING_JOINT_ORDER)
  bodies = 3
  tracking = {
    "joint_pos": joint_pos[:, order],
    "joint_vel": joint_vel[:, order],
    "body_pos_w": np.repeat(root_pos[:, None], bodies, axis=1),
    "body_quat_w": np.repeat(root_quat[:, None], bodies, axis=1),
    "body_lin_vel_w": np.repeat(root_twist[:, None, :3], bodies, axis=1),
    "body_ang_vel_w": np.repeat(root_twist[:, None, 3:], bodies, axis=1),
  }
  tracking["body_pos_w"][:, 1:] += 1.0

  from_holosoma = convert_pair(*_write_pair(tmp_path / "holosoma", holosoma))
  from_tracking = convert_pair(*_write_pair(tmp_path / "tracking", tracking))

  assert from_holosoma is not None and from_tracking is not None
  assert sorted(from_holosoma) == sorted(from_tracking)
  for key, value in from_holosoma.items():
    np.testing.assert_array_equal(from_tracking[key], value, err_msg=key)
  np.testing.assert_array_equal(from_tracking["joint_pos"], joint_pos)
  assert from_tracking["terrain_boxes"].shape == (2, 10, 10)


def test_tracking_joint_order_names_every_joint_once() -> None:
  assert sorted(_TRACKING_JOINT_ORDER) == list(range(len(_G1_JOINT_NAMES)))


def test_deepest_sink_measures_depth_inside_a_turned_box() -> None:
  # A 2 x 1 x 1 box turned a quarter about the vertical: it is long along y.
  half = np.sqrt(0.5)
  box = np.array([[[1.0, 0.0, 0.5, half, 0.0, 0.0, half, 2.0, 1.0, 1.0]]])
  on_top = np.array([[[1.0, 0.9, 1.05]]])
  inside = np.array([[[1.0, 0.9, 0.9]]])
  beside = np.array([[[1.9, 0.0, 0.5]]])

  np.testing.assert_allclose(deepest_sink(on_top, box), -0.05, atol=1e-9)
  np.testing.assert_allclose(deepest_sink(inside, box), 0.1, atol=1e-9)
  assert deepest_sink(beside, box) < 0.0
  assert deepest_sink(inside, np.zeros((0, 1, 10))) == -np.inf


def test_a_reference_inside_a_box_is_left_out(tmp_path: Path) -> None:
  bodies = np.zeros((_FRAMES, 2, 3), dtype=np.float32)
  motion = {
    "joint_pos": np.zeros((_FRAMES, len(_G1_JOINT_NAMES)), dtype=np.float32),
    "joint_vel": np.zeros((_FRAMES, len(_G1_JOINT_NAMES)), dtype=np.float32),
    "body_pos_w": bodies,
    "body_quat_w": np.tile(np.array([1.0, 0, 0, 0], dtype=np.float32), (_FRAMES, 2, 1)),
    "body_lin_vel_w": bodies,
    "body_ang_vel_w": bodies,
  }
  motion_path, terrain_path = _write_pair(tmp_path / "pair", motion)
  box = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
  np.save(terrain_path, np.tile(box, (1, 10, 1)))

  assert convert_pair(motion_path, terrain_path, max_sink=0.02) is None
  assert convert_pair(motion_path, terrain_path) is not None
