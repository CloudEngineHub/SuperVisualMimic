"""Capsules fitted to mesh vertices."""

import numpy as np
import pytest

from supervisualmimic.terrain.body_shape import fit_capsule


def _tube(length: float, radius: float, rng: np.random.Generator) -> np.ndarray:
  """Points on the side of a cylinder along x, centred on the origin."""
  angle = rng.uniform(0.0, 2.0 * np.pi, 4000)
  along = rng.uniform(-0.5 * length, 0.5 * length, 4000)
  return np.stack([along, radius * np.cos(angle), radius * np.sin(angle)], axis=1)


def test_fit_recovers_a_tube_in_any_pose() -> None:
  rng = np.random.default_rng(0)
  # A rotation about a tilted axis, and an offset.
  rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
  offset = np.array([0.3, -0.2, 0.5])
  vertices = _tube(0.4, 0.05, rng) @ rotation.T + offset

  start, end, radius = fit_capsule(vertices)

  assert radius == pytest.approx(0.05, rel=1e-3)
  # The rounded ends reach the ends of the tube.
  assert np.linalg.norm(end - start) + 2.0 * radius == pytest.approx(0.4, rel=1e-2)
  assert 0.5 * (start + end) == pytest.approx(offset, abs=5e-3)
  axis = (end - start) / np.linalg.norm(end - start)
  assert abs(axis @ rotation[:, 0]) == pytest.approx(1.0, abs=1e-3)


def test_fit_of_a_shape_no_longer_than_wide_is_a_sphere() -> None:
  # The corners of a box, longest along x: they are further from that axis than
  # the box reaches along it.
  corners = np.array(
    [[x, y, z] for x in (-0.05, 0.05) for y in (-0.04, 0.04) for z in (-0.04, 0.04)]
  )
  start, end, radius = fit_capsule(corners + 1.0)
  assert start == pytest.approx(end)
  assert start == pytest.approx(np.ones(3))
  assert radius == pytest.approx(np.hypot(0.04, 0.04))
