"""The plain-MuJoCo runner casts its camera's rays as the training camera does."""

from __future__ import annotations

import numpy as np
import torch

from supervisualmimic.scripts import sim2sim
from supervisualmimic.terrain import depth


def _rays(count: int, generator: np.random.Generator) -> np.ndarray:
  rays = generator.normal(size=(count, 3))
  return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def test_rays_at_boxes_and_ground_match_the_training_camera():
  generator = np.random.default_rng(0)
  origin = np.array([0.2, -0.1, 1.3])
  directions = _rays(4000, generator)
  boxes = np.zeros((6, 10))
  boxes[:, 0:2] = generator.uniform(-3.0, 3.0, size=(6, 2))
  boxes[:, 2] = generator.uniform(0.1, 0.8, size=6)
  yaw = generator.uniform(-np.pi, np.pi, size=6)
  boxes[:, 3], boxes[:, 6] = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
  boxes[:, 7:10] = generator.uniform(0.2, 1.6, size=(6, 3))

  ours = sim2sim.cast_rays(origin, directions, boxes)
  theirs = depth.cast_rays(
    torch.from_numpy(origin)[None],
    torch.from_numpy(directions)[None],
    torch.from_numpy(boxes)[None],
  )[0].numpy()
  assert (ours < 100.0).any() and (ours > 100.0).any()
  np.testing.assert_allclose(ours, theirs, rtol=1e-9, atol=1e-9)


def test_rays_at_capsules_match_the_training_camera():
  generator = np.random.default_rng(1)
  origin = np.array([0.0, 0.0, 1.2])
  directions = _rays(4000, generator)
  start = generator.uniform(-1.0, 1.0, size=(8, 3))
  end = start + generator.uniform(-0.4, 0.4, size=(8, 3))
  end[0] = start[0]  # a sphere
  radius = generator.uniform(0.03, 0.2, size=8)

  ours = sim2sim.cast_rays_at_capsules(origin, directions, start, end, radius)
  theirs = depth.cast_rays_at_capsules(
    torch.from_numpy(origin)[None],
    torch.from_numpy(directions)[None],
    torch.from_numpy(start)[None],
    torch.from_numpy(end)[None],
    torch.from_numpy(radius),
  )[0].numpy()
  assert (ours < 100.0).any() and (ours > 100.0).any()
  np.testing.assert_allclose(ours, theirs, rtol=1e-9, atol=1e-9)
