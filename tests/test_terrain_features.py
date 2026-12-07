"""The height map that stands in for the probe features in the ablation."""

from __future__ import annotations

import math

import torch

from supervisualmimic.terrain.boxes import padding_boxes
from supervisualmimic.terrain.features import grid_heights

IDENTITY = torch.tensor([[1.0, 0.0, 0.0, 0.0]])


def _box(center, size) -> torch.Tensor:
  return torch.tensor([*center, 1.0, 0.0, 0.0, 0.0, *size])


def _grid(points: int = 17, spacing: float = 0.1) -> torch.Tensor:
  half = 0.5 * spacing * (points - 1)
  axis = torch.linspace(-half, half, points)
  return torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2)


def _yaw(angle: float) -> torch.Tensor:
  return torch.tensor([[math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)]])


def test_open_ground_reads_the_body_height_everywhere():
  boxes = padding_boxes(2).unsqueeze(0)
  pos = torch.tensor([[0.3, -0.2, 1.05]])
  heights = grid_heights(pos, IDENTITY, _grid(), boxes, offset=0.5)
  assert heights.shape == (1, 289)
  torch.testing.assert_close(heights, torch.full((1, 289), 0.55))


def test_a_box_ahead_shows_in_the_cells_ahead_and_turns_with_the_heading():
  # A 0.4 m high box from 0.45 m to 0.95 m ahead along +x, 0.5 m wide: its edges
  # lie between the grid's positions.
  boxes = torch.stack([_box((0.7, 0.0, 0.2), (0.5, 0.5, 0.4)), padding_boxes(1)[0]])
  boxes = boxes.unsqueeze(0)
  grid = _grid()
  pos = torch.tensor([[0.0, 0.0, 1.0]])
  heights = grid_heights(pos, IDENTITY, grid, boxes, offset=0.5)
  over = (grid[:, 0] > 0.45) & (grid[:, 0] < 0.95) & (grid[:, 1].abs() < 0.25)
  assert over.sum() > 0
  torch.testing.assert_close(heights[0, over], torch.full((int(over.sum()),), 0.1))
  torch.testing.assert_close(heights[0, ~over], torch.full((int((~over).sum()),), 0.5))

  # Facing +y, the box is to the robot's right: the cells that were ahead see
  # ground, and those 0.7 m to the right see the box.
  turned = grid_heights(pos, _yaw(math.pi / 2), grid, boxes, offset=0.5)
  right = (grid[:, 1] < -0.45) & (grid[:, 1] > -0.95) & (grid[:, 0].abs() < 0.25)
  torch.testing.assert_close(turned[0, right], torch.full((int(right.sum()),), 0.1))
  torch.testing.assert_close(turned[0, over], torch.full((int(over.sum()),), 0.5))


def test_only_the_height_of_the_body_reaches_the_gradient():
  boxes = torch.stack([_box((0.7, 0.0, 0.2), (0.5, 0.5, 0.4)), padding_boxes(1)[0]])
  pos = torch.tensor([[0.0, 0.0, 1.0]], requires_grad=True)
  grid_heights(pos, IDENTITY, _grid(), boxes.unsqueeze(0), offset=0.5).sum().backward()
  torch.testing.assert_close(pos.grad, torch.tensor([[0.0, 0.0, 289.0]]))
