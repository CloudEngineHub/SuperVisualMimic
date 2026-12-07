"""Box-terrain geometry: distances, normals and heights."""

import math

import pytest
import torch

from supervisualmimic.terrain.boxes import (
  height,
  nearest_box,
  pad_boxes,
  padding_boxes,
  signed_distance,
)


def _box(center, yaw, size) -> torch.Tensor:
  quat = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
  return torch.tensor([*center, *quat, *size])


def _terrain_distance(points: torch.Tensor, boxes: torch.Tensor):
  return signed_distance(points, nearest_box(points, boxes))


def test_distance_and_normal_around_an_axis_aligned_box():
  boxes = _box((1.0, 0.0, 0.25), 0.0, (1.0, 2.0, 0.5)).view(1, 1, 10)
  points = torch.tensor(
    [
      [1.0, 0.0, 0.6],  # above the top
      [1.0, 0.0, 0.4],  # inside, nearest the top
      [0.3, 0.0, 0.3],  # beside the -x face, nearer to it than to the ground
      [3.0, 0.0, 0.1],  # over open ground
    ]
  ).unsqueeze(0)
  dist, normal = _terrain_distance(points, boxes)
  torch.testing.assert_close(dist[0], torch.tensor([0.1, -0.1, 0.2, 0.1]))
  expected = torch.tensor(
    [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
  )
  torch.testing.assert_close(normal[0], expected)


def test_yawed_box_faces_follow_its_rotation():
  boxes = _box((0.0, 0.0, 0.5), math.pi / 4, (2.0, 0.2, 1.0)).view(1, 1, 10)
  # 0.3 m off the long face, along the box's local +y axis.
  offset = 0.4 * math.sqrt(0.5)
  points = torch.tensor([[[-offset, offset, 0.5]]])
  dist, normal = _terrain_distance(points, boxes)
  torch.testing.assert_close(dist, torch.tensor([[0.3]]), atol=1e-6, rtol=0)
  expected = torch.tensor([[[-math.sqrt(0.5), math.sqrt(0.5), 0.0]]])
  torch.testing.assert_close(normal, expected, atol=1e-6, rtol=0)


def test_nearest_box_ignores_padding_and_distance_has_a_gradient():
  real = _box((0.0, 0.0, 0.2), 0.0, (0.4, 0.4, 0.4))
  boxes = pad_boxes(real.unsqueeze(0), 4).unsqueeze(0)
  points = torch.tensor([[[0.0, 0.0, 0.5]]], requires_grad=True)
  chosen = nearest_box(points, boxes)
  torch.testing.assert_close(chosen[0, 0], real)
  dist, _ = signed_distance(points, chosen)
  dist.sum().backward()
  torch.testing.assert_close(points.grad, torch.tensor([[[0.0, 0.0, 1.0]]]))


def test_height_is_the_top_of_the_tallest_box_under_a_point():
  boxes = torch.stack(
    [
      _box((0.0, 0.0, 0.2), 0.0, (1.0, 1.0, 0.4)),
      _box((0.2, 0.0, 0.35), 0.0, (0.4, 0.4, 0.7)),
      padding_boxes(1)[0],
    ]
  ).unsqueeze(0)
  points = torch.tensor([[[0.2, 0.0], [-0.4, 0.0], [2.0, 0.0]]])
  torch.testing.assert_close(height(points, boxes), torch.tensor([[0.7, 0.4, 0.0]]))


def test_displace_boxes_moves_along_the_path_and_scales_height():
  from supervisualmimic.terrain.boxes import pad_boxes
  from supervisualmimic.terrain.command import displace_boxes

  # One clip walking along +x, one box on its way and the padding of the pool.
  frames = 200
  root = torch.zeros(frames, 3)
  root[:, 0] = torch.linspace(0.0, 4.0, frames)
  box = torch.tensor([[2.0, 0.1, 0.25, 1.0, 0.0, 0.0, 0.0, 0.6, 1.0, 0.5]])
  table = pad_boxes(box, 3)[None, None]
  ends = torch.tensor([frames])

  moved = displace_boxes(table, root, ends, shift=0.3, height_scale=1.2)

  assert torch.allclose(moved[0, 0, 0, :2], torch.tensor([2.3, 0.1]), atol=1e-4)
  assert moved[0, 0, 0, 9].item() == pytest.approx(0.6)
  assert moved[0, 0, 0, 2].item() == pytest.approx(0.3)
  # The padding stays where no query reaches it, and the input is untouched.
  assert torch.equal(moved[0, 0, 1:], table[0, 0, 1:])
  assert table[0, 0, 0, 0].item() == pytest.approx(2.0)
