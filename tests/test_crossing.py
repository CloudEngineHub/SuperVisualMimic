"""Obstacles on a reference path, and whether a robot crossed them."""

import math

import torch

from supervisualmimic.terrain.boxes import footprint, pad_boxes
from supervisualmimic.terrain.crossing import Crossings, find_obstacles


def _box(center, yaw, size) -> torch.Tensor:
  quat = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
  return torch.tensor([*center, *quat, *size])


def _straight(length: float, step: float = 0.02) -> torch.Tensor:
  """A path (1, T, 2) along +x from the origin, ``step`` metres a frame."""
  x = torch.arange(0.0, length, step)
  return torch.stack([x, torch.zeros_like(x)], dim=-1).unsqueeze(0)


def _boxes(*boxes: torch.Tensor) -> torch.Tensor:
  return pad_boxes(torch.stack(boxes), 4).unsqueeze(0)


def _obstacles(path: torch.Tensor, boxes: torch.Tensor, gap: int = 25):
  return find_obstacles(path, torch.tensor([path.shape[1]]), boxes, gap)


def _walk(crossings: Crossings, points: list[tuple[float, float]]) -> int:
  for point in points:
    crossings.update(torch.tensor([point]), torch.ones(1, dtype=torch.bool))
  return int(crossings.crossed[0])


def test_footprint_follows_the_yaw_and_skips_the_padding():
  boxes = _boxes(_box((1.0, 0.0, 0.2), math.pi / 2, (2.0, 0.4, 0.4)))
  points = torch.tensor([[[1.0, 0.9], [1.9, 0.0], [0.0, 0.0]]])
  over = footprint(points, boxes)
  # The box is long along y once turned; the padding sits under the origin.
  assert over[0, :, 0].tolist() == [True, False, False]
  assert not over[0, :, 1:].any()


def test_an_obstacle_is_a_stretch_of_the_path_over_boxes():
  on_path = _box((2.5, 0.0, 0.2), 0.0, (1.0, 1.0, 0.4))
  beside = _box((4.0, 2.0, 0.2), 0.0, (1.0, 1.0, 0.4))
  path = _straight(6.0)
  obstacles = _obstacles(path, _boxes(on_path, beside))
  assert obstacles.exists.tolist() == [[True]]
  assert obstacles.boxes[0, 0].tolist() == [True, False, False, False]
  first, last = int(obstacles.first[0, 0]), int(obstacles.last[0, 0])
  torch.testing.assert_close(path[0, first, 0], torch.tensor(2.0), atol=0.011, rtol=0)
  torch.testing.assert_close(path[0, last, 0], torch.tensor(3.0), atol=0.011, rtol=0)
  torch.testing.assert_close(obstacles.exit_heading[0, 0], torch.tensor([1.0, 0.0]))
  assert 3.0 < float(obstacles.exit_point[0, 0, 0]) < 3.05


def test_boxes_close_in_time_are_one_obstacle_and_others_are_not():
  near = [_box((x, 0.0, 0.2), 0.0, (0.5, 1.0, 0.4)) for x in (2.0, 2.7)]
  far = [_box((x, 0.0, 0.2), 0.0, (0.5, 1.0, 0.4)) for x in (2.0, 4.0)]
  # 0.2 m between the near boxes is 10 frames; 1.5 m between the far ones, 75.
  one = _obstacles(_straight(6.0), _boxes(*near))
  assert one.exists.tolist() == [[True]]
  assert one.boxes[0, 0].tolist() == [True, True, False, False]
  two = _obstacles(_straight(6.0), _boxes(*far))
  assert two.exists.tolist() == [[True, True]]
  assert two.boxes[0].tolist() == [
    [True, False, False, False],
    [False, True] + [False] * 2,
  ]


def test_a_clip_over_open_ground_has_no_obstacle():
  path = torch.cat([_straight(3.0), _straight(3.0)])
  boxes = torch.cat([_boxes(_box((2.5, 2.0, 0.2), 0.0, (1.0, 1.0, 0.4)))] * 2)
  obstacles = find_obstacles(path, torch.tensor([150, 150]), boxes, 25)
  assert obstacles.exists.shape == (2, 0)
  crossings = Crossings(obstacles, boxes, beyond=0.5)
  crossings.update(torch.zeros(2, 2), torch.ones(2, dtype=torch.bool))
  assert crossings.count.tolist() == [0, 0] and crossings.crossed.tolist() == [0, 0]


def test_frames_after_the_end_of_a_clip_do_not_count():
  boxes = _boxes(_box((2.5, 0.0, 0.2), 0.0, (1.0, 1.0, 0.4)))
  obstacles = find_obstacles(_straight(6.0), torch.tensor([90]), boxes, 25)
  # The clip ends 1.8 m along, before the box.
  assert not obstacles.exists.any()


def _crossings(beyond: float = 0.5) -> Crossings:
  boxes = _boxes(_box((2.5, 0.0, 0.2), 0.0, (1.0, 1.0, 0.4)))
  return Crossings(_obstacles(_straight(6.0), boxes), boxes, beyond)


def test_a_robot_crosses_by_going_over_and_on_beyond():
  crossings = _crossings()
  assert _walk(crossings, [(1.0, 0.0), (2.5, 0.3)]) == 0
  # Off the box, but not yet half a metre past where the reference left it.
  assert _walk(crossings, [(3.3, 0.3)]) == 0
  assert _walk(crossings, [(3.6, 0.3)]) == 1
  assert crossings.count.tolist() == [1]


def test_going_around_or_turning_back_is_not_crossing():
  around = _crossings()
  assert _walk(around, [(1.0, 0.8), (2.5, 0.8), (4.0, 0.8), (5.0, 0.0)]) == 0
  back = _crossings()
  assert _walk(back, [(1.0, 0.0), (2.2, 0.0), (1.0, 0.0)]) == 0


def test_a_robot_that_is_not_active_is_not_recorded():
  crossings = _crossings()
  inactive = torch.zeros(1, dtype=torch.bool)
  for point in [(2.5, 0.0), (4.0, 0.0)]:
    crossings.update(torch.tensor([point]), inactive)
  assert crossings.crossed.tolist() == [0]


def test_the_mask_says_which_obstacles_were_crossed():
  # Two boxes on a straight path; the robot goes around the first and over the
  # second.
  boxes = _boxes(
    _box((1.5, 0.0, 0.2), 0.0, (0.6, 1.0, 0.4)),
    _box((4.0, 0.0, 0.2), 0.0, (0.6, 1.0, 0.4)),
  )
  crossings = Crossings(_obstacles(_straight(6.0), boxes), boxes, 0.5)
  assert crossings.count.tolist() == [2]
  _walk(crossings, [(1.0, 0.9), (2.5, 0.9), (3.0, 0.0), (4.0, 0.0), (5.0, 0.0)])
  assert crossings.crossed.tolist() == [1]
  assert crossings.crossed_mask.tolist() == [0b10]
