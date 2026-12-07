"""Geometry of box obstacles standing on the ground plane ``z = 0``.

A box is ``[center(3), quat_wxyz(4), full_size(3)]`` and only yaws: its local z
axis is the world's. Box sets are padded to a fixed count per batch entry with
``padding_boxes``, small boxes parked far underground, out of reach of every
query. All functions are batched.
"""

from __future__ import annotations

import torch

BOX_DIM = 10
_FAR = 1.0e3


def padding_boxes(count: int, device: str | torch.device = "cpu") -> torch.Tensor:
  """``(count, 10)`` boxes that no query can reach."""
  boxes = torch.zeros(count, BOX_DIM, device=device)
  boxes[:, 2] = -_FAR
  boxes[:, 3] = 1.0
  boxes[:, 7:10] = 0.1
  return boxes


def pad_boxes(boxes: torch.Tensor, count: int) -> torch.Tensor:
  """Pad ``(n, 10)`` boxes to ``(count, 10)``."""
  if boxes.shape[0] > count:
    raise ValueError(f"{boxes.shape[0]} boxes do not fit a pool of {count}")
  padding = padding_boxes(count - boxes.shape[0], boxes.device)
  return torch.cat([boxes.to(torch.float32), padding])


def _yaw_cos_sin(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Cosine and sine of the yaw of a z-axis rotation quaternion (wxyz)."""
  w, z = quat[..., 0], quat[..., 3]
  return w * w - z * z, 2.0 * w * z


def _to_local(points: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
  """``points`` (..., 3) in the frame of ``box`` (..., 10), broadcast together."""
  rel = points - box[..., 0:3]
  cos, sin = _yaw_cos_sin(box[..., 3:7])
  x = cos * rel[..., 0] + sin * rel[..., 1]
  y = -sin * rel[..., 0] + cos * rel[..., 1]
  return torch.stack([x, y, rel[..., 2]], dim=-1)


def _box_distance(local: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
  """Signed distance of box-frame points to the box surface."""
  q = local.abs() - half
  return q.clamp(min=0.0).norm(dim=-1) + q.max(dim=-1).values.clamp(max=0.0)


@torch.no_grad()
def nearest_box(points: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
  """For each of ``points`` (B, P, 3), the box (B, P, 10) of ``boxes`` (B, K, 10)
  whose surface is nearest. The choice carries no gradient."""
  local = _to_local(points.unsqueeze(2), boxes.unsqueeze(1))
  nearest = _box_distance(local, 0.5 * boxes[:, None, :, 7:10]).argmin(dim=-1)
  return boxes.gather(1, nearest.unsqueeze(-1).expand(-1, -1, BOX_DIM))


@torch.no_grad()
def box_clearance(points: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
  """Signed distance (B, P) from ``points`` (B, P, 3) to the nearest of ``boxes``
  (B, K, 10), leaving the ground out."""
  local = _to_local(points.unsqueeze(2), boxes.unsqueeze(1))
  return _box_distance(local, 0.5 * boxes[:, None, :, 7:10]).min(dim=-1).values


def signed_distance(
  points: torch.Tensor, box: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Signed distance from each of ``points`` (..., 3) to the terrain surface made
  of its ``box`` (..., 10) and the ground: negative inside the box or below
  ground. Differentiable in ``points``.

  Returns the distance (...) and the world-frame unit normal (..., 3) of the
  nearer surface, pointing away from the terrain.
  """
  local = _to_local(points, box)
  q = local.abs() - 0.5 * box[..., 7:10]
  outside = q.clamp(min=0.0)
  outside_dist = outside.norm(dim=-1)
  dist = outside_dist + q.max(dim=-1).values.clamp(max=0.0)

  # Outside, the normal points from the closest surface point to the query; inside,
  # along the axis of the nearest face.
  inside_axis = torch.nn.functional.one_hot(q.argmax(dim=-1), 3).to(q.dtype)
  direction = torch.where(
    (outside_dist > 0.0).unsqueeze(-1),
    outside / outside_dist.clamp(min=1e-9).unsqueeze(-1),
    inside_axis,
  )
  normal_local = direction * torch.where(local >= 0.0, 1.0, -1.0)
  cos, sin = _yaw_cos_sin(box[..., 3:7])
  normal = torch.stack(
    [
      cos * normal_local[..., 0] - sin * normal_local[..., 1],
      sin * normal_local[..., 0] + cos * normal_local[..., 1],
      normal_local[..., 2],
    ],
    dim=-1,
  )

  ground_dist = points[..., 2]
  use_ground = ground_dist < dist
  up = torch.zeros_like(normal)
  up[..., 2] = 1.0
  normal = torch.where(use_ground.unsqueeze(-1), up, normal)
  return torch.where(use_ground, ground_dist, dist), normal


def footprint(points_xy: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
  """Whether (B, P, K) each of ``points_xy`` (B, P, 2) lies over each of ``boxes``
  (B, K, 10), at any height. No point lies over a box below the ground, as the
  padding is."""
  points = torch.cat([points_xy, torch.zeros_like(points_xy[..., :1])], dim=-1)
  local = _to_local(points.unsqueeze(2), boxes.unsqueeze(1))
  inside = (local[..., :2].abs() <= 0.5 * boxes[:, None, :, 7:9]).all(dim=-1)
  return inside & (_top(boxes) > 0.0)[:, None, :]


def _top(boxes: torch.Tensor) -> torch.Tensor:
  """Height (..., K) of the top face of ``boxes`` (..., K, 10)."""
  return boxes[..., 2] + 0.5 * boxes[..., 9]


def height(points_xy: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
  """Terrain height (B, P) under ``points_xy`` (B, P, 2): the top of the tallest
  box of ``boxes`` (B, K, 10) whose footprint holds the point, or the ground's 0."""
  top = _top(boxes)[:, None, :]
  inside = footprint(points_xy, boxes)
  return torch.where(inside, top, torch.zeros_like(top)).max(dim=-1).values
