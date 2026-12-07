"""Motion command whose clips come with box terrain."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.tasks.tracking.mdp.commands import (
  MotionCommand,
  MotionCommandCfg,
  _resolve_motion_file,
)

from supervisualmimic.terrain.boxes import pad_boxes
from supervisualmimic.terrain.obstacles import BOX_POOL_SIZE, box_name, place_boxes

DIRECTION_DIM = 15
"""Width of the one-hot direction command: stand, five walking directions, five
running directions and backward, then unused entries."""
# PHP's direction commands: 0 stand, 1 to 5 walk (forward, left 45, left 90,
# right 45, right 90), 6 to 10 the same at a run, 11 backward, then unused.
DIRECTION_TURN_RATE = (0, 0, 45, 90, -45, -90, 0, 45, 90, -45, -90, 0, 0, 0, 0)
"""Degrees per second each command turns by; positive is to the left."""
DIRECTION_LEFT_OF = (0, 2, 3, 3, 1, 4, 7, 8, 8, 6, 9, 11, 12, 13, 14)
DIRECTION_RIGHT_OF = (0, 4, 1, 2, 5, 5, 9, 6, 7, 10, 10, 11, 12, 13, 14)
"""The command of the same gait that turns one notch (45 degrees per second)
further left or right; itself where there is none."""
assert (
  len(DIRECTION_TURN_RATE)
  == len(DIRECTION_LEFT_OF)
  == len(DIRECTION_RIGHT_OF)
  == DIRECTION_DIM
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_TANGENT_FRAMES = 25
"""Frames to either side over which the reference's direction of travel is read."""


def displace_boxes(
  table: torch.Tensor,
  root_pos: torch.Tensor,
  ends: torch.Tensor,
  shift: float,
  height_scale: float,
) -> torch.Tensor:
  """Terrain the reference was not made for: ``table`` (clips, variants, pool,
  10) with every box moved ``shift`` metres along the way the reference travels
  where it passes the box, and made ``height_scale`` times as tall. ``root_pos``
  (frames, 3) is the reference's root over the clips that end at ``ends``."""
  table = table.clone()
  real = table[..., 2] > -1.0  # Padding boxes are parked far underground.
  if height_scale != 1.0:
    # A box stands on the ground, so its centre rises with its height.
    for column in (2, 9):
      table[..., column] = torch.where(
        real, table[..., column] * height_scale, table[..., column]
      )
  if shift != 0.0:
    starts = torch.cat([ends.new_zeros(1), ends[:-1]]).tolist()
    for clip, (lo, hi) in enumerate(zip(starts, ends.tolist(), strict=True)):
      path = root_pos[lo:hi, :2]
      centers = table[clip, :, :, :2]
      nearest = torch.cdist(centers.reshape(-1, 2), path).argmin(dim=-1)
      ahead = (nearest + _TANGENT_FRAMES).clamp(max=path.shape[0] - 1)
      behind = (nearest - _TANGENT_FRAMES).clamp(min=0)
      tangent = path[ahead] - path[behind]
      tangent = tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(1e-6)
      move = (shift * tangent).view_as(centers)
      table[clip, :, :, :2] += torch.where(real[clip][..., None], move, 0.0)
  return table


def load_terrain_table(
  motion_file: str | list[str], pool_size: int, device: str
) -> torch.Tensor:
  """Box terrain of every clip, ``(clips, variants, pool_size, 10)``, in the clip
  order ``MotionLoader`` uses. Clips without ``terrain_boxes`` stand on open
  ground; every clip is cut to the smallest variant count among them."""
  files = _resolve_motion_file(motion_file)
  if len(files) == 1 and os.path.isdir(files[0]):
    raise ValueError("terrain clips must be per-clip .npz files, not a packed set")
  per_clip = []
  for path in files:
    clip = np.load(path, allow_pickle=False)
    if "terrain_boxes" in clip.files:
      per_clip.append(torch.from_numpy(clip["terrain_boxes"]).to(torch.float32))
    else:
      per_clip.append(torch.zeros(0, 1, 10))
  variants = min(
    (boxes.shape[1] for boxes in per_clip if boxes.shape[0] > 0), default=1
  )
  table = torch.stack(
    [
      torch.stack(
        [
          pad_boxes(boxes[:, v] if boxes.shape[0] > 0 else boxes[:, 0], pool_size)
          for v in range(variants)
        ]
      )
      for boxes in per_clip
    ]
  )
  return table.to(device)


def load_direction_table(motion_file: str | list[str], device: str) -> torch.Tensor:
  """The direction command of every frame, ``(frames, DIRECTION_DIM)`` one-hot,
  over the clips concatenated in ``MotionLoader``'s order. Clips without
  ``vel_cmd`` get the first command, standing."""
  per_clip = []
  for path in _resolve_motion_file(motion_file):
    clip = np.load(path, allow_pickle=False)
    if "vel_cmd" in clip.files:
      direction = torch.from_numpy(clip["vel_cmd"]).to(torch.float32)
    else:
      direction = torch.zeros(clip["joint_pos"].shape[0], DIRECTION_DIM)
      direction[:, 0] = 1.0
    per_clip.append(direction)
  return torch.cat(per_clip).to(device)


def heading_of(quat: torch.Tensor) -> torch.Tensor:
  """The yaw (B,) in radians of quaternions (B, 4) in wxyz order."""
  w, x, y, z = quat.unbind(-1)
  return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class TerrainMotionCommand(MotionCommand):
  """Places each env's boxes whenever it starts a clip.

  ``terrain_ids`` indexes ``terrain_table`` (one row per clip and variant) and
  ``boxes`` holds the result, both per env and in the env's own frame, which is
  also the frame of the reference motion. ``direction`` is the per-frame
  direction command the clips were generated from.
  """

  cfg: TerrainMotionCommandCfg

  def __init__(self, cfg: TerrainMotionCommandCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    table = load_terrain_table(cfg.motion_file, cfg.box_pool_size, self.device)
    if cfg.box_shift != 0.0 or cfg.box_height_scale != 1.0:
      table = displace_boxes(
        table,
        self.motion.root_pos_w,
        self.motion.motion_ends,
        cfg.box_shift,
        cfg.box_height_scale,
      )
    self.num_variants = table.shape[1]
    self.terrain_table = table.flatten(0, 1)
    self.terrain_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.boxes = self.terrain_table[self.terrain_ids]
    self._box_entities = [env.scene[box_name(i)] for i in range(cfg.box_pool_size)]
    allowed = range(self.num_variants) if cfg.variants is None else cfg.variants
    if not all(0 <= v < self.num_variants for v in allowed):
      raise ValueError(f"variants {cfg.variants} out of range {self.num_variants}")
    self._variants = torch.tensor(list(allowed), device=self.device)
    self.direction = load_direction_table(cfg.motion_file, self.device)
    if self.direction.shape[0] != self.motion.time_step_total:
      raise ValueError("the direction commands do not match the clips' frames")

  def sync_terrain(self, env_ids: torch.Tensor) -> None:
    """Place the boxes of the clip each of ``env_ids`` is on, with a fresh
    terrain variant."""
    clips = torch.searchsorted(
      self.motion.motion_ends, self.time_steps[env_ids], right=True
    )
    variants = self._variants[torch.randint_like(clips, self._variants.numel())]
    self.terrain_ids[env_ids] = clips * self.num_variants + variants
    self.boxes[env_ids] = self.terrain_table[self.terrain_ids[env_ids]]
    place_boxes(self._env, self._box_entities, env_ids, self.boxes[env_ids])

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    self.sync_terrain(env_ids)

  def reset_to_frame(self, env_ids: torch.Tensor, frame: int) -> None:
    super().reset_to_frame(env_ids, frame)
    self.sync_terrain(env_ids)


@dataclass(kw_only=True)
class TerrainMotionCommandCfg(MotionCommandCfg):
  variants: tuple[int, ...] | None = None
  """Terrain variants an episode draws from; None allows all of them."""
  box_pool_size: int = BOX_POOL_SIZE
  box_shift: float = 0.0
  """Metres every box is moved along the reference's direction of travel, for
  testing a policy on terrain its reference was not made for."""
  box_height_scale: float = 1.0
  """Factor on every box's height, for the same."""

  def build(self, env: ManagerBasedRlEnv) -> TerrainMotionCommand:
    return TerrainMotionCommand(self, env)
