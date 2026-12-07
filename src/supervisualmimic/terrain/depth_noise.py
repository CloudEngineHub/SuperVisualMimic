"""What a real depth camera adds to a ray-cast image.

The model is the one PHP trains its student with (the depth observation term of
its holosoma fork), with PHP's sizes as defaults. Pixels on depth edges swap
with a neighbour or read as nothing, smooth blobs read as nothing, every pixel
carries noise and the whole image an offset. The camera also sits a little off
its nominal mount, which the camera itself applies.

PHP draws its blobs from Perlin noise that drifts over time. The encoder sees
one image at a time, so the blobs here are drawn afresh for every image, from a
smooth field with the same share of lost pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

EPISODE_NOISE_DIM = 7
"""Numbers in (-1, 1) that stay fixed over an episode: the camera's shift along
x, y and z, its tilt in roll, pitch and yaw, and the image offset."""

# PHP's thresholds. Sobel magnitudes are of depths in metres.
_EDGE = 1.0
"""Sobel magnitude from which a pixel is on a depth edge."""
_FAR_EDGE = 0.6
"""Sobel magnitude from which a pixel next to background can vanish."""
_BACKGROUND = 2.5
"""Depth in metres beyond which a pixel is background."""
_BORDER = 3
"""Width in pixels of the image border, where edges are left alone."""
_HOLE_RANGE = (0.2, 2.0)
"""Depths in metres between which a blob swallows a pixel."""
_HOLE_LATTICE = (4, 5)
"""Random values per image that the smooth blob field interpolates. With this
many, about half the images have a blob, as with PHP's Perlin noise."""


@dataclass(frozen=True)
class DepthNoiseCfg:
  """Sizes of the effects; the defaults are PHP's."""

  enabled: bool = False
  pixel_std: float = 0.03
  """Standard deviation in metres of the noise on each pixel."""
  offset_std: float = 0.03
  """Standard deviation in metres of the offset of a whole image, which stays
  the same over an episode."""
  edge_shuffle: float = 0.9
  """Share of the pixels on a depth edge that swap with a random neighbour."""
  edge_dropout: float = 0.7
  """Share of the pixels on an edge against background that read as nothing."""
  hole_share: float = 0.013
  """Share of all pixels that smooth blobs cover. PHP's Perlin noise covers 1.1
  to 1.6 percent."""
  mount_shift: float = 0.025
  """Half-range in metres, per axis, of the camera's offset from its nominal
  position. It stays the same over an episode."""
  mount_tilt: tuple[float, float, float] = (
    math.radians(2.5),
    math.radians(3.0),
    math.radians(2.5),
  )
  """Half-ranges in radians of its roll, pitch and yaw off the nominal
  orientation."""


class DepthNoise(nn.Module):
  """Turns ray-cast depth images of ``image_shape`` (height, width) into what
  the camera of ``cfg`` would report. A pixel that reads as nothing reports
  ``far``, the camera's range."""

  _sobel: torch.Tensor

  def __init__(
    self, cfg: DepthNoiseCfg, far: float, image_shape: tuple[int, int]
  ) -> None:
    super().__init__()
    self.cfg = cfg
    self._far = far
    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
    kernels = torch.stack([sobel_x, sobel_x.T]).unsqueeze(1)
    self.register_buffer("_sobel", kernels, persistent=False)
    # The level of the blob field below which lies ``hole_share`` of it.
    self._hole_level = -math.inf
    if cfg.hole_share > 0.0:
      generator = torch.Generator().manual_seed(0)
      lattice = torch.randn(4096, 1, *_HOLE_LATTICE, generator=generator)
      field = F.interpolate(
        lattice, size=image_shape, mode="bicubic", align_corners=True
      )
      self._hole_level = torch.quantile(field.flatten()[::16], cfg.hole_share).item()

  def forward(self, depth: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """``depth`` (B, H, W) in metres, clipped to the camera's range, with the
    noise on it and ``offset`` (B,), in units of ``cfg.offset_std``, added."""
    cfg, far = self.cfg, self._far
    batch, height, width = depth.shape
    device = depth.device
    gradient = F.conv2d(depth.unsqueeze(1), self._sobel, padding=1).norm(dim=1)
    inner = torch.zeros(height, width, dtype=torch.bool, device=device)
    inner[_BORDER:-_BORDER, _BORDER:-_BORDER] = True
    chance = torch.rand_like(depth)

    # Edge pixels, and the pixels around them, take the value of a neighbour.
    swaps = (gradient > _EDGE) & inner & (chance < cfg.edge_shuffle)
    swaps = F.max_pool2d(swaps.float().unsqueeze(1), 3, stride=1, padding=1) > 0.0
    rows = torch.arange(height, device=device).view(1, height, 1)
    cols = torch.arange(width, device=device).view(1, 1, width)
    rows = (rows + torch.randint(-1, 2, depth.shape, device=device)) % height
    cols = (cols + torch.randint(-1, 2, depth.shape, device=device)) % width
    neighbour = depth.flatten(1).gather(1, (rows * width + cols).flatten(1))
    depth = torch.where(swaps.squeeze(1), neighbour.view_as(depth), depth)

    # Edges against background, and smooth blobs, read as nothing.
    reach = F.max_pool2d(depth.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
    at_background = (gradient > _FAR_EDGE) & inner & (reach > _BACKGROUND)
    lost = at_background & (chance < cfg.edge_dropout)
    lattice = torch.randn(batch, 1, *_HOLE_LATTICE, device=device)
    field = F.interpolate(
      lattice, size=(height, width), mode="bicubic", align_corners=True
    ).squeeze(1)
    in_range = (depth > _HOLE_RANGE[0]) & (depth < _HOLE_RANGE[1])
    lost = lost | ((field < self._hole_level) & in_range)
    depth = torch.where(lost, far, depth)

    depth = depth + torch.randn_like(depth) * cfg.pixel_std
    return depth + (offset * cfg.offset_std).view(batch, 1, 1)


def image_offset(episode_noise: torch.Tensor) -> torch.Tensor:
  """The image offset (B,), standard normal, that ``episode_noise`` (B,
  EPISODE_NOISE_DIM) carries as a number in (-1, 1)."""
  return math.sqrt(2.0) * torch.erfinv(episode_noise[:, 6].clamp(-0.999999, 0.999999))
