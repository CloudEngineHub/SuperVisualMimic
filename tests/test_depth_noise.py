"""A real camera's noise on ray-cast depth images."""

import math

import pytest
import torch

from supervisualmimic.terrain.depth_noise import DepthNoise, DepthNoiseCfg, image_offset

SHAPE = (58, 87)
FAR = 3.0
QUIET = dict(
  pixel_std=0.0, offset_std=0.0, edge_shuffle=0.0, edge_dropout=0.0, hole_share=0.0
)


def _noise(**sizes) -> DepthNoise:
  return DepthNoise(DepthNoiseCfg(enabled=True, **{**QUIET, **sizes}), FAR, SHAPE)


def _flat(depth: float, batch: int = 64) -> torch.Tensor:
  return torch.full((batch, *SHAPE), depth)


def test_no_effect_leaves_the_image_alone() -> None:
  torch.manual_seed(0)
  image = torch.rand(8, *SHAPE) * 2.0 + 0.5
  assert (_noise()(image, torch.zeros(8)) == image).all()


def test_pixel_noise_and_image_offset() -> None:
  torch.manual_seed(0)
  offset = torch.linspace(-2.0, 2.0, 64)
  noisy = _noise(pixel_std=0.03, offset_std=0.05)(_flat(1.0), offset) - 1.0
  assert noisy.mean(dim=(1, 2)) == pytest.approx(0.05 * offset, abs=3e-3)
  assert (noisy - noisy.mean(dim=(1, 2), keepdim=True)).std().item() == pytest.approx(
    0.03, rel=0.05
  )


def test_holes_cover_their_share_of_pixels_in_range() -> None:
  torch.manual_seed(0)
  noise = _noise(hole_share=0.013)
  lost = noise(_flat(1.0, batch=2048), torch.zeros(2048)) == FAR
  assert lost.float().mean().item() == pytest.approx(0.013, rel=0.15)
  # About half the images have a blob, and a blob is a patch, not specks.
  per_image = lost.float().mean(dim=(1, 2))
  assert 0.35 < (per_image > 0).float().mean().item() < 0.75
  assert per_image[per_image > 0].mean().item() > 0.01
  # Background is out of a blob's range.
  assert (noise(_flat(2.5), torch.zeros(64)) == 2.5).all()


def _step_image(near: float, far: float) -> torch.Tensor:
  """A near surface on the left half and a far one on the right."""
  image = _flat(near)
  image[:, :, SHAPE[1] // 2 :] = far
  return image


def test_edges_against_background_drop_out() -> None:
  torch.manual_seed(0)
  image = _step_image(1.0, 2.9)
  noisy = _noise(edge_dropout=0.7)(image, torch.zeros(64))
  changed = noisy != image
  middle = SHAPE[1] // 2
  # Only the two columns at the step change, and not along the image border.
  assert not changed[:, :, : middle - 1].any() and not changed[:, :, middle + 1 :].any()
  assert not changed[:, :3].any() and not changed[:, -3:].any()
  near_side = changed[:, 3:-3, middle - 1]
  assert near_side.float().mean().item() == pytest.approx(0.7, abs=0.03)
  assert (noisy[changed] == FAR).all()


def test_edge_pixels_swap_with_neighbours() -> None:
  torch.manual_seed(0)
  image = _step_image(1.0, 2.0)
  noisy = _noise(edge_shuffle=0.9)(image, torch.zeros(64))
  changed = noisy != image
  middle = SHAPE[1] // 2
  # Swaps reach one pixel past the edge columns and only trade the two depths.
  assert changed.any()
  assert not changed[:, :, : middle - 2].any() and not changed[:, :, middle + 2 :].any()
  assert set(noisy.unique().tolist()) == {1.0, 2.0}


def test_image_offset_is_standard_normal() -> None:
  noise = torch.zeros(5, 7)
  noise[:, 6] = torch.tensor([-0.6827, 0.0, 0.6827, 0.9545, 1.0])
  offset = image_offset(noise)
  assert offset[:4].tolist() == pytest.approx([-1.0, 0.0, 1.0, 2.0], abs=2e-3)
  assert math.isfinite(offset[4].item())
