"""The depth image inset of the evaluation videos."""

import numpy as np
import torch

from supervisualmimic.scripts.evaluate import _DepthInset

_IMAGE_SHAPE = (58, 87)


def _depth() -> torch.Tensor:
  """Two images: near on the left and far on the right, and the reverse."""
  ramp = torch.linspace(-0.5, 0.5, _IMAGE_SHAPE[1]).expand(*_IMAGE_SHAPE)
  return torch.stack([ramp, -ramp])


def test_tiles_are_bright_near_and_dark_far() -> None:
  tiles = _DepthInset(_IMAGE_SHAPE, (720, 1280)).tiles(_depth())
  assert tiles.dtype == np.uint8 and tiles.shape[0] == 2 and tiles.shape[3] == 3
  # Four blocks per depth pixel, inside a white frame two pixels wide.
  assert tiles.shape[2] == 4 * _IMAGE_SHAPE[1] + 4
  assert (tiles[:, 0] == 255).all()
  row = tiles[0, 100]
  assert row[2, 0] == 255 and row[-3, 0] == 0
  assert (tiles[1, 100, :, 0] == row[::-1, 0]).all()


def test_paste_lands_in_the_top_right_corner() -> None:
  inset = _DepthInset(_IMAGE_SHAPE, (720, 1280))
  tile = inset.tiles(_depth())[0]
  frame = np.full((720, 1280, 3), 60, dtype=np.uint8)
  inset.paste(frame, tile)
  height, width = tile.shape[:2]
  assert (frame[16 : 16 + height, 1280 - 16 - width : 1280 - 16] == tile).all()
  untouched = frame.copy()
  untouched[16 : 16 + height, 1280 - 16 - width : 1280 - 16] = 60
  assert (untouched == 60).all()


def test_paste_is_cut_to_a_small_frame() -> None:
  inset = _DepthInset(_IMAGE_SHAPE, (48, 64))
  frame = np.zeros((48, 64, 3), dtype=np.uint8)
  inset.paste(frame, inset.tiles(_depth())[0])
  assert frame.shape == (48, 64, 3) and frame.any()
