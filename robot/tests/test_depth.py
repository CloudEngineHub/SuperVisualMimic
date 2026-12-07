"""Tests for g1_deploy.depth."""

from __future__ import annotations

import numpy as np
from g1_deploy.depth import DepthProcessor, FrameBuffer
from g1_deploy.interface import DepthFrame, Intrinsics

CAMERA = {
  "height": 58,
  "width": 87,
  "focal": [47.464, 53.465],
  "center": [43.5, 28.0],
  "near": 0.3,
  "far": 3.0,
}


def _raw(width=424, height=240, hfov=89.5) -> Intrinsics:
  focal = 0.5 * width / np.tan(np.radians(0.5 * hfov))
  return Intrinsics(width, height, focal, focal, 0.5 * (width - 1), 0.5 * (height - 1))


def _frame(metres: np.ndarray) -> DepthFrame:
  return DepthFrame(0.0, np.rint(metres * 1000.0).astype(np.uint16))


def test_a_plane_facing_the_camera_keeps_its_depth():
  raw = _raw()
  image = DepthProcessor(CAMERA, raw).metres(_frame(np.full((240, 424), 1.5)))
  assert image.shape == (58 * 87,)
  assert np.allclose(image, 1.5)


def test_the_policy_image_is_the_policy_cameras_view():
  # Depth that varies with the direction of the ray alone, as a function of
  # x/z and y/z
  # in the camera's optical frame. Both cameras must agree on it at the centre
  # of each of the policy's pixels.
  raw = _raw()
  v, u = np.meshgrid(np.arange(raw.height), np.arange(raw.width), indexing="ij")
  metres = 1.6 + 0.5 * (u - raw.cx) / raw.fx + 0.8 * (v - raw.cy) / raw.fy
  image = DepthProcessor(CAMERA, raw).metres(_frame(metres)).reshape(58, 87)
  rows, columns = np.meshgrid(np.arange(58) + 0.5, np.arange(87) + 0.5, indexing="ij")
  expected = 1.6 + 0.5 * (columns - 43.5) / 47.464 + 0.8 * (rows - 28.0) / 53.465
  assert np.abs(image - expected).max() < 0.005


def test_range_and_scale():
  processor = DepthProcessor(CAMERA, _raw())
  near = processor(_frame(np.full((240, 424), 0.2)))
  far = processor(_frame(np.full((240, 424), 5.0)))
  assert np.allclose(near, -0.5) and np.allclose(far, 0.5)


def test_a_pixel_reads_as_nothing_where_most_of_it_does():
  raw = _raw()
  metres = np.full((240, 424), 1.0)
  metres[:, :212] = 0.0  # the left half has no reading
  image = DepthProcessor(CAMERA, raw).metres(_frame(metres)).reshape(58, 87)
  assert np.allclose(image[:, :42], 3.0) and np.allclose(image[:, 45:], 1.0)
  # A few missing readings inside a pixel leave its median alone.
  speckled = np.full((240, 424), 1.0)
  speckled[::3, ::3] = 0.0
  assert np.allclose(DepthProcessor(CAMERA, raw).metres(_frame(speckled)), 1.0)


def test_a_narrow_camera_leaves_the_rim_empty():
  processor = DepthProcessor(CAMERA, _raw(hfov=60.0))
  assert processor.covered < 1.0
  image = processor.metres(_frame(np.full((240, 424), 1.0))).reshape(58, 87)
  assert image[29, 43] == 1.0 and image[29, 0] == 3.0


def test_the_buffer_gives_the_frame_nearest_in_time():
  buffer = FrameBuffer(length=4)
  assert buffer.nearest(0.0) is None and buffer.newest is None
  frames = [DepthFrame(0.1 * i, np.zeros((1, 1), dtype=np.uint16)) for i in range(6)]
  buffer.extend(frames)
  assert buffer.newest is frames[-1]
  assert buffer.nearest(0.31) is frames[3]
  assert buffer.nearest(0.0) is frames[2]  # the oldest it still holds
  assert buffer.nearest(0.35) is frames[3]  # of two equally near, the older
