"""From a depth camera's frame to the image the policy was trained on.

The policy saw a pinhole camera of 58 by 87 pixels whose depths, along the
optical axis, were clipped to the camera's range and scaled to (-0.5, 0.5); a
pixel without a reading reported the far end of the range. A real camera has
more pixels and another field of view, so every pixel of the policy's image
takes the median of the real pixels that fall inside it. Both cameras look
from the same point along the same axis: the real one has to be mounted where
the policy's was (``meta["camera"]``).
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from g1_deploy.interface import DepthFrame, Intrinsics


class DepthProcessor:
  def __init__(self, camera: dict, raw: Intrinsics, samples: int = 5) -> None:
    """``camera`` is ``meta["camera"]``; ``samples`` squared real pixels at most
    are read for each of the policy's pixels."""
    self._near, self._far = float(camera["near"]), float(camera["far"])
    height, width = int(camera["height"]), int(camera["width"])
    (fx, fy), (cx, cy) = camera["focal"], camera["center"]
    # Real pixels across one of the policy's, and the points read inside it.
    across = max(raw.fx / fx, raw.fy / fy)
    count = int(min(samples, max(1, round(across))))
    inside = (np.arange(count) + 0.5) / count
    v, u, dv, du = np.meshgrid(
      np.arange(height), np.arange(width), inside, inside, indexing="ij"
    )
    # The policy's pixel j spans (j, j + 1) with its centre line at ``cx``; the
    # real camera's pixel i has its centre at i.
    columns = np.rint((u + du - cx) / fx * raw.fx + raw.cx).astype(np.int64)
    rows = np.rint((v + dv - cy) / fy * raw.fy + raw.cy).astype(np.int64)
    self._inside = (
      (columns >= 0) & (columns < raw.width) & (rows >= 0) & (rows < raw.height)
    ).reshape(height * width, -1)
    self._index = (
      rows.clip(0, raw.height - 1) * raw.width + columns.clip(0, raw.width - 1)
    ).reshape(height * width, -1)
    self._shape = (raw.height, raw.width)
    self.covered = float(self._inside.any(axis=1).mean())
    """Share of the policy's pixels that the real camera sees at all."""

  def metres(self, frame: DepthFrame) -> np.ndarray:
    """The policy's image (pixels,) in metres, clipped to its range."""
    if frame.depth.shape != self._shape:
      raise ValueError(f"expected a frame of {self._shape}, got {frame.depth.shape}")
    depth = frame.depth.reshape(-1)[self._index] * frame.scale
    known = self._inside & (depth > 0.0)
    count = known.sum(axis=1)
    # The median of the readings: sorted, the missing ones come last.
    ordered = np.sort(np.where(known, depth, np.inf), axis=1)
    rows = np.arange(len(ordered))
    low = ordered[rows, np.maximum(count - 1, 0) // 2]
    high = ordered[rows, count // 2 - (count == depth.shape[1])]
    median = 0.5 * (low + np.where(count % 2 == 1, low, high))
    # A pixel reads as nothing where most of it does.
    reads = 2 * count > depth.shape[1]
    return np.where(reads, median, self._far).clip(self._near, self._far)

  def __call__(self, frame: DepthFrame) -> np.ndarray:
    """The policy's image (pixels,) in the policy's scale."""
    return (self.metres(frame) - self._near) / (self._far - self._near) - 0.5


class FrameBuffer:
  """The camera's recent frames. The policy was trained on an image that is a
  few control steps old, so the controller asks for the frame taken nearest to
  a time in the past, not for the newest."""

  def __init__(self, length: int = 16) -> None:
    self._frames: List[DepthFrame] = []
    self._length = length

  def extend(self, frames: List[DepthFrame]) -> None:
    self._frames = (self._frames + list(frames))[-self._length :]

  def clear(self) -> None:
    self._frames = []

  @property
  def newest(self) -> Optional[DepthFrame]:
    return self._frames[-1] if self._frames else None

  def nearest(self, stamp: float) -> Optional[DepthFrame]:
    """The frame taken nearest to ``stamp``; of two equally near, to a tenth
    of a millisecond, the older."""
    if not self._frames:
      return None
    return min(
      self._frames, key=lambda frame: (round(abs(frame.stamp - stamp), 4), frame.stamp)
    )
