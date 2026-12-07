"""An Intel RealSense depth camera behind ``Camera`` (``pyrealsense2``).

NOT RUN YET: written against the library's documented interface, without a
camera at hand.

Frames are stamped with the time they were taken, on the computer's clock: the
library's global time, which it keeps in step with the system clock. The
controller picks frames by that time, so the controller's clock has to be
``time.time()`` as well.
"""

from __future__ import annotations

import threading
from typing import List

import numpy as np

from g1_deploy.interface import Camera, DepthFrame, Intrinsics


class RealSense(Camera):
  def __init__(self, width: int = 424, height: int = 240, fps: int = 30) -> None:
    import pyrealsense2 as rs

    self._rs = rs
    self._pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    profile = self._pipeline.start(config)
    sensor = profile.get_device().first_depth_sensor()
    if sensor.supports(rs.option.global_time_enabled):
      sensor.set_option(rs.option.global_time_enabled, 1.0)
    self._scale = float(sensor.get_depth_scale())
    k = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
    if any(abs(c) > 1e-6 for c in k.coeffs):
      raise RuntimeError(
        "the depth stream is not rectified: its distortion is not zero"
      )
    self.intrinsics = Intrinsics(k.width, k.height, k.fx, k.fy, k.ppx, k.ppy)
    self._lock = threading.Lock()
    self._frames: List[DepthFrame] = []
    self._running = True
    self._thread = threading.Thread(target=self._grab, daemon=True)
    self._thread.start()

  def _grab(self) -> None:
    while self._running:
      frames = self._pipeline.wait_for_frames()
      depth = frames.get_depth_frame()
      if not depth:
        continue
      frame = DepthFrame(
        stamp=depth.get_timestamp() / 1000.0,
        depth=np.asanyarray(depth.get_data()).copy(),
        scale=self._scale,
      )
      with self._lock:
        self._frames.append(frame)

  def poll(self) -> List[DepthFrame]:
    with self._lock:
      frames, self._frames = self._frames, []
    return frames

  def close(self) -> None:
    self._running = False
    self._thread.join(timeout=1.0)
    self._pipeline.stop()
