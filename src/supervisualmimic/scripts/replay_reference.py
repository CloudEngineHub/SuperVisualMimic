"""Render a converted reference clip kinematically over its box terrain.

No physics: each frame sets the robot to the reference pose. Use it to check
that a clip and its ``terrain_boxes`` line up before training on them.

  svm replay --motion-file data/php5/test/<clip>.npz --output-file replay.mp4
"""

from __future__ import annotations

import os
from pathlib import Path

import mediapy as media
import mjlab  # noqa: F401  (selects the offscreen GL backend before mujoco loads)
import mujoco
import numpy as np
import tyro
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec


def _build_model(boxes: np.ndarray) -> mujoco.MjModel:
  spec = get_spec()
  spec.add_texture(
    name="grid",
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
    width=300,
    height=300,
    rgb1=(0.2, 0.3, 0.4),
    rgb2=(0.1, 0.2, 0.3),
  )
  material = spec.add_material(name="grid", texrepeat=(5, 5), reflectance=0.1)
  material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
  world = spec.worldbody
  world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.05), material="grid")
  world.add_light(
    pos=(0, 0, 4), dir=(0, 0, -1), type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
  )
  for box in boxes:
    world.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=box[0:3],
      quat=box[3:7],
      size=0.5 * box[7:10],
      rgba=(0.35, 0.59, 0.78, 1.0),
    )
  return spec.compile()


def replay(
  motion_file: str,
  output_file: str,
  variant: int = 0,
  stride: int = 2,
  width: int = 1280,
  height: int = 720,
  distance: float = 3.5,
  azimuth: float = 120.0,
  elevation: float = -15.0,
) -> None:
  """Write an MP4 of the clip on terrain ``variant``, one frame per ``stride``
  reference frames."""
  clip = np.load(os.path.expanduser(motion_file), allow_pickle=False)
  boxes = clip["terrain_boxes"][:, variant] if "terrain_boxes" in clip.files else []
  model = _build_model(np.asarray(boxes, dtype=np.float64).reshape(-1, 10))
  model.vis.global_.offwidth, model.vis.global_.offheight = width, height
  data = mujoco.MjData(model)

  camera = mujoco.MjvCamera()
  camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
  camera.trackbodyid = model.body("torso_link").id
  camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation

  fps = float(clip["fps"][0]) / stride
  output = Path(os.path.expanduser(output_file))
  output.parent.mkdir(parents=True, exist_ok=True)
  frames = range(0, clip["joint_pos"].shape[0], stride)
  with (
    mujoco.Renderer(model, height=height, width=width) as renderer,
    media.VideoWriter(output, shape=(height, width), fps=fps) as writer,
  ):
    for frame in frames:
      data.qpos[0:3] = clip["root_pos_w"][frame]
      data.qpos[3:7] = clip["root_quat_w"][frame]
      data.qpos[7:] = clip["joint_pos"][frame]
      mujoco.mj_forward(model, data)
      renderer.update_scene(data, camera=camera)
      writer.add_image(renderer.render())
  print(f"[INFO] {len(frames)} frames at {fps:g} fps -> {output}")


def main(argv: list[str] | None = None) -> None:
  tyro.cli(replay, args=argv)


if __name__ == "__main__":
  main()
