"""A depth camera that sees the robot's bodies as their meshes.

``DepthCamera`` stands a capsule in for each body, which is what training can
afford. This camera casts its rays at the visual meshes instead, with MuJoCo on
the CPU and one robot at a time: far too slow to train with, and the reference
for what the capsules cost a policy at evaluation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

from supervisualmimic.terrain.depth import _NO_HIT, DepthCamera, DepthCameraCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class MeshRobotCamera(DepthCamera):
  """``DepthCamera`` with the robot's own bodies ray-cast as meshes. Like the
  capsules, the meshes of the body the camera rides on are left out."""

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    terrain_table: torch.Tensor,
    cfg: DepthCameraCfg,
  ) -> None:
    if not cfg.sees_robot:
      raise ValueError("this camera is for a robot that is in its own image")
    super().__init__(env, terrain_table, cfg)
    # The robot alone, so that nothing else can be in a ray's way.
    robot = env.scene["robot"]
    self._model = model = env.cfg.scene.entities["robot"].spec_fn().compile()
    self._data = mujoco.MjData(model)
    hinges = [
      model.joint(j).name
      for j in range(model.njnt)
      if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    if hinges != list(robot.joint_names) or model.nq != 7 + len(hinges):
      raise ValueError("the robot's joints are not a free root and its hinges")
    is_mesh = model.geom_type == int(mujoco.mjtGeom.mjGEOM_MESH)
    groups = set(model.geom_group[is_mesh].tolist())
    if groups & set(model.geom_group[~is_mesh].tolist()):
      raise ValueError("the robot's meshes share a geom group with other geoms")
    self._groups = np.zeros(mujoco.mjNGROUP, dtype=np.uint8)
    self._groups[list(groups)] = 1
    self._camera_body = model.body(cfg.body).id

  def _cast_at_robot(
    self,
    origin: torch.Tensor,
    directions: torch.Tensor,
    body_pos: torch.Tensor,
    body_quat: torch.Tensor,
    aux_state: torch.Tensor,
    joint_pos: torch.Tensor,
  ) -> torch.Tensor:
    model, data = self._model, self._data
    qpos = torch.cat([aux_state, joint_pos], dim=-1).double().cpu().numpy()
    origins = origin.double().cpu().numpy()
    rays = directions.double().cpu().numpy()
    num_rays = rays.shape[1]
    hit_geom = np.zeros(num_rays, dtype=np.int32)
    distance = np.zeros((rays.shape[0], num_rays))
    for row in range(rays.shape[0]):
      data.qpos[:] = qpos[row]
      mujoco.mj_kinematics(model, data)
      mujoco.mj_multiRay(
        model,
        data,
        origins[row],
        rays[row].reshape(-1),
        self._groups,
        1,
        self._camera_body,
        hit_geom,
        distance[row],
        None,
        num_rays,
        _NO_HIT,
      )
      distance[row, hit_geom < 0] = _NO_HIT
    return torch.as_tensor(distance, dtype=origin.dtype, device=origin.device)
