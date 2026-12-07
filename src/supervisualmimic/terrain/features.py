"""What the world model and the critic read of the terrain around the robot:
the clearance of the robot's collision geometry (``TerrainProbe``, the method's
input) or the terrain's height on a grid around it (``HeightMap``, the usual
input of privileged parkour policies, for comparison)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
import torch.nn as nn
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from supervisualmimic.terrain.boxes import (
  box_clearance,
  height,
  nearest_box,
  signed_distance,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_MERGE_DISTANCE = 0.03
"""Probe points on one body closer than this collapse into one."""


def _probe_points(
  model: mujoco.MjModel, body_ids: list[int]
) -> tuple[list[int], np.ndarray, np.ndarray]:
  """Sphere centers of the robot's collision geoms: a sphere's center and a
  capsule's two end centers. Returns each point's row in ``body_ids``, its
  position in that body's frame and its radius."""
  rows: list[int] = []
  local: list[np.ndarray] = []
  radius: list[float] = []
  for geom in range(model.ngeom):
    body = int(model.geom_bodyid[geom])
    if body not in body_ids or model.geom_contype[geom] == 0:
      continue
    kind = model.geom_type[geom]
    center, size = model.geom_pos[geom], model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
      centers = [center]
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
      rot = np.zeros(9)
      mujoco.mju_quat2Mat(rot, model.geom_quat[geom])
      axis = rot.reshape(3, 3)[:, 2] * size[1]
      centers = [center + axis, center - axis]
    else:
      raise ValueError(f"unsupported collision geom type on {model.geom(geom).name}")
    row = body_ids.index(body)
    for point in centers:
      near = [
        i
        for i, r in enumerate(rows)
        if r == row and np.linalg.norm(local[i] - point) < _MERGE_DISTANCE
      ]
      if near:
        radius[near[0]] = max(radius[near[0]], float(size[0]))
      else:
        rows.append(row)
        local.append(point.copy())
        radius.append(float(size[0]))
  return rows, np.stack(local), np.asarray(radius)


class TerrainProbe(nn.Module):
  """Per probe point on the robot, how far its surface is from the terrain and
  which way the terrain faces.

  Each point contributes ``[clearance, normal(3)]``. The clearance is clipped to
  ``[-reach, reach]`` and scaled to ``[-1, 1]``. The terrain normal is expressed
  in the root frame and fades to zero as the clearance approaches ``reach``, so
  geometry out of reach does not move the features.
  """

  table: torch.Tensor
  _point_row: torch.Tensor
  _point_local: torch.Tensor
  _point_radius: torch.Tensor

  def __init__(
    self, env: ManagerBasedRlEnv, terrain_table: torch.Tensor, reach: float = 0.25
  ) -> None:
    super().__init__()
    robot = env.scene["robot"]
    body_ids = [int(b) for b in robot.indexing.body_ids]
    rows, local, radius = _probe_points(env.sim.mj_model, body_ids)
    used = sorted(set(rows))
    device = terrain_table.device
    self._fk = ForwardKinematics(
      env.sim.mj_model,
      robot.indexing.body_ids,
      robot.indexing.joint_q_adr,
      torch.tensor(used, dtype=torch.long, device=device),
      device=str(device),
    )
    self.reach = reach
    self.num_points = len(rows)
    self.dim = 4 * self.num_points
    self.point_bodies = [env.sim.mj_model.body(body_ids[r]).name for r in rows]
    """Name of the body each probe point rides on."""

    def buffer(name: str, value: torch.Tensor) -> None:
      self.register_buffer(name, value.to(device), persistent=False)

    buffer("_point_row", torch.tensor([used.index(r) for r in rows]))
    buffer("_point_local", torch.from_numpy(local).to(torch.float32))
    buffer("_point_radius", torch.from_numpy(radius).to(torch.float32))
    # The terrain of every clip and variant; it belongs to the dataset, not to
    # the model, so checkpoints do not carry it.
    buffer("table", terrain_table)

  def points(self, aux_state: torch.Tensor, joint_pos: torch.Tensor) -> torch.Tensor:
    """World positions (B, P, 3) of the probe points for root pose ``aux_state``
    (B, 7) and ``joint_pos`` (B, J)."""
    zeros3 = torch.zeros_like(aux_state[..., :3])
    body_pos, body_quat, _, _ = self._fk(
      aux_state[..., :3],
      aux_state[..., 3:7],
      joint_pos,
      zeros3,
      zeros3,
      torch.zeros_like(joint_pos),
    )
    pos = body_pos[:, self._point_row]
    quat = body_quat[:, self._point_row]
    return pos + quat_apply(quat, self._point_local.expand_as(pos))

  @torch.no_grad()
  def touching(
    self,
    aux_state: torch.Tensor,
    joint_pos: torch.Tensor,
    terrain_ids: torch.Tensor,
    margin: float = 0.01,
  ) -> torch.Tensor:
    """Which probe points (B, P) have their surface within ``margin`` of a box."""
    points = self.points(aux_state, joint_pos)
    clearance = box_clearance(points, self.table[terrain_ids])
    return clearance - self._point_radius < margin

  def forward(
    self, aux_state: torch.Tensor, joint_pos: torch.Tensor, terrain_ids: torch.Tensor
  ) -> torch.Tensor:
    """Features (B, dim) of the robot at ``aux_state``/``joint_pos`` on the
    terrains ``terrain_ids`` (B,)."""
    points = self.points(aux_state, joint_pos)
    boxes = nearest_box(points, self.table[terrain_ids])
    dist, normal = signed_distance(points, boxes)
    clearance = ((dist - self._point_radius) / self.reach).clamp(-1.0, 1.0)
    root_quat = aux_state[:, None, 3:7].expand(-1, self.num_points, -1)
    fade = (1.0 - clearance).clamp(0.0, 1.0).unsqueeze(-1)
    normal_b = quat_apply_inverse(root_quat, normal) * fade
    return torch.cat([clearance, normal_b.flatten(1)], dim=-1)


class HeightMap(nn.Module):
  """The terrain's height on a grid around the robot, as PHP's privileged
  policies read it (its ``height_scan``).

  The grid has ``points`` by ``points`` positions ``spacing`` metres apart,
  centred under the torso and turned with its heading. Each gives how far the
  torso is above the terrain at that position, less ``offset``. The defaults are
  PHP's: 17 by 17 positions over 1.6 m by 1.6 m and an offset of 0.5 m.

  A height does not change while a grid position stays over the same surface,
  so of the robot's pose only the torso's height reaches the features'
  gradient; a probe's clearance changes with every part of the pose.
  """

  table: torch.Tensor
  _grid: torch.Tensor

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    terrain_table: torch.Tensor,
    points: int = 17,
    spacing: float = 0.1,
    offset: float = 0.5,
  ) -> None:
    super().__init__()
    robot = env.scene["robot"]
    model = env.sim.mj_model
    names = [model.body(int(b)).name for b in robot.indexing.body_ids]
    torso = [i for i, name in enumerate(names) if name.endswith("torso_link")]
    if len(torso) != 1:
      raise ValueError(f"expected one torso_link among the robot's bodies: {names}")
    device = terrain_table.device
    self._fk = ForwardKinematics(
      model,
      robot.indexing.body_ids,
      robot.indexing.joint_q_adr,
      # The root rides along: with the torso alone, the compiled backward pass
      # of the world-model update aborts in Triton's code generation.
      torch.tensor([torso[0], 0], dtype=torch.long, device=device),
      device=str(device),
    )
    self.offset = offset
    self.num_points = points * points
    self.dim = self.num_points
    half = 0.5 * spacing * (points - 1)
    axis = torch.linspace(-half, half, points)
    grid = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1)
    self.register_buffer("_grid", grid.reshape(-1, 2).to(device), persistent=False)
    # The dataset's terrain, as in ``TerrainProbe``: not part of a checkpoint.
    self.register_buffer("table", terrain_table.to(device), persistent=False)

  def torso(
    self, aux_state: torch.Tensor, joint_pos: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Position (B, 3) and orientation (B, 4) of the torso for root pose
    ``aux_state`` (B, 7) and ``joint_pos`` (B, J)."""
    zeros3 = torch.zeros_like(aux_state[..., :3])
    body_pos, body_quat, _, _ = self._fk(
      aux_state[..., :3],
      aux_state[..., 3:7],
      joint_pos,
      zeros3,
      zeros3,
      torch.zeros_like(joint_pos),
    )
    return body_pos[:, 0], body_quat[:, 0]

  def forward(
    self, aux_state: torch.Tensor, joint_pos: torch.Tensor, terrain_ids: torch.Tensor
  ) -> torch.Tensor:
    """Features (B, dim) of the robot at ``aux_state``/``joint_pos`` on the
    terrains ``terrain_ids`` (B,)."""
    pos, quat = self.torso(aux_state, joint_pos)
    return grid_heights(pos, quat, self._grid, self.table[terrain_ids], self.offset)


def grid_heights(
  pos: torch.Tensor,
  quat: torch.Tensor,
  grid: torch.Tensor,
  boxes: torch.Tensor,
  offset: float,
) -> torch.Tensor:
  """How far a body at ``pos`` (B, 3) is above the terrain of ``boxes``
  (B, K, 10) at each position of ``grid`` (G, 2), less ``offset``: (B, G). The
  grid holds metres ahead and to the left of the body and turns with the heading
  of ``quat`` (B, 4), not with its tilt."""
  # Where the grid lies has no gradient to give: the terrain's height under a
  # position is a step function of it. Leaving it out of the graph also keeps
  # the compiled backward pass small.
  with torch.no_grad():
    w, x, y, z = quat.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cos, sin = yaw.cos()[:, None], yaw.sin()[:, None]
    ahead, left = grid[:, 0], grid[:, 1]
    along = torch.stack(
      [pos[:, 0:1] + cos * ahead - sin * left, pos[:, 1:2] + sin * ahead + cos * left],
      dim=-1,
    )
    ground = height(along, boxes)
  return pos[:, 2:3] - ground - offset


TerrainFeatures = TerrainProbe | HeightMap
"""What reads the terrain for a world model or a critic: both map a robot's pose
and its terrain to a feature vector of ``dim`` values."""
