"""Capsules that stand in for the robot's bodies in its own depth image.

A camera on the robot sees its arms and legs pass through the view. Casting rays
at meshes for every imagined state is too slow, so each body is one capsule
fitted to the vertices of its visual meshes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import mujoco
import numpy as np


class BodyCapsules(NamedTuple):
  """One capsule per body, in that body's frame."""

  bodies: list[int]
  """Model ids of the bodies."""
  start: np.ndarray
  """Centre (C, 3) of one end."""
  end: np.ndarray
  """Centre (C, 3) of the other end."""
  radius: np.ndarray
  """Radius (C,)."""


def fit_capsule(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
  """The capsule along the principal axis of ``vertices`` (N, 3). Its radius is
  their median distance from that axis and its rounded ends reach as far along
  the axis as they do; a shape that does not reach a radius either way becomes a
  sphere. Returns the two end centres and the radius."""
  centre = vertices.mean(axis=0)
  offsets = vertices - centre
  axis = np.linalg.svd(offsets, full_matrices=False)[2][0]
  along = offsets @ axis
  radius = float(np.median(np.linalg.norm(offsets - np.outer(along, axis), axis=1)))
  low, high = along.min() + radius, along.max() - radius
  if high < low:
    low = high = 0.5 * (along.min() + along.max())
  return centre + low * axis, centre + high * axis, radius


def _mesh_vertices(model: mujoco.MjModel, body: int) -> np.ndarray | None:
  """The vertices of the body's mesh geoms in the body frame, None without one."""
  vertices = []
  for geom in range(model.ngeom):
    is_mesh = int(model.geom_type[geom]) == int(mujoco.mjtGeom.mjGEOM_MESH)
    if model.geom_bodyid[geom] != body or not is_mesh:
      continue
    mesh = model.geom_dataid[geom]
    first = model.mesh_vertadr[mesh]
    local = model.mesh_vert[first : first + model.mesh_vertnum[mesh]]
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
    vertices.append(local @ rotation.reshape(3, 3).T + model.geom_pos[geom])
  return np.concatenate(vertices) if vertices else None


def fit_body_capsules(model: mujoco.MjModel, bodies: Sequence[int]) -> BodyCapsules:
  """A capsule for each of ``bodies`` that has mesh geoms; the others have no
  shape to fit and are left out."""
  fitted: list[tuple[int, np.ndarray, np.ndarray, float]] = []
  for body in bodies:
    vertices = _mesh_vertices(model, body)
    if vertices is not None:
      fitted.append((body, *fit_capsule(vertices)))
  if not fitted:
    raise ValueError("none of the bodies has a mesh to fit a capsule to")
  return BodyCapsules(
    bodies=[body for body, _, _, _ in fitted],
    start=np.stack([start for _, start, _, _ in fitted]),
    end=np.stack([end for _, _, end, _ in fitted]),
    radius=np.array([radius for _, _, _, radius in fitted]),
  )
