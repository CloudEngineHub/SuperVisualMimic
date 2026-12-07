"""A pool of box obstacles that every env arranges on its own.

All worlds share one compiled model, so per-env terrain comes from a fixed pool
of box entities: each env moves its copies (mocap pose) and resizes them
(per-world ``geom_size``). Unused boxes are parked underground.

The pool mechanism follows parkour_mjlab (github.com/yhx1203/parkour_mjlab,
Apache-2.0).
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import mujoco
import torch
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.entity import Entity, EntityCfg
from mjlab.managers.event_manager import requires_model_fields

from supervisualmimic.terrain.boxes import padding_boxes

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

BOX_POOL_SIZE = 16
"""Boxes per env. The PHP example datasets use at most 15 per clip."""

# Robot geoms keep collision bit 1 (ground and self contact) and add bit 2, the
# only bit the boxes carry: boxes touch the robot, not the ground or each other.
_BOX_CONTYPE = 2
_ROBOT_CONAFFINITY = 1 | _BOX_CONTYPE

# The half-sphere hand of the G1 the PHP motions were retargeted to: a 4 cm dome
# reaching 9.1 cm past the wrist-yaw joint, in place of the longer rubber hand.
_HAND_RADIUS = 0.04
_HAND_CENTER = (0.051, -0.003, 0.0)


def box_name(slot: int) -> str:
  return f"box_{slot:02d}"


def _box_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="box", mocap=True)
  body.add_geom(
    name="box",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(0.5, 0.5, 0.5),
    group=0,
    rgba=(0.35, 0.59, 0.78, 1.0),
    contype=_BOX_CONTYPE,
    conaffinity=0,
    # Contacts take the larger condim of the pair, so hands, knees and shins,
    # frictionless among themselves, get friction on the boxes.
    condim=3,
    friction=(0.9, 0.005, 0.0001),
  )
  return spec


def box_entity_cfgs(count: int = BOX_POOL_SIZE) -> dict[str, EntityCfg]:
  # Parked until an env places them: at the origin they would sit on the robot.
  parked = EntityCfg.InitialStateCfg(pos=tuple(padding_boxes(1)[0, :3].tolist()))
  return {
    box_name(slot): EntityCfg(spec_fn=_box_spec, init_state=parked)
    for slot in range(count)
  }


def _sphere_hand_g1_spec() -> mujoco.MjSpec:
  spec = get_g1_robot_cfg().spec_fn()
  for side in ("left", "right"):
    geom = spec.geom(f"{side}_hand_collision")
    geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
    geom.size = (_HAND_RADIUS, 0.0, 0.0)
    geom.fromto = (float("nan"),) * 6
    geom.pos = _HAND_CENTER
  return spec


def parkour_g1_robot_cfg() -> EntityCfg:
  """The G1 with half-sphere hands, colliding with the box pool."""
  cfg = get_g1_robot_cfg()
  cfg.spec_fn = _sphere_hand_g1_spec
  cfg.collisions = tuple(
    replace(collision, conaffinity=_ROBOT_CONAFFINITY) for collision in cfg.collisions
  )
  return cfg


@requires_model_fields("geom_size", "geom_rbound", "geom_aabb")
def prepare_box_fields(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
  """Startup event that only declares the per-world fields ``place_boxes``
  writes, so they are allocated before the simulation graphs are captured."""


def place_boxes(
  env: ManagerBasedRlEnv,
  entities: list[Entity],
  env_ids: torch.Tensor,
  boxes: torch.Tensor,
) -> None:
  """Give ``env_ids`` the ``boxes`` (n, pool, 10), expressed in each env's frame."""
  model = env.sim.model
  origins = env.scene.env_origins[env_ids]
  for slot, entity in enumerate(entities):
    box = boxes[:, slot]
    half = 0.5 * box[:, 7:10]
    geom_id = entity.indexing.geom_ids[0]
    model.geom_size[env_ids, geom_id] = half
    model.geom_rbound[env_ids, geom_id] = half.norm(dim=-1)
    model.geom_aabb[env_ids, geom_id, 0] = 0.0
    model.geom_aabb[env_ids, geom_id, 1] = half
    pose = box[:, 0:7].clone()
    pose[:, 0:3] += origins
    entity.write_mocap_pose_to_sim(pose, env_ids=env_ids)
