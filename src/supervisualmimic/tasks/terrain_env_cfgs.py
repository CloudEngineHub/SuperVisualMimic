"""Environment configuration for tracking motions over box terrain."""

from __future__ import annotations

import math
from dataclasses import fields

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.tracking import mdp as tracking_mdp

from supervisualmimic.tasks.action_delay import delay_actions
from supervisualmimic.tasks.env_cfgs import gencoord_env_cfg
from supervisualmimic.terrain.command import TerrainMotionCommandCfg
from supervisualmimic.terrain.obstacles import (
  box_entity_cfgs,
  parkour_g1_robot_cfg,
  prepare_box_fields,
)

TRAIN_VARIANTS = tuple(range(8))
"""Terrain variants seen in training, of the ten each PHP clip comes with."""
HELD_OUT_VARIANTS = (8, 9)

PUSH_INTERVAL_S = (0.5, 1.0)
PUSH_VELOCITY = {
  "x": (-0.1, 0.1),
  "y": (-0.1, 0.1),
  "z": (-0.05, 0.05),
  "roll": (-0.1, 0.1),
  "pitch": (-0.1, 0.1),
  "yaw": (-0.1, 0.1),
}
"""PHP's pushes: this often, the root velocity jumps by up to this much (m/s and
rad/s)."""
GAIN_RANGE = (0.8, 1.2)
"""Scale of every joint's stiffness and of its damping, drawn per robot."""
ACTION_LAG = (0, 4)
"""Physics steps (5 ms each) by which a joint target reaches the motors late,
drawn per episode: from none to a whole control step."""


def terrain_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The generalized-coordinate tracking task with each clip's box terrain.

  Clips are ``.npz`` files carrying ``terrain_boxes`` (see
  ``scripts/php_to_npz.py``). Training draws from ``TRAIN_VARIANTS`` and leaves
  the other terrain variants unseen; play mode uses the first variant.
  """
  cfg = gencoord_env_cfg(play=play)

  cfg.scene.entities = {"robot": parkour_g1_robot_cfg(), **box_entity_cfgs()}
  flat = cfg.commands["motion"]
  cfg.commands["motion"] = TerrainMotionCommandCfg(
    **{f.name: getattr(flat, f.name) for f in fields(flat)},
    variants=(0,) if play else TRAIN_VARIANTS,
  )
  cfg.events["box_fields"] = EventTermCfg(func=prepare_box_fields, mode="startup")

  # Height and tilt alone do not end the episode of a robot that stops in front
  # of an obstacle its reference vaults: standing there upright keeps most of
  # the reward, and a vault that goes wrong ends it. So does a distance from
  # the reference's anchor, once it is given a threshold in metres
  # (``--env.terminations.anchor-far.params.threshold``); PHP's experts have 0.5.
  cfg.terminations["anchor_far"] = TerminationTermCfg(
    func=tracking_mdp.bad_anchor_pos,
    params={"command_name": "motion", "threshold": math.inf},
  )

  # Climbing puts hands, knees and shins on the boxes at once: more contacts per
  # world and a stiffer constraint problem than walking on a plane.
  cfg.sim.nconmax, cfg.sim.njmax = 320, 600
  cfg.sim.mujoco.iterations, cfg.sim.mujoco.ls_iterations = 100, 50
  return cfg


def terrain_robust_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The terrain task with the disturbances a policy for the real robot trains
  under: PHP's pushes and motor gains that differ from robot to robot. The world
  model reads the gains with the rest of the sim context; a push it cannot
  foresee. Play mode has nominal gains and no pushes."""
  cfg = terrain_gencoord_env_cfg(play=play)
  gains = (1.0, 1.0) if play else GAIN_RANGE
  cfg.events["pd_gains"] = EventTermCfg(
    mode="startup",
    func=dr.pd_gains,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "kp_range": gains,
      "kd_range": gains,
      "operation": "scale",
    },
  )
  if not play:
    cfg.events["push_robot"] = EventTermCfg(
      func=envs_mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=PUSH_INTERVAL_S,
      params={"velocity_range": dict(PUSH_VELOCITY)},
    )
  return cfg


def terrain_delay_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The robust task with joint targets that reach the motors late, by a lag
  that differs from episode to episode (see ``tasks/action_delay.py``). The
  world model reads the lag with the rest of the sim context, and the target
  the motors still follow. Play mode has no lag."""
  cfg = terrain_robust_env_cfg(play=play)
  delay_actions(cfg, (0, 0) if play else ACTION_LAG)
  return cfg
