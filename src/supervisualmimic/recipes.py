"""The training runs of the paper, by name.

A recipe is a complete setting of ``svm train``: the task, the runner and its
config, the clips and the length of the run. ``svm train --recipe <name>``
starts from it, and any flag given on the command line changes it:

  ours         the method: a depth policy and a state-based tracker trained in
               one run through the world model, on half of the robots each
  no-tracker   the same with the depth encoder driving every robot
  robust       the method under pushes and randomized motor gains
  deploy       ``robust`` with a random delay between an action and the motors

and the baselines, which train the same depth policy another way:

  tracker      the state-based tracker alone (the teacher of the students)
  distill      a depth student of that tracker by DAgger in the simulator
  distill-ppo  the same with PPO mixed in on PHP's schedule
  ppo          PPO from depth in the simulator, with a privileged critic
  wm-ppo       PPO on the world model's imagined rollouts

Every recipe uses the same robot, camera, clips, reset sampling and episode
rules, so two recipes differ in how the policy is trained and in nothing else.
A run writes its recipe and config to ``run.json`` in its directory, which is
how ``svm eval`` knows what model to build for a checkpoint.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from mjlab.envs import ManagerBasedRlEnvCfg

from supervisualmimic.learners.policy_learner import PpoPolicyLearnerCfg
from supervisualmimic.paths import DEFAULT_CLIPS as DEFAULT_CLIPS
from supervisualmimic.runners.run_config import load_runner_cfg
from supervisualmimic.runners.runner import (
  RUN_FILE,
  SuperVisualMimicRunner,
  SuperVisualMimicRunnerCfg,
)
from supervisualmimic.runners.sim_baselines import (
  DistillPpoRunner,
  DistillPpoRunnerCfg,
  DistillRunner,
  DistillRunnerCfg,
  SimPpoRunner,
  SimPpoRunnerCfg,
)
from supervisualmimic.tasks import DELAY_TASK, MAIN_TASK, ROBUST_TASK
from supervisualmimic.tasks.task_spec import TasksCfg, VisionTaskCfg
from supervisualmimic.tasks.terrain_env_cfgs import HELD_OUT_VARIANTS
from supervisualmimic.terrain.depth import DepthCameraCfg
from supervisualmimic.terrain.depth_noise import DepthNoiseCfg

HELD_OUT_VARIANT = HELD_OUT_VARIANTS[0]
"""The terrain variant scores are reported on; training uses variants 0 to 7."""
ANCHOR_FAR = 1.0
"""Metres from the reference's anchor at which a training episode ends. Height
and tilt alone let a robot stand in front of an obstacle its reference vaults
and keep most of the reward; PHP's experts use 0.5."""


def _camera() -> VisionTaskCfg:
  """The depth camera as a real one: the robot's own limbs in view, sensor
  noise, and an image that is 3 to 4 control steps old."""
  camera = DepthCameraCfg(sees_robot=True, noise=DepthNoiseCfg(enabled=True))
  return VisionTaskCfg(enabled=True, camera=camera, lag=(3, 4))


def _model[CfgT: SuperVisualMimicRunnerCfg](
  cfg_cls: type[CfgT], tracker_share: float, vision: bool = True, **settings: Any
) -> CfgT:
  """A runner config with the policy of the paper: proprioception over ten
  steps, and ``tracker_share`` of the robots driven by the tracker's encoder."""
  slot_mix = {"motion": tracker_share, "velocity": 0.0, "vision": 1.0 - tracker_share}
  return cfg_cls(
    actor_obs="proprio",
    history_length=10,
    actor_goal_pos=True,
    tasks=TasksCfg(vision=_camera() if vision else VisionTaskCfg()),
    slot_mix=slot_mix if vision else {"motion": 1.0, "velocity": 0.0, "vision": 0.0},
    **settings,
  )


def _ours() -> SuperVisualMimicRunnerCfg:
  return _model(
    SuperVisualMimicRunnerCfg, 0.5, max_iterations=100_001, snapshot_interval=5000
  )


def _no_tracker() -> SuperVisualMimicRunnerCfg:
  return _model(
    SuperVisualMimicRunnerCfg, 0.0, max_iterations=100_001, snapshot_interval=5000
  )


def _tracker() -> SuperVisualMimicRunnerCfg:
  return _model(
    SuperVisualMimicRunnerCfg,
    1.0,
    vision=False,
    max_iterations=100_001,
    snapshot_interval=2500,
  )


def _distill() -> DistillRunnerCfg:
  return _model(DistillRunnerCfg, 0.0, max_iterations=14_001, snapshot_interval=500)


def _distill_ppo() -> DistillPpoRunnerCfg:
  return _model(DistillPpoRunnerCfg, 0.0, max_iterations=14_001, snapshot_interval=500)


def _ppo() -> SimPpoRunnerCfg:
  cfg = _model(SimPpoRunnerCfg, 0.0, max_iterations=28_001, snapshot_interval=1000)
  # With the usual exploration noise (1.0, or 0.5 with an entropy bonus) PPO
  # from depth learns to end its episodes within a few hundred iterations.
  cfg.ppo = replace(cfg.ppo, init_noise_std=0.5, entropy_coef=0.0)
  return cfg


def _wm_ppo() -> SuperVisualMimicRunnerCfg:
  return _model(
    SuperVisualMimicRunnerCfg,
    0.0,
    max_iterations=38_001,
    snapshot_interval=2000,
    policy=PpoPolicyLearnerCfg(),
  )


@dataclass(frozen=True)
class Recipe:
  name: str
  summary: str
  make_runner_cfg: Callable[[], SuperVisualMimicRunnerCfg]
  runner_cls: type[SuperVisualMimicRunner] = SuperVisualMimicRunner
  task: str = MAIN_TASK
  baseline: bool = False
  needs_teacher: bool = False
  """Whether the run imitates a trained state-based tracker."""
  hours: float = 0.0
  """Training time of the paper's run: one RTX PRO 6000 Blackwell (96 GB),
  4,096 robots, the sixteen-kind clip set."""

  def prepare_env(self, env_cfg: ManagerBasedRlEnvCfg) -> None:
    """The episode rule every run of the paper trains with."""
    env_cfg.terminations["anchor_far"].params["threshold"] = ANCHOR_FAR


RECIPES: dict[str, Recipe] = {
  recipe.name: recipe
  for recipe in (
    Recipe(
      "ours",
      "the method: depth policy and state-based tracker trained in one run",
      _ours,
      hours=7.6,
    ),
    Recipe(
      "no-tracker",
      "the method with the depth encoder driving every robot",
      _no_tracker,
      hours=10.4,
    ),
    Recipe(
      "robust",
      "the method under pushes and randomized motor gains",
      _ours,
      task=ROBUST_TASK,
      hours=7.5,
    ),
    Recipe(
      "deploy",
      "robust, with a random delay between an action and the motors",
      _ours,
      task=DELAY_TASK,
      hours=7.6,
    ),
    Recipe(
      "tracker",
      "state-based tracker alone: reads the reference, the students' teacher",
      _tracker,
      baseline=True,
      hours=4.1,
    ),
    Recipe(
      "distill",
      "depth student of a trained tracker, by DAgger in the simulator",
      _distill,
      runner_cls=DistillRunner,
      baseline=True,
      needs_teacher=True,
      hours=6.3,
    ),
    Recipe(
      "distill-ppo",
      "depth student trained as PHP's: imitation with PPO's share growing",
      _distill_ppo,
      runner_cls=DistillPpoRunner,
      baseline=True,
      needs_teacher=True,
      hours=8.2,
    ),
    Recipe(
      "ppo",
      "PPO from depth in the simulator, with a privileged critic",
      _ppo,
      runner_cls=SimPpoRunner,
      baseline=True,
      hours=21.0,
    ),
    Recipe(
      "wm-ppo",
      "PPO on the world model's imagined rollouts",
      _wm_ppo,
      baseline=True,
      hours=11.2,
    ),
  )
}
DEFAULT_RECIPE = "ours"


def get(name: str) -> Recipe:
  if name not in RECIPES:
    raise SystemExit(
      f"[ERROR] Unknown recipe {name!r}; choose from {', '.join(RECIPES)}"
    )
  return RECIPES[name]


def describe() -> str:
  """One line per recipe, for ``--help`` and ``svm recipes``."""
  width = max(map(len, RECIPES))
  lines = []
  for recipe in RECIPES.values():
    kind = "baseline" if recipe.baseline else "method  "
    lines.append(
      f"  {recipe.name:<{width}}  {kind}  {recipe.hours:>4.1f} h  {recipe.summary}"
    )
  return "\n".join(lines)


@dataclass(frozen=True)
class RunRecord:
  """What ``run.json`` says of a checkpoint, or what stands in for it."""

  recipe: str
  task: str
  runner_cfg: SuperVisualMimicRunnerCfg
  source: Path | None
  """The file it was read from; None when a recipe's settings stand in."""


def find_run_file(checkpoint_dir: Path) -> Path | None:
  """``run.json`` of the run that ``checkpoint_dir`` belongs to: in it, or in the
  run directory two levels above a snapshot (``<run>/snapshots/<iteration>``)."""
  for directory in (checkpoint_dir, *checkpoint_dir.parents[:2]):
    if (directory / RUN_FILE).is_file():
      return directory / RUN_FILE
  return None


def read_run(checkpoint_dir: Path | None, recipe: str | None = None) -> RunRecord:
  """How the checkpoint in ``checkpoint_dir`` was trained: from its ``run.json``,
  or, for a checkpoint without one, the settings of ``recipe``."""
  path = find_run_file(checkpoint_dir) if checkpoint_dir is not None else None
  if path is not None and recipe is None:
    record = json.loads(path.read_text())
    return RunRecord(
      recipe=record["recipe"],
      task=record["task"],
      runner_cfg=load_runner_cfg(record),
      source=path,
    )
  chosen = get(recipe or DEFAULT_RECIPE)
  return RunRecord(chosen.name, chosen.task, chosen.make_runner_cfg(), None)
