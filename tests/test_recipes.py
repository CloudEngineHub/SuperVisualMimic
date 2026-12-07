"""The named training runs, and how a checkpoint says which one it was."""

from __future__ import annotations

from dataclasses import asdict, fields

import pytest

from supervisualmimic import recipes
from supervisualmimic.runners.runner import (
  RUN_FILE,
  SuperVisualMimicRunnerCfg,
  write_run_file,
)
from supervisualmimic.runners.sim_baselines import SimRolloutRunner
from supervisualmimic.tasks import MAIN_TASK, task_ids


@pytest.mark.parametrize("name", list(recipes.RECIPES))
def test_every_recipe_builds_a_config_for_a_registered_task(name):
  recipe = recipes.get(name)
  cfg = recipe.make_runner_cfg()
  assert recipe.task in task_ids()
  assert sum(cfg.slot_mix.values()) == pytest.approx(1.0)
  # The policy of the paper: proprioception over ten steps.
  assert (cfg.actor_obs, cfg.history_length, cfg.actor_goal_pos) == (
    "proprio",
    10,
    True,
  )
  # A config is built afresh each time: a run may change its own.
  assert recipe.make_runner_cfg() is not cfg


def test_the_method_trains_a_tracker_and_a_depth_policy_on_half_the_robots_each():
  cfg = recipes.get("ours").make_runner_cfg()
  vision = cfg.tasks.vision
  assert cfg.slot_mix == {"motion": 0.5, "velocity": 0.0, "vision": 0.5}
  assert vision.enabled and vision.lag == (3, 4)
  assert vision.camera.sees_robot and vision.camera.noise.enabled
  assert cfg.max_iterations == 100_001 and cfg.snapshot_interval == 5000


def test_the_tracker_has_no_camera_and_the_simulator_baselines_no_tracker():
  tracker = recipes.get("tracker").make_runner_cfg()
  assert not tracker.tasks.vision.enabled and tracker.slot_mix["motion"] == 1.0
  for recipe in recipes.RECIPES.values():
    if issubclass(recipe.runner_cls, SimRolloutRunner):
      # They refuse any other mix.
      assert recipe.make_runner_cfg().slot_mix["vision"] == 1.0


def test_only_the_students_need_a_teacher():
  needing = {r.name for r in recipes.RECIPES.values() if r.needs_teacher}
  assert needing == {"distill", "distill-ppo"}
  for name in needing:
    assert recipes.get(name).make_runner_cfg().distill.teacher is None


def test_an_unknown_recipe_names_the_known_ones():
  with pytest.raises(SystemExit, match="no-tracker"):
    recipes.get("nope")


@pytest.mark.parametrize("name", list(recipes.RECIPES))
def test_a_run_file_gives_back_the_model_of_its_recipe(tmp_path, name):
  recipe = recipes.get(name)
  cfg = recipe.make_runner_cfg()
  write_run_file(tmp_path, recipe.name, recipe.task, cfg)
  snapshot = tmp_path / "snapshots" / "5000"
  snapshot.mkdir(parents=True)

  for directory in (tmp_path, snapshot):
    run = recipes.read_run(directory)
    assert (run.recipe, run.task, run.source) == (
      name,
      recipe.task,
      tmp_path / RUN_FILE,
    )
    # A baseline's own settings do not shape the model; the shared ones do.
    for field in fields(SuperVisualMimicRunnerCfg):
      if field.name == "policy":
        continue
      assert getattr(run.runner_cfg, field.name) == getattr(cfg, field.name), field.name
    assert asdict(run.runner_cfg.tasks) == asdict(cfg.tasks)


def test_a_checkpoint_without_a_run_file_takes_a_recipe(tmp_path):
  run = recipes.read_run(tmp_path)
  assert (run.recipe, run.task, run.source) == (recipes.DEFAULT_RECIPE, MAIN_TASK, None)
  assert not recipes.read_run(tmp_path, "tracker").runner_cfg.tasks.vision.enabled


def test_a_named_recipe_overrules_the_run_file(tmp_path):
  ours = recipes.get("ours")
  write_run_file(tmp_path, ours.name, ours.task, ours.make_runner_cfg())
  assert recipes.read_run(tmp_path, "tracker").recipe == "tracker"
