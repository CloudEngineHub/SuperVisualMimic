"""The ``svm`` command and what its scripts share."""

from __future__ import annotations

import importlib.util

import pytest

from supervisualmimic import cli, paths, recipes
from supervisualmimic.scripts.common import expand_motion_file, peek_flags


def test_every_command_names_a_module_with_a_main():
  for module, _ in cli.COMMANDS.values():
    assert importlib.util.find_spec(module) is not None, module
  for module in cli.BASELINES_ELSEWHERE.values():
    assert importlib.util.find_spec(module) is not None, module


def test_usage_lists_the_commands(capsys):
  cli.main([])
  out = capsys.readouterr().out
  for command in (*cli.COMMANDS, "baseline", "recipes", "check"):
    assert f"  {command} " in out


def test_recipes_and_baselines_are_listed(capsys):
  cli.main(["recipes"])
  out = capsys.readouterr().out
  assert all(name in out for name in recipes.RECIPES)
  cli.main(["baseline"])
  out = capsys.readouterr().out
  assert "php-student" in out and "distill-ppo" in out and "no-tracker" not in out


def test_unknown_names_are_refused():
  with pytest.raises(SystemExit, match="Unknown command"):
    cli.main(["nope"])
  with pytest.raises(SystemExit, match="Unknown baseline"):
    cli.main(["baseline", "ours"])


def test_peek_flags_reads_without_consuming():
  args = ["--recipe", "ppo", "--runner.max-iterations", "5", "--task=T"]
  assert peek_flags(args, "recipe", "task", "checkpoint-dir") == {
    "recipe": "ppo",
    "task": "T",
    "checkpoint-dir": None,
  }
  assert args[0] == "--recipe"
  # A longer flag that begins alike is not taken for it.
  assert peek_flags(["--recipe-name", "x"], "recipe") == {"recipe": None}


def test_motion_file_values():
  assert expand_motion_file("a/*.npz") == "a/*.npz"
  assert expand_motion_file("a.npz, b.npz") == ["a.npz", "b.npz"]


def test_clips_live_under_the_home_directory(tmp_path, monkeypatch):
  monkeypatch.setenv("SVM_HOME", str(tmp_path))
  assert paths.clips("php5", "test") == str(tmp_path / "data/php5/test/*.npz")
  with pytest.raises(SystemExit, match="svm download"):
    paths.held_out_clips(None, "php5")
  assert paths.held_out_clips("mine/*.npz") == "mine/*.npz"
  (tmp_path / "data/php5/test").mkdir(parents=True)
  (tmp_path / "data/php5/test/a.npz").write_bytes(b"")
  assert paths.held_out_clips(None, "php5").endswith("php5/test/*.npz")


def test_a_student_takes_the_newest_finished_tracker(tmp_path):
  from supervisualmimic.runners.runner import SuperVisualMimicRunnerCfg, write_run_file
  from supervisualmimic.scripts.train import newest_tracker_run

  def run(name: str, recipe: str, finished: bool):
    directory = tmp_path / "Task" / name
    directory.mkdir(parents=True)
    write_run_file(directory, recipe, "Task", SuperVisualMimicRunnerCfg(), finished)
    return directory

  assert newest_tracker_run(tmp_path) is None
  older = run("2026-01-01_00-00-00", "tracker", True)
  run("2026-01-02_00-00-00", "ours", True)
  run("2026-01-03_00-00-00", "tracker", False)
  assert newest_tracker_run(tmp_path) == older


def test_scores_are_summarized_per_snapshot_and_over_the_last_four(tmp_path):
  import json

  from supervisualmimic.scripts.score import summarize

  for iteration in range(0, 6000, 1000):
    for mode, bonus in (("clock", 0), ("commander", 2)):
      score = {"crossed_all_on_feet": iteration // 100 + bonus}
      (tmp_path / f"it{iteration}_{mode}.json").write_text(json.dumps(score))
  summary = summarize(tmp_path)
  assert [row["iteration"] for row in summary["snapshots"]] == list(
    range(0, 6000, 1000)
  )
  assert summary["snapshots"][-1] == {
    "iteration": 5000,
    "clock": 50.0,
    "commander": 52.0,
    "mean": 51.0,
  }
  assert summary["final_over"] == [2000, 3000, 4000, 5000]
  assert summary["final"] == (21 + 31 + 41 + 51) / 4
