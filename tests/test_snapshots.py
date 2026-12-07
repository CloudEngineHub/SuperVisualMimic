"""Checkpoints a run keeps along its training (``snapshot_interval``)."""

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from supervisualmimic.runners.runner import (
  RUN_FILE,
  SuperVisualMimicRunner,
  SuperVisualMimicRunnerCfg,
)


def _runner(interval: int, critic: nn.Module | None) -> SimpleNamespace:
  learner = SimpleNamespace(actor=nn.Linear(3, 2))
  if critic is not None:
    learner.critic = critic
  runner = SimpleNamespace(
    cfg=SimpleNamespace(snapshot_interval=interval),
    policy_learner=learner,
    _wm=SimpleNamespace(bundle=lambda: {"dynamics": {"w": torch.ones(2)}}),
  )
  runner._save_weights = lambda directory: SuperVisualMimicRunner._save_weights(
    runner, directory
  )
  return runner


@pytest.mark.parametrize("critic", [None, nn.Linear(4, 1)])
def test_keeps_the_weights_of_every_interval(tmp_path, critic):
  runner = _runner(interval=5, critic=critic)
  for iteration in range(11):
    SuperVisualMimicRunner._save_snapshot(runner, tmp_path, iteration)

  kept = sorted(int(p.name) for p in (tmp_path / "snapshots").iterdir())
  assert kept == [0, 5, 10]
  names = {"world_model.pt", "actor.pt", "info.json"}
  names |= {"critic.pt"} if critic else set()
  assert {p.name for p in (tmp_path / "snapshots" / "5").iterdir()} == names
  info = [
    json.loads((tmp_path / "snapshots" / str(k) / "info.json").read_text())
    for k in kept
  ]
  assert [i["iteration"] for i in info] == kept
  # The run's clock only moves forward.
  elapsed = [i["elapsed_seconds"] for i in info]
  assert elapsed == sorted(elapsed) and elapsed[0] > 0.0
  actor = torch.load(tmp_path / "snapshots" / "10" / "actor.pt")
  assert torch.equal(actor["weight"], runner.policy_learner.actor.weight)


def test_keeps_nothing_by_default(tmp_path):
  runner = _runner(interval=0, critic=None)
  for iteration in range(3):
    SuperVisualMimicRunner._save_snapshot(runner, tmp_path, iteration)
  assert not (tmp_path / "snapshots").exists()


def test_runs_started_in_the_same_second_get_their_own_directory(tmp_path, monkeypatch):
  monkeypatch.chdir(tmp_path)
  runner = SimpleNamespace(
    task_id="Task", recipe="ours", cfg=SuperVisualMimicRunnerCfg(history_length=10)
  )
  first = SuperVisualMimicRunner._create_log_dir(runner)
  (first / "actor.pt").write_text("the first run's")
  others = [SuperVisualMimicRunner._create_log_dir(runner) for _ in range(3)]

  # Unless the clock ticked in between, the later ones carry a suffix.
  assert len({first, *others}) == 4
  assert all(d.is_dir() and [p.name for p in d.iterdir()] == [RUN_FILE] for d in others)
  assert (first / "actor.pt").read_text() == "the first run's"
  assert runner.log_dir == others[-1]


def test_a_run_directory_says_what_it_was_trained_as(tmp_path, monkeypatch):
  monkeypatch.chdir(tmp_path)
  runner = SimpleNamespace(
    task_id="Task", recipe="ours", cfg=SuperVisualMimicRunnerCfg(history_length=10)
  )
  record = json.loads(
    (SuperVisualMimicRunner._create_log_dir(runner) / RUN_FILE).read_text()
  )
  assert record["recipe"] == "ours" and record["task"] == "Task"
  assert record["runner_cfg"]["history_length"] == 10
  # Only a run that trained to its end says so.
  assert record["finished"] is False
