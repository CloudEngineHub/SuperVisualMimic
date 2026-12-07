"""Score a run along its training: every snapshot on the held-out clips.

  svm score --run-dir logs/SuperVisualMimic-G1/<run>

For each ``snapshots/<iteration>`` of the run this writes
``scores/it<iteration>_clock.json`` and ``..._commander.json``: the evaluation
of ``svm eval`` with the direction commands given by the clock, as recorded in
the clip, and by the commander, which follows the robot's progress. A state
tracker reads the reference and is scored by the clock alone. A snapshot that
already has its score is skipped, so the command can be run again after it was
interrupted, or while the run is still training.

``crossed_all_on_feet`` in a score file is the number of held-out clips with
obstacles on which the robot crossed every obstacle and ended on its feet. The
paper plots, per snapshot, the mean of the two scores, and reports as a run's
final score the mean over its last four snapshots; both are printed at the end
and written to ``scores/summary.json``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import tyro

from supervisualmimic.paths import DEFAULT_CLIPS

_HEADLINE = "crossed_all_on_feet"
_FINAL_SNAPSHOTS = 4
"""Snapshots at the end of a run whose scores make its final score."""


@dataclass
class ScoreConfig:
  run_dir: str
  """Run directory with ``snapshots/``."""
  clips: str = DEFAULT_CLIPS
  """A clip set in ``data/``: its ``test`` part is played."""
  motion_file: str | None = None
  """Clips to play in place of those of ``clips``."""
  variant: int = 8
  """Terrain variant; training never uses 8 and 9."""
  every: int = 1
  """Score only the snapshots whose iteration is a multiple of this."""
  out: str = "scores"
  """Directory of the score files, inside the run directory."""
  recipe: str | None = None
  """For a run without ``run.json``: the recipe it was trained as."""


def _evaluate(snapshot: Path, output: Path, cfg: ScoreConfig, extra: list[str]) -> None:
  command = [sys.executable, "-m", "supervisualmimic.cli", "eval"]
  command += ["--checkpoint-dir", str(snapshot), "--variant", str(cfg.variant)]
  if cfg.motion_file is not None:
    command += ["--motion-file", cfg.motion_file]
  else:
    command += ["--clips", cfg.clips]
  if cfg.recipe is not None:
    command += ["--recipe", cfg.recipe]
  command += ["--output-file", str(output), *extra]
  # Each evaluation is a process of its own: it frees the simulator's memory.
  env = {**os.environ, "WANDB_MODE": "disabled"}
  env.setdefault("MUJOCO_GL", "disable")
  log = output.with_suffix(".log")
  with log.open("w") as stream:
    result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
  if result.returncode != 0:
    output.unlink(missing_ok=True)
    raise SystemExit(f"[ERROR] The evaluation failed; see {log}")
  log.unlink()


def _headline(path: Path) -> float:
  return float(json.loads(path.read_text()).get(_HEADLINE, float("nan")))


def summarize(scores: Path) -> dict:
  """Per iteration the score of each mode and their mean, and the mean of the
  last snapshots' means."""
  rows: dict[int, dict[str, float]] = {}
  for path in scores.glob("it*_*.json"):
    iteration, mode = path.stem.removeprefix("it").split("_", 1)
    rows.setdefault(int(iteration), {})[mode] = _headline(path)
  table = []
  for iteration in sorted(rows):
    modes = rows[iteration]
    mean = sum(modes.values()) / len(modes)
    table.append({"iteration": iteration, **modes, "mean": mean})
  final = table[-_FINAL_SNAPSHOTS:]
  summary = {
    "score": _HEADLINE,
    "snapshots": table,
    "final": sum(row["mean"] for row in final) / len(final) if final else None,
    "final_over": [row["iteration"] for row in final],
  }
  return summary


def score(cfg: ScoreConfig) -> dict:
  run_dir = Path(cfg.run_dir).expanduser()
  snapshots = run_dir / "snapshots"
  if not snapshots.is_dir():
    raise SystemExit(
      f"[ERROR] {run_dir} keeps no snapshots; train with --runner.snapshot-interval N."
    )
  # A policy that reads the reference follows it, not a commander.
  from supervisualmimic import recipes

  sees = recipes.read_run(run_dir, cfg.recipe).runner_cfg.tasks.vision.enabled
  modes: dict[str, list[str]] = {"clock": []}
  if sees:
    modes["commander"] = ["--commander.enabled", "True"]

  scores = run_dir / cfg.out
  scores.mkdir(parents=True, exist_ok=True)
  iterations = sorted(int(p.name) for p in snapshots.iterdir() if p.name.isdigit())
  for iteration in iterations:
    if iteration % cfg.every != 0:
      continue
    for mode, extra in modes.items():
      output = scores / f"it{iteration}_{mode}.json"
      if output.is_file() and output.stat().st_size > 0:
        continue
      print(f"[INFO] Iteration {iteration}, {mode}", flush=True)
      _evaluate(snapshots / str(iteration), output, cfg, extra)
      print(f"         {_HEADLINE}: {_headline(output):.0f}", flush=True)

  summary = summarize(scores)
  (scores / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
  print(f"\n  iteration  {'  '.join(f'{mode:>9}' for mode in modes)}       mean")
  for row in summary["snapshots"]:
    cells = "  ".join(f"{row.get(mode, float('nan')):>9.0f}" for mode in modes)
    print(f"  {row['iteration']:>9}  {cells}  {row['mean']:>9.1f}")
  if summary["final"] is not None:
    print(
      f"\n  final score (mean of the last {len(summary['final_over'])} snapshots):"
      f" {summary['final']:.1f}"
    )
  print(f"[INFO] Scores in {scores}")
  return summary


def main(argv: list[str] | None = None) -> None:
  score(tyro.cli(ScoreConfig, args=argv, description=__doc__))


if __name__ == "__main__":
  main()
