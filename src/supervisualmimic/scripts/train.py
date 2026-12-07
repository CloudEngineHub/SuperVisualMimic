"""Train a recipe: the method, a variant of it, or a baseline.

  svm train                              the method, as in the paper
  svm train --recipe no-tracker          one of its variants
  svm baseline ppo                       a baseline (= svm train --recipe ppo)
  svm train --clips php5 --runner.max-iterations 50001
                                         on PHP's five bundles: about 4 hours

``svm recipes`` lists the recipes. A recipe sets every flag of this script, and
flags on the command line change it: ``--num-envs 2048
--runner.policy.batch-size 2048`` fits the method into about 22 GB of GPU memory,
``--env.seed 2`` is another seed, ``--help`` shows the rest.

A run writes ``logs/<task>/<timestamp>/``: the latest weights, ``run.json``
(what it was trained as) and, every ``--runner.snapshot-interval`` iterations,
a checkpoint in ``snapshots/<iteration>/``. With ``--score True`` every snapshot
is scored on the held-out clips when training ends (see ``svm score``).

The students (``distill``, ``distill-ppo``) imitate a trained state-based
tracker: ``--teacher <run directory>``, or without it the newest finished run
of ``svm baseline tracker`` under ``logs/``. ``--teacher-decoder True`` also
starts the student from the teacher's decoder.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import mjlab
import tyro
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import load_env_cfg

from supervisualmimic import paths, recipes
from supervisualmimic.runners.runner import RUN_FILE, SuperVisualMimicRunnerCfg
from supervisualmimic.scripts.common import (
  create_env,
  expand_motion_file,
  peek_flags,
  setup_device,
)
from supervisualmimic.tasks import task_ids


@dataclass
class TrainConfig[RunnerCfgT: SuperVisualMimicRunnerCfg]:
  env: ManagerBasedRlEnvCfg
  runner: RunnerCfgT
  recipe: str = recipes.DEFAULT_RECIPE
  """The run of the paper to start from; ``svm recipes`` lists them."""
  task: str | None = None
  """Train the recipe on another task than its own (``svm recipes`` lists them)."""
  clips: str = recipes.DEFAULT_CLIPS
  """A clip set in ``data/``: the run trains on its ``train`` part."""
  motion_file: str | None = None
  """Clips to train on in place of ``clips``: a path, a glob, or several
  separated by commas."""
  num_envs: int = 4096
  """Simulated robots. The imagined rollouts are sized separately, by
  ``--runner.policy.batch-size``."""
  device: str | None = None
  teacher: str | None = None
  """For the students: run directory of the state-based tracker they imitate."""
  teacher_decoder: bool = False
  """For the students: start from the teacher's decoder, with a fresh depth
  encoder."""
  score: bool = False
  """Score every snapshot on the held-out clips once training has ended."""


def newest_tracker_run(logs: Path = Path("logs")) -> Path | None:
  """The newest run under ``logs`` that was trained as the ``tracker`` recipe and
  trained to its end."""
  runs = []
  for run_file in logs.glob(f"*/*/{RUN_FILE}"):
    record = json.loads(run_file.read_text())
    if record.get("recipe") == "tracker" and record.get("finished"):
      runs.append(run_file.parent)
  return max(runs, key=lambda run: run.name, default=None)


def _set_teacher(args: TrainConfig, recipe: recipes.Recipe) -> None:
  if not recipe.needs_teacher:
    if args.teacher is not None or args.teacher_decoder:
      raise SystemExit(f"[ERROR] The recipe {recipe.name!r} has no teacher.")
    return
  distill = args.runner.distill  # type: ignore[attr-defined]
  teacher = args.teacher or distill.teacher
  if teacher is None:
    found = newest_tracker_run()
    if found is None:
      raise SystemExit(
        f"[ERROR] The recipe {recipe.name!r} imitates a trained state-based"
        " tracker and found no finished run of one under logs/.\n"
        "        Train one first with `uv run svm baseline tracker`, or name"
        " one with --teacher <run directory>."
      )
    teacher = str(found)
  if not (Path(teacher).expanduser() / "actor.pt").is_file():
    raise SystemExit(f"[ERROR] No actor.pt in the teacher's directory {teacher}.")
  print(f"[INFO] Teacher: {teacher}")
  distill.teacher = teacher
  if args.teacher_decoder:
    args.runner.init_from = teacher


def _hint_gpu_memory(args: TrainConfig) -> None:
  """Say so before a run that is known not to fit the GPU."""
  import torch

  if not torch.cuda.is_available():
    return
  total = torch.cuda.get_device_properties(0).total_memory / 2**30
  batch = getattr(args.runner.policy, "batch_size", 0)
  if total < 40 and args.num_envs >= 4096 and batch >= 4096:
    print(
      f"[WARN] This GPU has {total:.0f} GB. With 4,096 robots and 4,096 imagined"
      " rollouts the method needs more than 32 GB; add\n"
      "       --num-envs 2048 --runner.policy.batch-size 2048   (about 22 GB)"
    )


def parse(argv: list[str]) -> tuple[recipes.Recipe, str, TrainConfig]:
  """The recipe, the task and the settings of the run a command line asks for,
  with the clips and the teacher resolved."""
  first = peek_flags(argv, "recipe", "task")
  recipe = recipes.get(first["recipe"] or recipes.DEFAULT_RECIPE)
  task = first["task"] or recipe.task
  if task not in task_ids():
    raise SystemExit(
      f"[ERROR] Unknown task {task!r}; choose from {', '.join(task_ids())}"
    )

  env_cfg = load_env_cfg(task, play=False)
  recipe.prepare_env(env_cfg)
  runner_cfg = recipe.make_runner_cfg()
  args = tyro.cli(
    TrainConfig[type(runner_cfg)],
    args=argv,
    default=TrainConfig(env=env_cfg, runner=runner_cfg, recipe=recipe.name),
    description=__doc__,
    config=mjlab.TYRO_FLAGS,
  )

  if args.score and args.motion_file is not None:
    raise SystemExit(
      "[ERROR] --score True plays the held-out part of a clip set: name the"
      " set with --clips, or score the run afterwards with\n"
      "        `svm score --run-dir <run> --motion-file <held-out clips>`."
    )
  if args.motion_file is None:
    args.motion_file = paths.clips(args.clips, "train")
    paths.require_clips(args.motion_file)
  _set_teacher(args, recipe)
  motion = args.env.commands["motion"]
  motion.motion_file = expand_motion_file(args.motion_file)
  motion.sampling_mode = (
    "external" if args.runner.sampling_mode == "return" else args.runner.sampling_mode
  )
  return recipe, task, args


def main(argv: list[str] | None = None) -> None:
  recipe, task, args = parse(sys.argv[1:] if argv is None else argv)
  device = setup_device(args.device)
  print(f"[INFO] Recipe: {recipe.name} ({recipe.summary})")
  print(f"[INFO] Task: {task}; clips: {args.motion_file}")
  _hint_gpu_memory(args)

  env = create_env(args.env, args.num_envs, device)
  runner = recipe.runner_cls(
    env=env, cfg=args.runner, task_id=task, recipe=recipe.name, device=device
  )
  runner.run()

  run_dir = runner.log_dir
  print(f"[INFO] Run directory: {run_dir}")
  if args.score:
    # A fresh process: this one still holds the simulator's GPU memory.
    command = [sys.executable, "-m", "supervisualmimic.cli", "score"]
    command += ["--run-dir", str(run_dir), "--clips", args.clips]
    sys.stdout.flush()
    os.execv(sys.executable, command)
  print(f"[INFO] Evaluate it with: uv run svm eval --checkpoint-dir {run_dir}")


if __name__ == "__main__":
  main()
