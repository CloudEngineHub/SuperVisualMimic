"""What the command-line scripts share."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import mjlab
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from supervisualmimic import paths, recipes
from supervisualmimic.runners.runner import SuperVisualMimicRunnerCfg
from supervisualmimic.tasks import canonical_task, task_ids


def peek_flags(args: Sequence[str], *names: str) -> dict[str, str | None]:
  """The values of the ``--names`` on a command line, which stays as it is.

  A script's defaults depend on a few of its own flags (the recipe, the
  checkpoint); those are read here before the command line is parsed in full.
  """
  parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
  for name in names:
    parser.add_argument(f"--{name}", dest=name)
  known, _ = parser.parse_known_args(list(args))
  return vars(known)


def expand_motion_file(motion_file: str) -> str | list[str]:
  """A ``--motion-file`` value as the motion command takes it: a path, a glob,
  or a list of them from a value with commas."""
  if "," in motion_file:
    return [os.path.expanduser(p.strip()) for p in motion_file.split(",")]
  return os.path.expanduser(motion_file)


def setup_device(device: str | None = None) -> str:
  """Configure torch backends and resolve device."""
  configure_torch_backends()
  return device or ("cuda:0" if torch.cuda.is_available() else "cpu")


def create_env(
  env_cfg: ManagerBasedRlEnvCfg, num_envs: int, device: str
) -> RslRlVecEnvWrapper:
  """Set ``env_cfg.scene.num_envs`` and build a wrapped RL environment."""
  env_cfg.scene.num_envs = num_envs
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  return RslRlVecEnvWrapper(env)


@dataclass
class CheckpointConfig:
  """The flags of a script that loads a trained policy or its world model."""

  runner: SuperVisualMimicRunnerCfg = field(default_factory=SuperVisualMimicRunnerCfg)
  """Runner config the checkpoint was trained with. It comes from ``run.json``
  of the checkpoint's run; flags given here change it."""
  checkpoint_dir: str | None = None
  """Directory holding ``world_model.pt`` and ``actor.pt``: a run directory of
  ``svm train`` or one of its snapshots."""
  recipe: str | None = None
  """For a checkpoint without ``run.json``: the recipe it was trained as."""
  task: str | None = None
  """Use another task than the one the checkpoint was trained on."""


def parse_checkpoint_config[ConfigT: CheckpointConfig](
  config_cls: type[ConfigT], argv: list[str] | None, description: str | None
) -> tuple[str, ConfigT]:
  """Parse the command line of a script that loads a checkpoint, with the
  settings the checkpoint was trained with as the defaults.

  Returns the task to build and the config. A config with ``clips`` and no
  ``motion_file`` gets the held-out part of that clip set, and an ``interface``
  left at ``auto`` becomes ``vision`` for a policy that has it.
  """
  argv = sys.argv[1:] if argv is None else argv
  first = peek_flags(argv, "checkpoint-dir", "wandb-path", "recipe")
  checkpoint = first["checkpoint-dir"]
  from_wandb = first["wandb-path"] is not None
  if checkpoint is None and not from_wandb:
    raise SystemExit(
      "[ERROR] Name the policy to load: --checkpoint-dir <run directory>, a run"
      " of `svm train` under logs/\n        or one of its snapshots."
    )
  if checkpoint and not (Path(checkpoint).expanduser() / "actor.pt").is_file():
    raise SystemExit(f"[ERROR] No actor.pt in {checkpoint}.")
  run = recipes.read_run(
    Path(checkpoint).expanduser() if checkpoint else None, first["recipe"]
  )
  cfg = tyro.cli(
    config_cls,
    args=argv,
    default=config_cls(runner=run.runner_cfg, checkpoint_dir=checkpoint),
    description=description,
    config=mjlab.TYRO_FLAGS,
  )
  task = canonical_task(cfg.task or run.task)
  if task not in task_ids():
    raise SystemExit(
      f"[ERROR] Unknown task {task!r}; choose from {', '.join(task_ids())}"
    )
  if not from_wandb:
    origin = run.source or f"recipe {run.recipe!r} (the checkpoint has no run.json)"
    print(f"[INFO] Checkpoint: {cfg.checkpoint_dir}")
    print(f"[INFO] Trained as: {origin}")
  if getattr(cfg, "interface", None) == "auto":
    vision = cfg.runner.tasks.vision.enabled
    cfg.interface = "vision" if vision else "motion"  # type: ignore[attr-defined]
  if hasattr(cfg, "clips") and getattr(cfg, "motion_file", "") is None:
    cfg.motion_file = paths.clips(cfg.clips, "test")  # type: ignore[attr-defined]
    paths.require_clips(cfg.motion_file)  # type: ignore[attr-defined]
  return task, cfg
