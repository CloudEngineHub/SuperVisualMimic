"""Run the port's ``scripts/train.py`` with its W&B logging working.

rsl_rl 5.0.1, which the port installs, opens its W&B run with
``wandb.Settings(start_method="thread")``; the wandb the same environment
resolves to no longer has that setting and refuses it, so ``--agent.logger=wandb``
fails before the first iteration. This drops the one argument and changes
nothing else: the arguments are those of ``scripts/train.py``, and the run
directory is ``logs/rsl_rl/...`` under the directory it is started from.

  cd external/parkour_mjlab && .venv/bin/python \
    ../../baselines/php/train_port.py Unitree-G1-PHP-Low-Step-Teacher ...

``train.sh`` does this for the five teachers and the student.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

import wandb


def _home() -> Path:
  """Where ``data/`` and ``external/`` are: the repository, or ``SVM_HOME``."""
  override = os.environ.get("SVM_HOME")
  return (
    Path(override).expanduser() if override else Path(__file__).resolve().parents[2]
  )


PORT_ROOT = Path(
  os.environ.get("PARKOUR_MJLAB_ROOT", _home() / "external" / "parkour_mjlab")
).resolve()


class _Settings(wandb.Settings):
  """``wandb.Settings`` that still takes the removed ``start_method``."""

  def __init__(self, *args, start_method: str | None = None, **kwargs) -> None:
    del start_method
    super().__init__(*args, **kwargs)


def main() -> None:
  wandb.Settings = _Settings
  train = PORT_ROOT / "scripts" / "train.py"
  sys.argv[0] = str(train)
  sys.path.insert(0, str(PORT_ROOT))
  runpy.run_path(str(train), run_name="__main__")


if __name__ == "__main__":
  main()
