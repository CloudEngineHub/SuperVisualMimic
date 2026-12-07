"""Where the files that are not in git live: clips, runs, other projects.

Everything hangs off one directory, the repository itself unless ``SVM_HOME``
names another (a scratch file system on a cluster, say):

  data/<set>/{train,test}/*.npz   clips
  external/                       other projects the PHP baseline runs
  logs/<task>/<timestamp>/        runs, relative to where training is started
"""

from __future__ import annotations

import os
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CLIPS = "parkour16"
"""The clip set of the paper's results: sixteen kinds of obstacle, alone and in
courses (see ``assets.toml``)."""


def home() -> Path:
  """The directory that holds ``data/`` and ``external/``."""
  override = os.environ.get("SVM_HOME")
  if override:
    return Path(override).expanduser().resolve()
  # An editable install, which ``uv sync`` makes, lives in the repository.
  if (_PACKAGE_ROOT / "pyproject.toml").is_file():
    return _PACKAGE_ROOT
  return Path.cwd()


def data_dir() -> Path:
  return home() / "data"


def external_dir() -> Path:
  return home() / "external"


def clips(name: str, part: str) -> str:
  """The glob of the clips of set ``name``: its ``train`` or ``test`` part."""
  return str(data_dir() / name / part / "*.npz")


def held_out_clips(motion_file: str | None, name: str = DEFAULT_CLIPS) -> str:
  """``motion_file``, or without one the held-out clips of set ``name``."""
  if motion_file is not None:
    return motion_file
  pattern = clips(name, "test")
  require_clips(pattern)
  return pattern


def require_clips(pattern: str) -> None:
  """Fail with what to do when ``pattern``, a default of ours, matches no clip."""
  directory = Path(pattern).parent
  if any(directory.glob(Path(pattern).name)):
    return
  raise SystemExit(
    f"[ERROR] No clips at {pattern}.\n"
    "        Fetch them with `uv run svm download`, or name your own with"
    " --motion-file."
  )
