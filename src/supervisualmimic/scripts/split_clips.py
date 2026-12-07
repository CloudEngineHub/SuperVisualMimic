"""Split a directory of motion clips into training and held-out sets.

Clips are named ``<group>__<name>.npz`` (see ``php_to_npz.py``). Within each
group, sorted by name, every ``every``-th clip starting at ``offset`` is held
out. The two sets are directories of relative symlinks to the original files.

  svm split --input-dir data/my_clips --output-dir data/my_set

``svm train --clips my_set`` then trains on ``data/my_set/train``.
"""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

import tyro


def split(input_dir: str, output_dir: str, every: int = 10, offset: int = 4) -> None:
  """Hold out every ``every``-th clip of each group of ``input_dir``, starting
  at ``offset``; ``output_dir`` gets ``train/`` and ``test/``."""
  source = Path(os.path.expanduser(input_dir)).resolve()
  target = Path(os.path.expanduser(output_dir)).resolve()
  groups: dict[str, list[Path]] = defaultdict(list)
  for clip in sorted(source.glob("*.npz")):
    groups[clip.name.split("__")[0]].append(clip)
  if not groups:
    raise ValueError(f"no .npz clips in {source}")

  counts = {"train": 0, "test": 0}
  for split in counts:
    (target / split).mkdir(parents=True, exist_ok=True)
  for group, clips in groups.items():
    held_out = 0
    for index, clip in enumerate(clips):
      split = "test" if index % every == offset else "train"
      link = target / split / clip.name
      if link.is_symlink() or link.exists():
        link.unlink()
      link.symlink_to(os.path.relpath(clip, link.parent))
      counts[split] += 1
      held_out += split == "test"
    print(f"  {group}: {len(clips) - held_out} train, {held_out} held out")
  print(
    f"[INFO] {counts['train']} train and {counts['test']} held-out clips in {target}"
  )


def main(argv: list[str] | None = None) -> None:
  tyro.cli(split, args=argv)


if __name__ == "__main__":
  main()
