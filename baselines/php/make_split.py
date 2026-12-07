"""Give the parkour_mjlab port our split of PHP's clips into training and held-out.

Our clips are ``<prefix>__<name>.npz`` (``scripts/php_to_npz.py``), converted
from ``<bundle>/<name>_motion.npz`` and ``<name>_terrain.npy``. The prefix names
the bundle, so a clip maps back to its pair of bundle files by name. The map is
also checked by content: the same frame count, root path and boxes.

The port reads a teacher's clips from one bundle folder and the student's from a
root that holds the five folders by the names in its ``BUNDLES``. This writes

  <output>/train/php-motions-<skill>-v1/   our training clips
  <output>/test/php-motions-<skill>-v1/    our held-out clips

as symlinks to the bundle files, and ``<output>/manifest.json``, the map.

The port draws a clip's terrain variant from all the variants its terrain file
has. ``--train-variants N`` also writes ``<output>/train_variants0-<N-1>/``, the
training clips with terrain files cut to their first N variants (copies, not
symlinks), so that a policy trained on it has not seen the later ones.

Run with any Python that has numpy, which ``setup.sh`` does:
  python baselines/php/make_split.py --train-variants 8
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def _home() -> Path:
  """Where ``data/`` and ``external/`` are: the repository, or ``SVM_HOME``."""
  override = os.environ.get("SVM_HOME")
  return (
    Path(override).expanduser() if override else Path(__file__).resolve().parents[2]
  )


BUNDLE_OF_PREFIX = {
  "locomotion": ("motions-locomotion", "php-motions-locomotion-v1"),
  "low_step": ("motions-low-step", "php-motions-low-step-v1"),
  "high_step": ("motions-high-step", "php-motions-high-step-v1"),
  "low_climb_76": ("motions-low-climb-76", "php-motions-low-climb-76-v1"),
  "high_climb_76": ("motions-high-climb-76", "php-motions-high-climb-76-v1"),
}
"""Per clip prefix of ours: the bundle's folder in our data, and the folder name
the port looks for (``BUNDLES`` in its ``src/tasks/php/dataset.py``)."""

_MOTION, _TERRAIN = "_motion.npz", "_terrain.npy"


def bundle_pair(bundles: Path, clip: Path) -> tuple[str, Path, Path]:
  """The port's folder name and the motion and terrain files of our ``clip``."""
  prefix, _, name = clip.stem.partition("__")
  if prefix not in BUNDLE_OF_PREFIX or not name:
    raise ValueError(f"{clip.name}: not a clip of the five bundles")
  source, port_folder = BUNDLE_OF_PREFIX[prefix]
  motion = bundles / source / f"{name}{_MOTION}"
  terrain = bundles / source / f"{name}{_TERRAIN}"
  for path in (motion, terrain):
    if not path.is_file():
      raise FileNotFoundError(f"{clip.name}: no {path}")
  return port_folder, motion, terrain


def check_same_clip(clip: Path, motion: Path, terrain: Path) -> None:
  """Our ``clip`` has to be the conversion of this pair, not just its namesake."""
  ours = np.load(clip, allow_pickle=False)
  theirs = np.load(motion, allow_pickle=False)
  if ours["joint_pos"].shape[0] != theirs["joint_pos"].shape[0]:
    raise ValueError(f"{clip.name}: frame count differs from {motion}")
  # The bundle packs the root pose into the first seven joint positions.
  root = theirs["joint_pos"][:, :3].astype(np.float32)
  if not np.array_equal(ours["root_pos_w"], root):
    raise ValueError(f"{clip.name}: root path differs from {motion}")
  boxes = np.load(terrain, allow_pickle=False).astype(np.float32)
  if not np.array_equal(ours["terrain_boxes"], boxes):
    raise ValueError(f"{clip.name}: boxes differ from {terrain}")


def _clear(folder: Path) -> None:
  """Remove the motion and terrain entries of an earlier run from ``folder``."""
  for pattern in (f"*{_MOTION}", f"*{_TERRAIN}"):
    for path in folder.glob(pattern):
      path.unlink()


def write_split(
  root: Path, pairs: list[tuple[str, Path, Path]], variants: int | None
) -> None:
  """Fill ``root`` with one folder per bundle. Terrain files are symlinks, or
  with ``variants`` copies cut to that many variants."""
  for port_folder in {folder for folder, _, _ in pairs}:
    (root / port_folder).mkdir(parents=True, exist_ok=True)
    _clear(root / port_folder)
  for port_folder, motion, terrain in pairs:
    (root / port_folder / motion.name).symlink_to(motion)
    target = root / port_folder / terrain.name
    if variants is None:
      target.symlink_to(terrain)
      continue
    boxes = np.load(terrain, allow_pickle=False)
    if boxes.shape[1] < variants:
      raise ValueError(f"{terrain}: has {boxes.shape[1]} variants, not {variants}")
    np.save(target, boxes[:, :variants])


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  data = _home() / "data"
  parser.add_argument("--bundles", type=Path, default=data / "php_bundles")
  parser.add_argument("--split", type=Path, default=data / "php5")
  parser.add_argument("--output", type=Path, default=data / "php_bundles_split")
  parser.add_argument("--train-variants", type=int, default=None)
  args = parser.parse_args()
  bundles = args.bundles.expanduser().resolve()

  manifest: dict[str, dict[str, dict[str, str]]] = {}
  pairs: dict[str, list[tuple[str, Path, Path]]] = {}
  used: dict[Path, str] = {}
  for part in ("train", "test"):
    clips = sorted((args.split / part).glob("*.npz"))
    if not clips:
      raise FileNotFoundError(f"no clips in {args.split / part}")
    manifest[part], pairs[part] = {}, []
    for clip in clips:
      port_folder, motion, terrain = bundle_pair(bundles, clip)
      check_same_clip(clip, motion, terrain)
      if motion in used:
        raise ValueError(f"{motion} is the source of {used[motion]} and {clip.name}")
      used[motion] = clip.name
      pairs[part].append((port_folder, motion, terrain))
      manifest[part][clip.stem] = {
        "port_folder": port_folder,
        "motion": str(motion),
        "terrain": str(terrain),
      }

  in_bundles = {
    path
    for source, _ in BUNDLE_OF_PREFIX.values()
    for path in (bundles / source).glob(f"*{_MOTION}")
  }
  unused = sorted(str(path) for path in in_bundles - set(used))
  print(
    f"[INFO] {len(manifest['train'])} training and {len(manifest['test'])} held-out "
    f"clips map to {len(used)} of the {len(in_bundles)} bundle motions, each to its"
    f" own; {len(unused)} bundle motions are in neither"
  )
  for path in unused:
    print(f"  in no split: {path}")

  output = args.output.expanduser().resolve()
  for part in ("train", "test"):
    write_split(output / part, pairs[part], None)
  if args.train_variants is not None:
    name = f"train_variants0-{args.train_variants - 1}"
    write_split(output / name, pairs["train"], args.train_variants)
  (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
  for folder in sorted(path for path in output.iterdir() if path.is_dir()):
    counts = {
      sub.name: len(list(sub.glob(f"*{_MOTION}"))) for sub in sorted(folder.iterdir())
    }
    print(f"[INFO] {folder}: {sum(counts.values())} clips {counts}")


if __name__ == "__main__":
  main()
