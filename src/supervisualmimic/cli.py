"""The ``svm`` command: one entry point for everything in the repository.

  svm download                 fetch the clips
  svm train                    train the method, or ``--recipe <name>``
  svm eval                     score a trained run on the held-out clips
  svm baseline <name>          train or evaluate a baseline
  svm score --run-dir <run>    score every snapshot of a run
  svm recipes                  list what can be trained
  svm check                    is everything installed and fetched?

``svm <command> --help`` shows a command's flags.
"""

from __future__ import annotations

import importlib
import sys
import warnings

# Command -> (module with a ``main(argv)``, what it does). Modules are imported
# only when their command runs: most of them start the simulator's libraries.
COMMANDS: dict[str, tuple[str, str]] = {
  "download": (
    "supervisualmimic.assets",
    "fetch the clips, and PHP's files for its baselines",
  ),
  "train": ("supervisualmimic.scripts.train", "train a recipe"),
  "eval": ("supervisualmimic.scripts.evaluate", "score a policy on a clip set"),
  "score": ("supervisualmimic.scripts.score", "score every snapshot of a run"),
  "export": (
    "supervisualmimic.scripts.export_vision",
    "export a depth policy: MuJoCo model, ONNX network, metadata",
  ),
  "sim2sim": (
    "supervisualmimic.scripts.sim2sim",
    "play an export in plain MuJoCo on the CPU",
  ),
  "rehearse": (
    "supervisualmimic.scripts.rehearse",
    "play an export through the real robot's controller",
  ),
  "convert": (
    "supervisualmimic.scripts.php_to_npz",
    "convert PHP motion/terrain pairs to clips",
  ),
  "split": ("supervisualmimic.scripts.split_clips", "hold clips out of a set"),
  "replay": (
    "supervisualmimic.scripts.replay_reference",
    "render a clip over its boxes, without physics",
  ),
  "wm-diagnostics": (
    "supervisualmimic.scripts.wm_diagnostics",
    "the world model's prediction error against the simulator",
  ),
  "wm-jacobian": (
    "supervisualmimic.scripts.wm_jacobian",
    "the world model's gradient against the simulator's",
  ),
  "sim-jacobian": (
    "supervisualmimic.scripts.sim_jacobian",
    "the simulator's gradient, by finite differences in plain MuJoCo",
  ),
}

BASELINES_ELSEWHERE = {
  "php-student": "supervisualmimic.scripts.evaluate_php_student",
}
"""Baselines that are evaluated, not trained by a recipe."""


def _usage() -> str:
  width = max(map(len, COMMANDS))
  lines = [__doc__.rstrip(), "", "commands:"]
  lines += [f"  {name:<{width}}  {what}" for name, (_, what) in COMMANDS.items()]
  lines += [
    f"  {'baseline':<{width}}  train or evaluate a baseline (svm baseline --help)",
    f"  {'recipes':<{width}}  list the recipes and tasks",
    f"  {'check':<{width}}  report the state of the installation",
  ]
  return "\n".join(lines)


def _check() -> int:
  """Say what is installed and fetched, and what is not. Returns the number of
  things a first run needs and lacks."""
  import importlib.metadata as metadata

  import torch

  from supervisualmimic import assets, paths

  missing = 0
  print(f"supervisualmimic {metadata.version('supervisualmimic')} in {paths.home()}")
  for package in ("torch", "mujoco", "mujoco-warp", "warp-lang", "mjlab"):
    print(f"  {package:<12} {metadata.version(package)}")
  if torch.cuda.is_available():
    properties = torch.cuda.get_device_properties(0)
    memory = properties.total_memory / 2**30
    print(f"[ OK ] GPU: {properties.name}, {memory:.0f} GB")
    if memory < 40:
      print(
        "         The method at the paper's size needs more than 32 GB. Train with"
        "\n         --num-envs 2048 --runner.policy.batch-size 2048 (about 22 GB)."
      )
  else:
    missing += 1
    print("[FAIL] No CUDA GPU: training and `svm eval` need one.")
  for asset in assets.load_manifest().values():
    if asset.installed():
      print(f"[ OK ] {asset.name}: {asset.target}")
    elif asset.default:
      missing += 1
      print(f"[FAIL] {asset.name} is missing: run `uv run svm download`")
    else:
      print(f"[ -- ] {asset.name}: not fetched (optional)")
  port = paths.external_dir() / "parkour_mjlab" / ".venv"
  state = "set up" if port.is_dir() else "not set up (optional: baselines/php/setup.sh)"
  print(f"[ {'OK' if port.is_dir() else '--'} ] PHP's training recipe: {state}")
  if not missing:
    print("\nReady. Try: uv run svm train")
  return missing


def _recipes() -> str:
  from supervisualmimic import recipes
  from supervisualmimic.tasks import task_ids

  return "\n".join(
    [
      "recipes (hours of the paper's run: one 96 GB GPU, 4,096 robots; a"
      " student's hours follow its teacher's):",
      recipes.describe(),
      "",
      "tasks (--task):",
      *(f"  {task}" for task in task_ids()),
    ]
  )


def _baseline(argv: list[str]) -> None:
  from supervisualmimic import recipes

  trained = [r for r in recipes.RECIPES.values() if r.baseline]
  if not argv or argv[0] in ("-h", "--help"):
    width = max(len(r.name) for r in trained)
    print("usage: svm baseline <name> [flags of svm train]\n\ntrained here:")
    for recipe in trained:
      print(f"  {recipe.name:<{width}}  {recipe.hours:>4.1f} h  {recipe.summary}")
    print(
      "\nevaluated here:\n"
      f"  {'php-student':<{width}}          PHP's released depth student, scored"
      " as ours\n\n"
      "PHP's own training recipe runs through its mjlab port: see"
      " baselines/php/README.md.\n"
      "baselines/README.md has the results and the cost of each."
    )
    return
  name, rest = argv[0], argv[1:]
  if name in BASELINES_ELSEWHERE:
    importlib.import_module(BASELINES_ELSEWHERE[name]).main(rest)
    return
  if name not in {r.name for r in trained}:
    raise SystemExit(f"[ERROR] Unknown baseline {name!r}; see `svm baseline --help`.")
  importlib.import_module("supervisualmimic.scripts.train").main(
    ["--recipe", name, *rest]
  )


def main(argv: list[str] | None = None) -> None:
  # A dependency's note to its own developers, printed on every start.
  warnings.filterwarnings("ignore", message=".*torch.jit.script.*deprecated")
  argv = sys.argv[1:] if argv is None else argv
  if not argv or argv[0] in ("-h", "--help", "help"):
    print(_usage())
    return
  command, rest = argv[0], argv[1:]
  if command == "recipes":
    print(_recipes())
  elif command == "check":
    raise SystemExit(1 if _check() else 0)
  elif command == "baseline":
    _baseline(rest)
  elif command in COMMANDS:
    # Help and errors name the command as it was typed.
    sys.argv = [f"svm {command}", *rest]
    importlib.import_module(COMMANDS[command][0]).main(rest)
  else:
    raise SystemExit(f"[ERROR] Unknown command {command!r}.\n\n{_usage()}")


if __name__ == "__main__":
  main()
