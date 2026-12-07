"""Score the rollouts of a parkour_mjlab student by SuperVisualMimic's rules.

``rollout_student.py`` plays the student in the port's environment and saves,
per control step, where the robot's pelvis and its reference are. This replays
those steps through the objects ``evaluate.py`` scores its own vision policy
with, so that both policies are held to one rule:

- the obstacles of a clip and the crossings are ``find_obstacles`` and
  ``Crossings`` of ``supervisualmimic.terrain.crossing``, over the clip's boxes padded
  as ``supervisualmimic.terrain.command`` pads them;
- ``strayed``, ``lost``, ``distance`` and the rest are ``_Deviation`` of
  ``evaluate.py``, with the rules ``evaluate.make_env`` hands it: the
  ``anchor_pos`` and ``anchor_ori`` terminations of the SuperVisualMimic task, read
  from its play configuration here, thresholds included.

``_Deviation`` and the rules read an env. ``_Replay`` stands in for it: it holds
the recorded state of one step where they look for it. The anchor is the
pelvis, as in the SuperVisualMimic task; the port's own anchor is the torso.

The summary is the one ``evaluate_clips`` prints: a clip is ``crossed_all`` when
the robot crossed every obstacle its reference crosses, and the headline
``crossed_all_on_feet`` when it was also not ``lost`` at the end. The port's
reward is not SuperVisualMimic's, so there is no normalized return.

What the port's own termination rules said is kept apart: ``port_terminated``
counts the clips on which one of them fired, which is where the port's play
would have ended the episode.

``--check-against <dir>`` compares each clip's obstacles with those the same
code finds on SuperVisualMimic's own copy of the clip, ``<dir>/<name>.npz``.

Run in SuperVisualMimic's environment, which ``score.sh`` does:
  uv run python baselines/php/score_rollouts.py \
    --rollouts rollouts.npz --output-file score.json \
    --check-against data/php5/test
"""

# ruff: noqa: E402 -- the GPU is hidden before torch is imported.

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

# Scoring is arithmetic on recorded paths: it stays off the GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
from mjlab.tasks.registry import load_env_cfg

import supervisualmimic.tasks  # noqa: F401
from supervisualmimic.scripts.evaluate import RolloutConfig, _Deviation
from supervisualmimic.terrain.boxes import pad_boxes
from supervisualmimic.terrain.command import load_terrain_table
from supervisualmimic.terrain.crossing import Crossings, Obstacles, find_obstacles
from supervisualmimic.terrain.obstacles import BOX_POOL_SIZE

TASK = "SuperVisualMimic-G1"
DEVIATION_RULES = ("anchor_pos", "anchor_ori")
"""The terminations ``evaluate.make_env`` scores in place of enforcing."""
PORT_RULES = ("anchor_pos", "anchor_ori", "ee_body_pos")


class _Scene(dict):
  """The entities of ``_Replay`` by name, with the env origins."""

  env_origins: torch.Tensor


class _Replay:
  """Stands in for the env ``_Deviation`` and the termination rules read. The
  recorded positions are in the frame of the clip's boxes: the env origins are
  zero."""

  def __init__(self, num_envs: int) -> None:
    self.num_envs, self.device = num_envs, torch.device("cpu")
    gravity = torch.tensor([0.0, 0.0, -1.0]).repeat(num_envs, 1)
    robot = SimpleNamespace(data=SimpleNamespace(gravity_vec_w=gravity))
    self.scene = _Scene(robot=robot)
    self.scene.env_origins = torch.zeros(num_envs, 3)
    self.command = SimpleNamespace(time_steps=torch.zeros(num_envs, dtype=torch.long))
    self.command_manager = SimpleNamespace(get_term=lambda name: self.command)

  def show(self, robot: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]):
    """Hold one step: the robot's pelvis and the reference's, each as ``pos``,
    ``quat`` and ``lin_vel``, and the ``frame`` the reference is at."""
    command = self.command
    command.time_steps = reference["frame"]
    command.anchor_pos_w = reference["pos"]
    command.anchor_quat_w = reference["quat"]
    command.anchor_lin_vel_w = reference["lin_vel"]
    command.robot_anchor_pos_w = robot["pos"]
    command.robot_anchor_quat_w = robot["quat"]
    command.robot_anchor_lin_vel_w = robot["lin_vel"]


def our_boxes(boxes: np.ndarray, counts: np.ndarray) -> torch.Tensor:
  """The clips' boxes (C, K, 10), of which clip ``c`` has ``counts[c]``, padded
  as SuperVisualMimic pads them."""
  return torch.stack(
    [
      pad_boxes(torch.from_numpy(clip[:count]), BOX_POOL_SIZE)
      for clip, count in zip(boxes, counts.tolist(), strict=True)
    ]
  )


def spans(obstacles: Obstacles, clip: int) -> list[tuple[int, int]]:
  """The first and last frame of each obstacle of ``clip``."""
  count = int(obstacles.exists[clip].sum())
  first, last = obstacles.first[clip, :count], obstacles.last[clip, :count]
  return list(zip(first.tolist(), last.tolist(), strict=True))


def check_against(
  directory: Path,
  names: list[str],
  variant: int,
  gap: int,
  path: torch.Tensor,
  boxes: torch.Tensor,
  obstacles: Obstacles,
) -> dict:
  """Compare the port's clips with SuperVisualMimic's copies in ``directory``: the
  reference path, the boxes and the obstacles found on them."""
  files = [str(directory / f"{name}.npz") for name in names]
  missing = [file for file in files if not os.path.isfile(file)]
  if missing:
    raise FileNotFoundError(
      f"no SuperVisualMimic copy of {len(missing)} clips: {missing[:3]}"
    )
  table = load_terrain_table(files, BOX_POOL_SIZE, "cpu")[:, variant]
  roots = [np.load(file, allow_pickle=False)["root_pos_w"] for file in files]
  lengths = torch.tensor([len(root) for root in roots])
  ours = torch.zeros(len(files), int(lengths.max()), 2)
  for clip, root in enumerate(roots):
    ours[clip, : len(root)] = torch.from_numpy(root[:, :2])
    ours[clip, len(root) :] = ours[clip, len(root) - 1]
  found = find_obstacles(ours, lengths, table, gap)

  differ = []
  for clip, name in enumerate(names):
    if spans(found, clip) != spans(obstacles, clip):
      differ.append(
        {"clip": name, "ours": spans(found, clip), "port": spans(obstacles, clip)}
      )
  same_shape = ours.shape == path.shape
  result = {
    "directory": str(directory),
    "clips": len(names),
    "path_max_abs_difference": float((ours - path).abs().max()) if same_shape else None,
    "boxes_max_abs_difference": float((table - boxes).abs().max()),
    "obstacles_ours": int(found.exists.sum()),
    "obstacles_port": int(obstacles.exists.sum()),
    "clips_with_different_obstacles": differ,
  }
  print(f"\n  check against {directory}")
  print(f"  reference path, largest difference: {result['path_max_abs_difference']} m")
  print(f"  boxes, largest difference:          {result['boxes_max_abs_difference']}")
  print(
    f"  obstacles, ours / the port's:       {result['obstacles_ours']} / "
    f"{result['obstacles_port']}"
  )
  print(f"  clips whose obstacles differ:       {len(differ)}")
  for entry in differ:
    print(f"    {entry['clip']}: ours {entry['ours']}, the port's {entry['port']}")
  return result


def score(rollouts: Path, cfg: RolloutConfig, check_dir: Path | None) -> dict:
  data = np.load(rollouts, allow_pickle=False)
  header = json.loads(str(data["header"]))
  names = data["names"].tolist()
  num_clips = len(names)
  lengths = torch.from_numpy(data["lengths"])
  steps = torch.from_numpy(data["steps"])
  finished = torch.from_numpy(data["finished"])
  terminated = torch.from_numpy(data["terminated"])
  reference = {
    key: torch.from_numpy(data[f"reference_root_{key}"])
    for key in ("pos", "quat", "lin_vel")
  }
  robot = {
    key: torch.from_numpy(data[f"robot_root_{key}"])
    for key in ("pos", "quat", "lin_vel")
  }
  frames = torch.from_numpy(data["frame"])
  boxes = our_boxes(data["boxes"], data["box_counts"])

  env_cfg = load_env_cfg(TASK, play=True)
  rules = {name: env_cfg.terminations[name] for name in DEVIATION_RULES}
  gap = round(cfg.crossing.gap / header["step_dt"])
  path = reference["pos"][..., :2]
  obstacles = find_obstacles(path, lengths, boxes, gap)
  crossings = Crossings(obstacles, boxes, cfg.crossing.beyond)
  env = _Replay(num_clips)
  deviation = _Deviation(env, rules, cfg, crossings)  # type: ignore[arg-type]

  # What the port's rules said, and the crossings up to where they first did.
  port_fired = torch.stack(
    [torch.from_numpy(data[f"port_{name}"]) for name in PORT_RULES], dim=-1
  )
  recorded = torch.arange(frames.shape[1])[None] < steps[:, None]
  port_fired &= recorded[..., None]
  port_any = port_fired.any(dim=-1)
  port_step = torch.where(port_any.any(dim=1), port_any.int().argmax(dim=1), -1)
  before_port = Crossings(obstacles, boxes, cfg.crossing.beyond)

  clips = torch.arange(num_clips)
  for step in range(int(steps.max())):
    active = recorded[:, step]
    frame = frames[:, step].clamp(0, reference["pos"].shape[1] - 1)
    env.show(
      {key: value[:, step] for key, value in robot.items()},
      {
        "frame": frame,
        **{key: value[clips, frame] for key, value in reference.items()},
      },
    )
    deviation.update(active)
    # The rule that fires in a step ends it: the state before the step counts.
    before_port.update(
      robot["pos"][:, step, :2], active & ((port_step < 0) | (step <= port_step))
    )

  # A robot whose episode the simulator ended is not on its feet.
  lost = deviation.off | terminated | ~finished
  scores = {
    "failed": terminated | ~finished | ~deviation.completed,
    "steps": steps,
    "full_steps": lengths,
    "finished": finished,
    "strayed": deviation.strayed,
    "stray_share": deviation.stray_share,
    "on_course": deviation.on_course,
    "lost": lost,
    "distance": deviation.distance,
    "heading_error": deviation.heading_error,
    "velocity_error": deviation.velocity_error,
    "obstacles": crossings.count,
    "crossed": crossings.crossed,
    "port_terminated_step": port_step,
    "crossed_before_port_termination": before_port.crossed,
  }
  per_clip = {name: {} for name in names}
  for key, values in scores.items():
    for name, value in zip(names, values.tolist(), strict=True):
      per_clip[name][key] = value
  for clip, name in enumerate(names):
    fired = port_fired[clip, port_step[clip]] if port_step[clip] >= 0 else []
    per_clip[name]["port_rules"] = [
      rule for rule, on in zip(PORT_RULES, fired, strict=False) if on
    ]

  has_obstacles = scores["obstacles"] > 0
  crossed_all = has_obstacles & (scores["crossed"] == scores["obstacles"])
  port_crossed_all = has_obstacles & (before_port.crossed == scores["obstacles"])
  failed_ids = scores["failed"].nonzero().flatten().tolist()
  results = {
    **header,
    "scored_as": {
      "task": TASK,
      "anchor": "pelvis",
      "rules": {
        name: {
          "func": rule.func.__name__,
          "threshold": rule.params["threshold"],
        }
        for name, rule in rules.items()
      },
      "crossing_gap": cfg.crossing.gap,
      "crossing_beyond": cfg.crossing.beyond,
      "goal_radius": cfg.goal_radius,
      "course_radius": cfg.course_radius,
    },
    "num_clips": num_clips,
    "failed": len(failed_ids),
    "failed_clips": [names[i] for i in failed_ids],
    "strayed": int(scores["strayed"].sum()),
    "lost": int(lost.sum()),
    "unfinished": int((~finished).sum()),
    "median_distance": scores["distance"].median().item(),
    "median_heading_error": scores["heading_error"].median().item(),
    "median_velocity_error": scores["velocity_error"].median().item(),
    "mean_on_course": scores["on_course"].mean().item(),
    "clips_with_obstacles": int(has_obstacles.sum()),
    "crossed_all": int(crossed_all.sum()),
    "crossed_all_on_feet": int((crossed_all & ~lost).sum()),
    "port_terminated": int((port_step >= 0).sum()),
    "crossed_all_before_port_termination": int(port_crossed_all.sum()),
    "per_clip": per_clip,
  }

  print("\n" + "=" * 60)
  print(f"  policy:                    {header['policy']} ({header['checkpoint']})")
  print(f"  clips, terrain variant:    {header['dataset_dir']}, {header['variant']}")
  print(f"  clips:                     {num_clips}")
  print(f"  failed:                    {results['failed']}")
  print(f"  strayed from reference:    {results['strayed']}")
  print(f"  lost at the end:           {results['lost']}")
  print(f"  median final distance:     {results['median_distance']:.2f} m")
  print(f"  median heading error:      {results['median_heading_error']:.3f} rad")
  print(f"  median velocity error:     {results['median_velocity_error']:.3f} m/s")
  print(f"  mean share on course:      {results['mean_on_course']:.3f}")
  print(f"  clips with obstacles:      {results['clips_with_obstacles']}")
  print(f"  crossed them all:          {results['crossed_all']}")
  print(f"  and on its feet at the end: {results['crossed_all_on_feet']}")
  print(f"  ended by the port's rules: {results['port_terminated']}")
  print(
    f"  crossed them all before that: {results['crossed_all_before_port_termination']}"
  )
  print("=" * 60)
  print("  obstacles crossed lost strayed port_step distance  clip")
  for name in names:
    clip = per_clip[name]
    print(
      f"  {clip['obstacles']:9d} {clip['crossed']:7d} {clip['lost']!s:>5}"
      f" {clip['strayed']!s:>7} {clip['port_terminated_step']:9d}"
      f" {clip['distance']:8.2f}  {name[:70]}"
    )

  if check_dir is not None:
    results["check"] = check_against(
      check_dir, names, header["variant"], gap, path, boxes, obstacles
    )
  return results


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--rollouts", type=Path, required=True)
  parser.add_argument("--output-file", type=Path, help="JSON of the results")
  parser.add_argument("--check-against", type=Path, help="SuperVisualMimic's clips")
  args = parser.parse_args()
  check_dir = args.check_against.expanduser() if args.check_against else None
  # The defaults of evaluate.py: its radii and its crossing rule.
  results = score(args.rollouts.expanduser(), RolloutConfig(), check_dir)
  if args.output_file:
    output = args.output_file.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
    print(f"[INFO] Results saved to {output}")


if __name__ == "__main__":
  main()
