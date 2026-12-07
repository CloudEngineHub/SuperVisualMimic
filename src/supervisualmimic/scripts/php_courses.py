"""Generate courses of several obstacles, or more locomotion clips, with PHP's
motion matching.

PHP's released bundles cross one obstacle per clip. Its motion matching composes
longer motions from the same skills: a scenario is a list of steps (stand, walk
or run a leg, trigger a skill), and every skill brings its boxes. A course here
is a random chain of obstacles, each approached over a straight and a turning
leg and crossed as in PHP's own scenario of that obstacle. By default they are
the four of the released bundles (a step or a 76 cm climb, at a walk or a run);
``--obstacles all`` adds the ones PHP has scenarios but no bundles for: climbs
of 58 and 94 cm, rolls off 78, 90 and 134 cm, a hurdle, three vaults and a jump
over a gap.

PHP's locomotion scenario draws its clips from one seeded sequence, of which the
released bundle holds the first 100. ``--kind locomotion`` generates the clips
that follow them, which no released clip repeats.

Three options make courses unlike the default ones, for testing a policy on
arrangements it was not trained on: ``--lengths`` (obstacles per course),
``--approach`` (seconds of the straight leg before an obstacle, 1.0 by default)
and ``--avoid-pairs-in <directory of course clips>``, which draws only chains in
which no obstacle follows the one it follows in any of those clips.

This script imports PHP's ``motion_matching`` package and nothing of SuperVisualMimic:
run it with the Python of PHP's motion-matching environment, from the directory
that is to receive ``motion_matching_results/<name>/``. The pairs it writes are
converted by ``php_to_npz.py``.

Example:
  cd ~/data/php_mm && PHP_MOTION_DATABASE_DIR=~/data/php_databases \
    <php>/motion_matching/.venv/bin/python <supervisualmimic>/scripts/php_courses.py \
    --count 160
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tyro

_STAND, _FORWARD, _RUN_FORWARD = 0, 1, 6
"""PHP's direction commands for standing, walking and running straight."""
_WALK_TURNS = {"forward": (1, 0.0), "left_45": (2, 45.0), "right_45": (4, -45.0)}
_WALK_SHARP_TURNS = {"left_90": (3, 90.0), "right_90": (5, -90.0)}
_RUN_TURNS = {
  "run_forward": (6, 0.0),
  "run_left_45": (7, 45.0),
  "run_right_45": (9, -45.0),
}
_RUN_SHARP_TURNS = {"run_left_90": (8, 90.0), "run_right_90": (10, -90.0)}
"""Command index and turn rate in degrees per second of each turning leg."""
_WALKING_SPEED, _RUNNING_SPEED = 0.8, 2.2
_TURN_DURATIONS = (0.6, 0.9, 1.2, 1.5)
"""Seconds a turning leg can last, as in PHP's scenarios."""


@dataclass(frozen=True)
class Obstacle:
  """One kind of obstacle and how PHP's scenarios cross it."""

  runs: bool
  """Whether it is approached and crossed at a run."""
  platforms: tuple[float, ...]
  """Seconds the robot can spend on top; 0 crosses it in one skill, where the
  obstacle has such a skill."""


OBSTACLES = {
  "lowstep": Obstacle(runs=False, platforms=(0.0, 0.5, 1.0)),
  "highstep": Obstacle(runs=True, platforms=(0.0, 0.5, 1.0)),
  "lowclimb": Obstacle(runs=False, platforms=(0.7, 1.2)),
  "highclimb": Obstacle(runs=True, platforms=(0.0, 0.8)),
  "lowclimb58": Obstacle(runs=False, platforms=(0.0, 1.2)),
  "highclimb58": Obstacle(runs=True, platforms=(0.1, 1.0)),
  "lowclimb94": Obstacle(runs=False, platforms=(0.5,)),
  "highclimb94": Obstacle(runs=True, platforms=(0.0,)),
  "lowroll78": Obstacle(runs=False, platforms=(1.0,)),
  "lowroll90": Obstacle(runs=False, platforms=(0.4, 1.0, 1.5)),
  "highroll134": Obstacle(runs=True, platforms=(1.0, 1.5)),
  "hurdle": Obstacle(runs=True, platforms=(0.0,)),
  "dashvault": Obstacle(runs=True, platforms=(0.0,)),
  "speedvault": Obstacle(runs=True, platforms=(0.0,)),
  "catvault": Obstacle(runs=True, platforms=(0.0,)),
  "jump35": Obstacle(runs=True, platforms=(0.0,)),
}
RELEASED = ("highclimb", "highstep", "lowclimb", "lowstep")
"""The obstacles of PHP's released bundles."""
_VAULTS = {
  "hurdle": "hurdle",
  "dashvault": "dash_vault",
  "speedvault": "speed_vault",
  "catvault": "cat_vault",
}
"""The obstacles crossed in one skill at a run, and that skill."""
_BACKWARD = 11
"""The command PHP gives through a roll off a box at a walk."""


def _leg(speed: float, command: int, duration: float, angle: float = 0.0) -> dict:
  return {
    "type": "locomotion",
    "speed": speed,
    "angle": angle,
    "duration": duration,
    "vel_cmd_idx": command,
  }


def _stand(duration: float) -> dict:
  return {
    "type": "segment",
    "speed": 0.0,
    "angle": 0.0,
    "duration": duration,
    "vel_cmd_idx": _STAND,
  }


def _pause(duration: float, command: int) -> dict:
  """Standing still under a command that is not the one to stand."""
  return _stand(duration) | {"vel_cmd_idx": command}


def _skill(name: str, command: int) -> dict:
  return {"type": "skill", "skill_name": name, "vel_cmd_idx": command}


def crossing(kind: str, platform: float, turn_command: int) -> list[dict]:
  """The steps that cross one obstacle, as in PHP's scenario of that obstacle.
  ``turn_command`` is the command of the leg that led up to it."""
  walk, run = _WALKING_SPEED, _RUNNING_SPEED
  if kind == "lowstep":
    if platform == 0.0:
      return [_skill("step", _FORWARD)]
    return [
      _skill("step_up", _FORWARD),
      _leg(walk, _FORWARD, platform),
      _skill("step_down", _FORWARD),
    ]
  if kind == "highstep":
    if platform == 0.0:
      return [_skill("step_high_speed", _RUN_FORWARD)]
    return [
      _skill("step_high_speed_up", _RUN_FORWARD),
      _leg(run + 0.3, _RUN_FORWARD, 0.5),
      _leg(run, _RUN_FORWARD, platform),
      _skill("step_high_speed_down", _RUN_FORWARD),
    ]
  if kind == "lowclimb":
    return [
      _leg(0.0, turn_command, 0.4),
      _skill("climb_76_up", _FORWARD),
      _leg(walk, _FORWARD, platform),
      _skill("climb_76_down", _FORWARD),
    ]
  if kind == "highclimb":
    on_top = [_leg(1.5, _RUN_FORWARD, 0.3)]
    if platform > 0.0:
      on_top += [_leg(run, _RUN_FORWARD, platform), _leg(0.5, _RUN_FORWARD, 0.8)]
      slow = 0.5
    else:
      slow = 0.8
    return [
      _skill("climb_76_high_speed_up", _RUN_FORWARD),
      *on_top,
      _leg(0.2, _RUN_FORWARD, slow),
      _skill("climb_76_high_speed_down", _RUN_FORWARD),
    ]
  if kind in ("lowclimb58", "highclimb58"):
    speed, command = (run, _RUN_FORWARD) if kind == "highclimb58" else (walk, _FORWARD)
    on_top = [_leg(speed, command, platform)] if platform > 0.0 else []
    return [_skill("climb_58_up", command), *on_top, _skill("climb_58_down", command)]
  if kind == "lowclimb94":
    return [
      _skill("climb_94_up", _FORWARD),
      _leg(walk, _FORWARD, platform),
      _skill("climb_94_down", _FORWARD),
    ]
  if kind == "highclimb94":
    return [
      _skill("climb_94_high_speed_up", _RUN_FORWARD),
      _leg(0.5, _RUN_FORWARD, 0.8),
      _skill("climb_94_high_speed_down", _RUN_FORWARD),
    ]
  if kind in ("lowroll78", "lowroll90"):
    up, roll = (
      ("climb_76_up", "roll_78") if kind == "lowroll78" else ("climb_94_up", "roll_90")
    )
    return [
      _skill(up, _FORWARD),
      _leg(walk, _FORWARD, platform),
      _pause(0.8, _FORWARD),
      _skill(roll, _BACKWARD),
    ]
  if kind == "highroll134":
    return [
      _skill("climb_134_up", _RUN_FORWARD),
      _leg(walk, _RUN_FORWARD, platform),
      _pause(0.5, _RUN_FORWARD),
      _skill("roll_136", _RUN_FORWARD),
    ]
  if kind in _VAULTS:
    return [_skill(_VAULTS[kind], _RUN_FORWARD)]
  if kind == "jump35":
    return [
      _skill("step_high_speed_up", _RUN_FORWARD),
      _leg(run, _RUN_FORWARD, 1.2),
      _skill("jump_35", _RUN_FORWARD),
      _skill("jump_35", _RUN_FORWARD),
      _leg(run, _RUN_FORWARD, 0.8),
      _skill("step_high_speed_down", _RUN_FORWARD),
    ]
  raise ValueError(f"unknown obstacle {kind!r}")


def course(
  kinds: list[str], rng: np.random.Generator, approach: tuple[float, ...] = (1.0,)
) -> list[dict]:
  """The steps of a course over ``kinds`` in turn. Only the first obstacle is
  approached over a sharp turn: a later one could lead back into the last. The
  straight leg before an obstacle lasts one of ``approach`` seconds."""
  steps = [_stand(1.0)]
  for index, kind in enumerate(kinds):
    obstacle = OBSTACLES[kind]
    turns = dict(_RUN_TURNS if obstacle.runs else _WALK_TURNS)
    if index == 0:
      turns |= _RUN_SHARP_TURNS if obstacle.runs else _WALK_SHARP_TURNS
    command, rate = turns[str(rng.choice(sorted(turns)))]
    duration = float(rng.choice(_TURN_DURATIONS))
    # One length draws nothing, so the default courses stay what they were.
    straight_for = approach[0] if len(approach) == 1 else float(rng.choice(approach))
    speed = _RUNNING_SPEED if obstacle.runs else _WALKING_SPEED
    straight = _RUN_FORWARD if obstacle.runs else _FORWARD
    steps += [
      _leg(speed, straight, straight_for),
      _leg(speed, command, duration, angle=rate * duration),
      *crossing(kind, float(rng.choice(obstacle.platforms)), command),
    ]
  last = OBSTACLES[kinds[-1]]
  steps += [
    _leg(
      _RUNNING_SPEED if last.runs else _WALKING_SPEED,
      _RUN_FORWARD if last.runs else _FORWARD,
      float(rng.uniform(1.0, 1.5)),
    ),
    _stand(2.5),
  ]
  return steps


def seen_pairs(directory: str) -> set[tuple[str, str]]:
  """The ordered pairs of neighbouring obstacles in the course clips of
  ``directory``, read from their names (``course__<index>_<kind>-<kind>...``)."""
  pairs: set[tuple[str, str]] = set()
  for path in Path(directory).expanduser().glob("course__*.npz"):
    kinds = path.stem.split("_", 3)[-1].split("-")
    pairs.update(zip(kinds[:-1], kinds[1:], strict=True))
  if not pairs:
    raise ValueError(f"no course clips in {directory}")
  return pairs


def _unseen_chain(
  rng: np.random.Generator,
  obstacles: tuple[str, ...],
  length: int,
  seen: set[tuple[str, str]],
) -> list[str]:
  """``length`` of ``obstacles`` in a row, no neighbours of which are in ``seen``."""
  names = sorted(obstacles)
  for _ in range(10_000):
    kinds = [str(rng.choice(names))]
    while len(kinds) < length:
      options = [k for k in names if (kinds[-1], k) not in seen]
      if not options:
        break
      kinds.append(str(rng.choice(options)))
    if len(kinds) == length:
      return kinds
  raise ValueError(f"no chain of {length} obstacles avoids the seen pairs")


def courses(
  count: int,
  seed: int,
  obstacles: tuple[str, ...] = RELEASED,
  lengths: tuple[int, ...] = (2, 3),
  approach: tuple[float, ...] = (1.0,),
  seen: set[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
  """``count`` courses of ``obstacles`` as scenario configs for PHP's generator,
  with each of ``lengths`` obstacles in turn (two or three by default). With
  ``seen``, no two neighbouring obstacles of a course are a pair in it."""
  rng = np.random.default_rng(seed)
  configs = []
  for index in range(count):
    length = lengths[index % len(lengths)]
    if seen is None:
      kinds = [str(k) for k in rng.choice(sorted(obstacles), size=length)]
    else:
      kinds = _unseen_chain(rng, obstacles, length, seen)
    name = f"{index:03d}_{'-'.join(kinds)}"
    configs.append({"name": name, "steps": course(kinds, rng, approach)})
  return configs


def main(
  kind: Literal["courses", "locomotion"] = "courses",
  count: int = 160,
  seed: int = 0,
  obstacles: Literal["released", "all"] = "released",
  first: int = 100,
  name: str | None = None,
  jobs: int = 0,
  force: bool = False,
  lengths: tuple[int, ...] = (2, 3),
  approach: tuple[float, ...] = (1.0,),
  avoid_pairs_in: str | None = None,
) -> None:
  """Generate ``count`` clips into ``motion_matching_results/<name>/`` of the
  current directory (``name`` defaults to ``kind``), on ``jobs`` processes (0:
  one per CPU). Courses are drawn with ``seed`` from the ``obstacles`` of the
  released bundles or from all of them; locomotion clips are those from index
  ``first`` of PHP's sequence. ``lengths``, ``approach`` and ``avoid_pairs_in``
  change the courses as the module's text describes."""
  # PHP's package lives in its own environment, apart from SuperVisualMimic's.
  import motion_matching.scenarios as scenarios
  from motion_matching.run import run_generation

  def configs() -> tuple[list[dict[str, Any]], float]:
    if kind == "courses":
      chosen = RELEASED if obstacles == "released" else tuple(OBSTACLES)
      seen = seen_pairs(avoid_pairs_in) if avoid_pairs_in else None
      return courses(count, seed, chosen, lengths, approach, seen), 1.0
    clips, speed_up = scenarios.random_locomotion(num_configs=first + count)
    return clips[first:], speed_up

  name = name or kind
  setattr(scenarios, name, configs)
  run_generation(argparse.Namespace(scenario=name, force=force, jobs=jobs))


if __name__ == "__main__":
  tyro.cli(main)
