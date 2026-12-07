"""Measure a world model's open-loop prediction error against the simulator.

Rolls the trained policy out in simulation under the training randomization,
then replays the recorded actions through the world model from recorded states
and compares the result ``horizon`` steps later. On box terrain the windows are
split by what touches a box during them (a hand, knee or other non-foot part;
only the feet; nothing), to show how much harder obstacle contact is to predict
than motion over open ground.

  svm wm-diagnostics --checkpoint-dir logs/SuperVisualMimic-G1/<run> \
    --output-file wm.json

The clips default as in ``svm eval``: the held-out part of ``--clips``.
``--blind-terrain True`` hides the boxes from the model.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.torch import configure_torch_backends

import supervisualmimic.tasks  # noqa: F401
from supervisualmimic.recipes import DEFAULT_CLIPS
from supervisualmimic.runners.run_config import check_representation_matches
from supervisualmimic.runners.runner import build_actor, build_world_model
from supervisualmimic.scripts.common import (
  CheckpointConfig,
  expand_motion_file,
  parse_checkpoint_config,
)
from supervisualmimic.tasks.task_spec import (
  TaskSpec,
  build_actor_obs_td,
  make_sensor_feed,
)
from supervisualmimic.terrain.boxes import padding_boxes

_FOOT_BODY = "ankle_roll"
"""Substring of the names of the bodies that carry the foot collision geoms."""


@dataclass
class DiagnosticsConfig(CheckpointConfig):
  motion_file: str | None = None
  """Clips to roll out on: a path, a glob or a comma list. Without it, the
  held-out part of ``clips``."""
  clips: str = DEFAULT_CLIPS
  """A clip set in ``data/``."""
  num_envs: int = 1024
  steps: int = 300
  """Simulation steps recorded per env."""
  horizons: tuple[int, ...] = (1, 8, 32)
  """World-model rollout lengths, in control steps."""
  stride: int = 4
  """Steps between consecutive window starts."""
  interface: Literal["auto", "motion", "vision"] = "auto"
  """Which of the actor's encoders drives the rollout: the states the vision
  policy visits are further from the reference than the tracker's. ``auto`` is
  ``vision`` for a policy that has it."""
  blind_terrain: bool = False
  """Predict as if every clip ran over open ground, to show how much of the
  prediction rests on the terrain features."""
  device: str | None = None
  output_file: str | None = None


def _record(
  env, actor, wm, steps: int, noise: float, vision: TaskSpec | None = None
) -> dict[str, torch.Tensor]:
  """Roll the policy out and stack, time-major, the state and action of every
  step with whether the episode ended on it. With the ``vision`` task its
  interface drives instead of the tracker."""
  base_env = env.unwrapped
  representation = wm.representation
  proprio = representation.actor_obs_mode == "proprio"
  command = base_env.command_manager.get_term("motion")
  log: dict[str, list[torch.Tensor]] = {
    k: [] for k in ("state", "action", "done", "terrain_id")
  }

  obs, _ = env.reset()
  sim_ctx = wm.sim_context.read(base_env)
  history: torch.Tensor | None = None
  feed = make_sensor_feed([vision]) if vision is not None else None
  restarted: torch.Tensor | None = None
  for _ in range(steps):
    state = obs["full_state"]
    rep_state = representation.represent(state)
    sensor = representation.compute_actor_sensor(
      rep_state, sim_ctx, sim_actor_obs=obs["actor"] if proprio else None, noisy=proprio
    )
    if history is None:
      history = sensor.unsqueeze(1).repeat(1, actor.history_length, 1)
    else:
      history = torch.cat([history[:, 1:], sensor.unsqueeze(1)], dim=1)
    if vision is None:
      goal = {"motion": representation.extract_actor_goal(obs["goal"])}
    else:
      assert feed is not None and vision.sense_goal is not None
      feed.advance(
        representation.extract_aux_state(state),
        representation.joint_pos(rep_state),
        restarted,
      )
      seen_aux, seen_joints, episode_noise = feed.read()
      goal = {
        "vision": vision.sense_goal(
          command.time_steps,
          seen_aux,
          seen_joints,
          command.terrain_ids,
          episode_noise,
        )
      }
    action = actor(build_actor_obs_td(goal, history))
    action = action + noise * torch.randn_like(action)

    log["state"].append(state.clone())
    log["action"].append(action.clone())
    if wm.terrain is not None:
      log["terrain_id"].append(command.terrain_ids.clone())
    obs, _, dones, _ = env.step(action)
    restarted = dones.bool()
    log["done"].append(dones.bool().clone())
    # An env that reset starts a fresh history from its first new frame.
    fresh = obs["actor"] if proprio else representation.represent(obs["full_state"])
    history = torch.where(
      dones.bool()[:, None, None], fresh.unsqueeze(1).expand_as(history), history
    )
  record = {k: torch.stack(v) for k, v in log.items() if v}
  record["sim_ctx"] = sim_ctx
  return record


def _quat_angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  return 2.0 * torch.acos((a * b).sum(-1).abs().clamp(max=1.0))


def diagnose(task_id: str, cfg: DiagnosticsConfig) -> dict:
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  runner_cfg = cfg.runner
  check_representation_matches(task_id, runner_cfg.representation)

  env_cfg = load_env_cfg(task_id)
  command_cfg = env_cfg.commands["motion"]
  assert isinstance(command_cfg, MotionCommandCfg)
  assert cfg.motion_file is not None and cfg.checkpoint_dir is not None
  command_cfg.motion_file = expand_motion_file(cfg.motion_file)
  command_cfg.sampling_mode = "uniform"
  env_cfg.scene.num_envs = cfg.num_envs
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))

  model_dir = Path(os.path.expanduser(cfg.checkpoint_dir))
  wm = build_world_model(runner_cfg, env, device)
  wm.load_bundle(torch.load(model_dir / "world_model.pt", map_location=device))
  wm.dynamics.eval()
  actor = build_actor(runner_cfg, wm, device, env=env)
  actor.set_slot_mix({cfg.interface: 1.0})
  actor.load_state_dict(torch.load(model_dir / "actor.pt", map_location=device))
  actor.eval()
  # ``terrain`` is what the model reads; ``probe`` says which parts touch a box.
  representation, terrain, probe = wm.representation, wm.terrain, wm.probe
  vision = None
  if cfg.interface == "vision":
    vision = next(ts for ts in actor.task_specs if ts.name == "vision")

  with torch.inference_mode():
    record = _record(env, actor, wm, cfg.steps, runner_cfg.policy.noise, vision)
    env.close()
    state, action, done = record["state"], record["action"], record["done"]
    rep_state = representation.represent(state)
    aux_state = representation.extract_aux_state(state)
    sim_ctx = record["sim_ctx"]

    # Per step: does a foot, or any other part of the robot, touch a box?
    feet_on_box = torch.zeros_like(done)
    body_on_box = torch.zeros_like(done)
    if terrain is not None:
      assert probe is not None
      terrain_ids = record["terrain_id"]
      foot = torch.tensor([_FOOT_BODY in b for b in probe.point_bodies], device=device)
      for t in range(cfg.steps):
        touching = probe.touching(
          aux_state[t], representation.joint_pos(rep_state[t]), terrain_ids[t]
        )
        feet_on_box[t] = touching[:, foot].any(-1)
        body_on_box[t] = touching[:, ~foot].any(-1)
      if cfg.blind_terrain:
        # One terrain without boxes, shared by every env.
        terrain.table = padding_boxes(terrain.table.shape[1], device).unsqueeze(0)
        terrain_ids = torch.zeros_like(terrain_ids)

    results: dict[str, dict] = {}
    for horizon in cfg.horizons:
      errors: dict[str, list[torch.Tensor]] = {
        k: []
        for k in ("root_pos", "root_ori", "joint_pos", "joint_vel", "feet", "body")
      }
      for start in range(0, cfg.steps - horizon, cfg.stride):
        # A window is usable when no episode ends before its last state.
        valid = ~done[start : start + horizon].any(0)
        rep, aux = rep_state[start], aux_state[start]
        for k in range(horizon):
          if terrain is None:
            aux, rep = wm.dynamics(rep, action[start + k], aux, sim_ctx)
          else:
            feat = terrain(aux, representation.joint_pos(rep), terrain_ids[start])
            aux, rep = wm.dynamics(rep, action[start + k], aux, sim_ctx, feat)
        true_rep, true_aux = rep_state[start + horizon], aux_state[start + horizon]
        joints = representation.joint_state(rep) - representation.joint_state(true_rep)
        n = joints.shape[-1] // 2
        errors["root_pos"].append((aux[:, :3] - true_aux[:, :3]).norm(dim=-1)[valid])
        errors["root_ori"].append(_quat_angle(aux[:, 3:7], true_aux[:, 3:7])[valid])
        errors["joint_pos"].append(joints[:, :n].pow(2).mean(-1).sqrt()[valid])
        errors["joint_vel"].append(joints[:, n:].pow(2).mean(-1).sqrt()[valid])
        window = slice(start, start + horizon)
        errors["feet"].append(feet_on_box[window].any(0)[valid])
        errors["body"].append(body_on_box[window].any(0)[valid])
      merged = {k: torch.cat(v) for k, v in errors.items()}
      feet, body = merged.pop("feet"), merged.pop("body")
      groups = {"all": torch.ones_like(feet)}
      if terrain is not None:
        groups.update(
          {
            "hand/knee on box": body,
            "feet on box only": feet & ~body,
            "open ground": ~feet & ~body,
          }
        )
      results[str(horizon)] = {
        name: {
          "windows": int(mask.sum()),
          **{k: v[mask].mean().item() for k, v in merged.items()},
        }
        for name, mask in groups.items()
      }

  print(
    "\n  horizon (steps)    windows   root pos [m]  root ori [rad]  "
    "joint pos [rad]  joint vel [rad/s]"
  )
  for horizon, groups in results.items():
    for name, row in groups.items():
      print(
        f"  {horizon:>3} {name:<17} {row['windows']:>8}   {row['root_pos']:>10.4f}  "
        f"{row['root_ori']:>12.4f}  {row['joint_pos']:>13.4f}  {row['joint_vel']:>15.3f}"
      )
  if cfg.output_file:
    output_path = Path(os.path.expanduser(cfg.output_file))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2))
    print(f"[INFO] Results saved to {output_path}")
  return results


def main(argv: list[str] | None = None) -> None:
  task, cfg = parse_checkpoint_config(DiagnosticsConfig, argv, __doc__)
  diagnose(task, cfg)


if __name__ == "__main__":
  main()
