"""Play a parkour_mjlab PHP student on every clip of a directory and record it.

Runs in the port's own environment (its ``.venv``) on the port's own student
task, ``Unitree-G1-PHP-Student`` in its play configuration, the one
``scripts/play_php.py`` builds: the observation groups, the depth image with
its lag of 3 to 4 control steps, the action clipping and the checkpoint loading
are the port's. Each clip plays once from its first frame for its full length,
one env per clip, on one terrain variant.

Nothing is scored here. What SuperVisualMimic's scoring needs is saved per control
step and ``score_rollouts.py`` scores it with SuperVisualMimic's own code, in
SuperVisualMimic's environment. Per step and clip, taken before the action as
``evaluate.py`` does: the pose and velocity of the robot's pelvis in the frame
of the clip's boxes, and the frame of the clip the command is at. Per clip: the
reference's pelvis over all its frames, the boxes of the terrain variant, and
whether the episode reached the clip's end.

As in ``evaluate.py`` for a policy that does not see the reference, an episode
runs to the end of its clip whatever happens. The port would end it when the
robot leaves the reference (``anchor_pos``, ``anchor_ori``, ``ee_body_pos`` of
its student task). Those rules still run at their place in the env step, and
what they say is saved per step, but they end nothing.

``--policy reference`` plays no policy: the robot is put on the reference at
every step. It checks the recording and the scoring, and needs no checkpoint.

Run with the port's interpreter, which ``score.sh`` does:
  external/parkour_mjlab/.venv/bin/python baselines/php/rollout_student.py \
    --run-dir external/parkour_mjlab/logs/rsl_rl/g1_php_student/<run> \
    --dataset-dir data/php_bundles_split/test --variant 8 \
    --output rollouts.npz
"""

# ruff: noqa: E402 -- the port's checkout has to be importable before its tasks.

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path


def _home() -> Path:
  """Where ``data/`` and ``external/`` are: the repository, or ``SVM_HOME``."""
  override = os.environ.get("SVM_HOME")
  return (
    Path(override).expanduser() if override else Path(__file__).resolve().parents[2]
  )


PORT_ROOT = Path(
  os.environ.get("PARKOUR_MJLAB_ROOT", _home() / "external" / "parkour_mjlab")
).resolve()
sys.path.insert(0, str(PORT_ROOT))
os.environ["PHP_ONLY"] = "1"
# The student's runner config logs to W&B by default; nothing here uploads.
os.environ["WANDB_MODE"] = "disabled"
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import yaml

TASK = "Unitree-G1-PHP-Student"
WATCHED = ("anchor_pos", "anchor_ori", "ee_body_pos")
"""The port's terminations that are recorded in place of ending an episode."""


class Watched:
  """A termination rule that is evaluated where the env evaluates it, keeps
  what it said and ends nothing."""

  def __init__(self, func) -> None:
    self._func = func
    self.fired: torch.Tensor | None = None

  def __call__(self, env, **params) -> torch.Tensor:
    self.fired = self._func(env, **params)
    return torch.zeros_like(self.fired)


def our_clip_name(path: Path) -> str:
  """The name SuperVisualMimic gives the clip of a bundle motion file
  (``php_to_npz.py``): ``php-motions-low-step-v1/a_motion.npz`` is
  ``low_step__a``."""
  folder = path.parent.name.removeprefix("php-").removeprefix("motions-")
  prefix = folder.removesuffix("-v1").replace("-", "_")
  return f"{prefix}__{path.name.removesuffix('_motion.npz')}"


def latest_checkpoint(run_dir: Path) -> Path:
  models = sorted(run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
  if not models:
    raise FileNotFoundError(f"no model_*.pt in {run_dir}")
  return models[-1]


def saved_env_cfg(run_dir: Path | None) -> dict:
  """The env config a run was trained with, as plain data, or {}."""
  if run_dir is None or not (run_dir / "params" / "env.yaml").is_file():
    return {}
  # BaseLoader reads Python tags as plain data: nothing in the file runs.
  text = (run_dir / "params" / "env.yaml").read_text()
  return yaml.load(text, Loader=yaml.BaseLoader)


def port_commit() -> str:
  result = subprocess.run(
    ["git", "-C", str(PORT_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
  )
  return result.stdout.strip()


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--policy", choices=("student", "reference"), default="student")
  parser.add_argument("--run-dir", type=Path, help="port run directory of the student")
  parser.add_argument("--checkpoint", help="file in the run directory; default latest")
  parser.add_argument("--dataset-dir", type=Path, required=True)
  parser.add_argument("--variant", type=int, default=8, help="terrain variant")
  parser.add_argument("--output", type=Path, required=True, help=".npz of rollouts")
  parser.add_argument("--max-envs", type=int, default=64, help="clips played at once")
  parser.add_argument(
    "--ccd-iterations",
    type=int,
    help="collision setting; default: the run's own, else the task's",
  )
  parser.add_argument(
    "--depth-noise",
    action="store_true",
    help="corrupt the depth image as in training; the play configuration does not",
  )
  parser.add_argument(
    "--foot-friction",
    type=float,
    help="friction of the feet in every env, set by the port's training event; "
    "default: the play configuration, which leaves the robot model's",
  )
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--device", default=None)
  args = parser.parse_args()
  if args.policy == "student" and args.run_dir is None:
    parser.error("--policy student needs --run-dir")
  return args


def main() -> None:
  args = parse_args()
  started = time.time()

  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from mjlab.utils.torch import configure_torch_backends

  configure_torch_backends()
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  torch.manual_seed(args.seed)

  run_dir = args.run_dir.expanduser().resolve() if args.run_dir else None
  trained = saved_env_cfg(run_dir)

  # The env, as scripts/play_php.py configures it.
  env_cfg = load_env_cfg(TASK, play=True)
  env_cfg.seed = args.seed
  motion_cfg = env_cfg.commands["motion"]
  motion_cfg.dataset_dir = str(args.dataset_dir.expanduser().resolve())
  motion_cfg.fixed_motion_id = None
  motion_cfg.fixed_variant_id = args.variant
  motion_cfg.bind_scene_entities(env_cfg.scene)
  paths = motion_cfg.get_motion_paths()
  num_clips = len(paths)
  num_envs = min(num_clips, args.max_envs)
  env_cfg.scene.num_envs = num_envs

  ccd = args.ccd_iterations
  if ccd is None and trained:
    ccd = int(trained["sim"]["mujoco"]["ccd_iterations"])
  if ccd is not None:
    env_cfg.sim.mujoco.ccd_iterations = ccd
  depth_params = env_cfg.observations["student_depth"].terms["depth"].params
  depth_params["corrupt"] = args.depth_noise
  if args.foot_friction is not None:
    # The play configuration drops the training events; this is one of them.
    friction = load_env_cfg(TASK).events["foot_friction"]
    friction.params["ranges"] = (args.foot_friction, args.foot_friction)
    env_cfg.events["foot_friction"] = friction

  # An episode runs to the end of its clip: the rules that would end it earlier
  # are watched, and the time limit is out of the way of the longest clip.
  for name in WATCHED:
    term = env_cfg.terminations[name]
    term.func = Watched(term.func)
  frames = [int(np.load(p, allow_pickle=False)["joint_pos"].shape[0]) for p in paths]
  step_dt = env_cfg.decimation * env_cfg.sim.mujoco.timestep
  env_cfg.episode_length_s = max(env_cfg.episode_length_s, max(frames) * step_dt + 10.0)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  agent_cfg = load_rl_cfg(TASK)
  agent_cfg.logger = "tensorboard"
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  # The termination manager works on its own copy of the terms.
  watched = {name: env.termination_manager.get_term_cfg(name).func for name in WATCHED}
  assert all(isinstance(rule, Watched) for rule in watched.values())
  command = env.command_manager.get_term("motion")
  motion, robot = command.motion, command.robot
  origins = env.scene.env_origins
  assert command.cfg.body_names[0] == "pelvis" and len(motion.paths) == num_clips
  assert motion.motion_lengths.tolist() == frames
  pelvis = robot.body_names.index("pelvis")
  feet = robot.find_geoms(r"^(left|right)_foot[1-7]_collision$")[0]
  foot_friction = env.sim.model.geom_friction[:, robot.indexing.geom_ids[feet], 0]

  checkpoint = None
  if args.policy == "student":
    assert run_dir is not None
    checkpoint = run_dir / args.checkpoint if args.checkpoint else None
    checkpoint = checkpoint or latest_checkpoint(run_dir)
    runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
    runner.load(
      str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device
    )
    policy = runner.get_inference_policy(device=device)
  else:

    def policy(obs):
      del obs
      return torch.zeros(num_envs, wrapped.num_actions, device=device)

  def place_on_reference() -> None:
    """Put every robot on the frame of its clip that its command is at."""
    root = torch.cat(
      [
        command.body_pos_w[:, 0],
        command.body_quat_w[:, 0],
        command.body_lin_vel_w[:, 0],
        command.body_ang_vel_w[:, 0],
      ],
      dim=-1,
    )
    robot.write_joint_state_to_sim(command.joint_pos, command.joint_vel)
    robot.write_root_state_to_sim(root)
    env.sim.forward()

  longest = max(frames)
  per_step = {
    "robot_root_pos": np.zeros((num_clips, longest, 3), np.float32),
    "robot_root_quat": np.zeros((num_clips, longest, 4), np.float32),
    "robot_root_lin_vel": np.zeros((num_clips, longest, 3), np.float32),
    "frame": np.zeros((num_clips, longest), np.int64),
    **{f"port_{name}": np.zeros((num_clips, longest), bool) for name in WATCHED},
  }
  per_clip = {
    "steps": np.zeros(num_clips, np.int64),
    "finished": np.zeros(num_clips, bool),
    "terminated": np.zeros(num_clips, bool),
  }

  print(f"[INFO] {args.policy} on {num_clips} clips, {num_envs} at a time, {device}")
  rollout_started = time.time()
  with torch.no_grad():
    for lo in range(0, num_clips, num_envs):
      count = min(num_envs, num_clips - lo)
      # A short last chunk replays its first clip in the spare envs, unrecorded.
      clips = torch.arange(lo, lo + num_envs, device=device)
      clips[count:] = lo
      # The play configuration starts env i on the clip this holds for it.
      command._next_motion_ids[:] = clips
      obs, _ = wrapped.reset()
      starts = motion.motion_start_idx[clips]
      assert torch.equal(command.motion_ids, clips)
      assert torch.equal(command.time_steps, starts)
      assert torch.all(command.variant_ids == args.variant)

      lengths = motion.motion_lengths[clips]
      chunk = {
        key: np.zeros((num_envs, int(lengths.max()), *value.shape[2:]), value.dtype)
        for key, value in per_step.items()
      }
      done = torch.zeros(num_envs, dtype=torch.bool, device=device)
      finished, terminated = done.clone(), done.clone()
      steps = torch.zeros(num_envs, dtype=torch.long, device=device)
      for step in range(int(lengths.max())):
        if args.policy == "reference":
          place_on_reference()
        data = robot.data
        row = {
          "robot_root_pos": data.body_link_pos_w[:, pelvis] - origins,
          "robot_root_quat": data.body_link_quat_w[:, pelvis],
          "robot_root_lin_vel": data.body_link_lin_vel_w[:, pelvis],
          "frame": command.time_steps - starts,
        }
        # Copied out before the step: the simulator's buffers move on with it.
        for key, value in row.items():
          chunk[key][:, step] = value.cpu().numpy()
        obs, _, dones, _ = wrapped.step(policy(obs))
        # What the port's rules said of this step, where its env asks them.
        for name in WATCHED:
          chunk[f"port_{name}"][:, step] = watched[name].fired.cpu().numpy()

        active = ~done
        steps += active
        ended = active & dones.bool()
        terminated |= ended & env.termination_manager.terminated
        finished |= ended & env.termination_manager.time_outs
        done |= ended
        if done.all():
          break

      for key, value in chunk.items():
        per_step[key][lo : lo + count, : value.shape[1]] = value[:count]
      per_clip["steps"][lo : lo + count] = steps[:count].cpu().numpy()
      per_clip["finished"][lo : lo + count] = finished[:count].cpu().numpy()
      per_clip["terminated"][lo : lo + count] = terminated[:count].cpu().numpy()
      print(f"[INFO] {lo + count}/{num_clips} clips played")
  rollout_seconds = time.time() - rollout_started

  # The reference's pelvis over each clip, padded with its last frame, and the
  # clip's boxes: both in the frame the robot's positions are in.
  clip_ids = torch.arange(num_clips, device=device)
  local = torch.arange(longest, device=device)
  index = motion.motion_start_idx[:, None] + torch.minimum(
    local, motion.motion_lengths[:, None] - 1
  )
  variant_ids = torch.full_like(clip_ids, args.variant)
  header = {
    "policy": args.policy,
    "task": TASK,
    "checkpoint": str(checkpoint) if checkpoint else None,
    "trained_on": trained.get("commands", {}).get("motion", {}).get("dataset_dir"),
    "dataset_dir": motion_cfg.dataset_dir,
    "variant": args.variant,
    "ccd_iterations": int(env_cfg.sim.mujoco.ccd_iterations),
    "depth_noise": bool(depth_params["corrupt"]),
    "depth_lag": [3, 4],
    "proprio_noise": bool(env_cfg.observations["student_proprio"].enable_corruption),
    "foot_friction": [float(foot_friction.min()), float(foot_friction.max())],
    "events": sorted(env_cfg.events),
    "terminations": sorted(env_cfg.terminations),
    "watched_terminations": list(WATCHED),
    "seed": args.seed,
    "num_envs": num_envs,
    "step_dt": step_dt,
    "port_commit": port_commit(),
    "rollout_seconds": round(rollout_seconds, 1),
    "wall_seconds": round(time.time() - started, 1),
  }
  output = args.output.expanduser().resolve()
  output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    output,
    header=json.dumps(header),
    names=np.array([our_clip_name(path) for path in motion.paths]),
    files=np.array([str(path) for path in motion.paths]),
    lengths=motion.motion_lengths.cpu().numpy(),
    reference_root_pos=motion.body_pos_w[index, 0].cpu().numpy(),
    reference_root_quat=motion.body_quat_w[index, 0].cpu().numpy(),
    reference_root_lin_vel=motion.body_lin_vel_w[index, 0].cpu().numpy(),
    boxes=motion.terrain[clip_ids, variant_ids].cpu().numpy(),
    box_counts=motion.box_counts.cpu().numpy(),
    **per_step,
    **per_clip,
  )
  env.close()
  print(json.dumps(header, indent=2))
  print(f"[INFO] Rollouts saved to {output}")


if __name__ == "__main__":
  main()
