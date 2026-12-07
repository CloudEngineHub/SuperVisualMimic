"""Compare a world model's Jacobians with the simulator's.

``sim_jacobian.py`` measured, in plain MuJoCo, how the state ``k`` control steps
ahead answers a change of the first action, the later actions held as recorded.
This script rolls the world model out from the same states under the same
actions, differentiates its prediction with respect to the first action, and
compares the two: for the root position, the joint positions, the positions of
the tracked bodies, and the gradient of the tracking reward summed over the
next ``k`` steps as far as it passes through the states.

Several simulator files may be given, taken on the same states with different
sizes of the change; all are compared with the model and with each other.

The model is differentiated in forward mode, which does not pass through
scripted functions: run with ``PYTORCH_JIT=0``.

  PYTORCH_JIT=0 svm wm-jacobian \
    --checkpoint-dir logs/SuperVisualMimic-G1/<run>/snapshots/<iteration> \
    --deploy deploy/<name> --simulator-files <a>.npz,<b>.npz \
    --output-file <file>.npz

The clips have to be those the export was made on; they default to the
held-out part of ``--clips``, as the export's do.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import mjlab.tasks  # noqa: F401
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.torch import configure_torch_backends

import supervisualmimic.tasks  # noqa: F401
from supervisualmimic.recipes import DEFAULT_CLIPS, HELD_OUT_VARIANT
from supervisualmimic.runners.run_config import check_representation_matches
from supervisualmimic.runners.runner import build_world_model
from supervisualmimic.scripts.common import (
  CheckpointConfig,
  expand_motion_file,
  parse_checkpoint_config,
)
from supervisualmimic.scripts.evaluate import _disable_randomization
from supervisualmimic.terrain.boxes import padding_boxes
from supervisualmimic.terrain.command import TerrainMotionCommandCfg

_FOOT_BODY = "ankle_roll"
"""Substring of the names of the bodies that carry the foot collision geoms."""
_AUX = 7
"""Leading entries of a state that are the root pose."""


@dataclass
class JacobianConfig(CheckpointConfig):
  motion_file: str | None = None
  """The clips of the export's trace, for their references. Without it, the
  held-out part of ``clips``."""
  clips: str = DEFAULT_CLIPS
  """A clip set in ``data/``."""
  deploy: str = ""
  """Directory written by ``export_vision.py``, for the boxes of the trace."""
  simulator_files: str = ""
  """Comma list of files written by ``sim_jacobian.py`` on the same states."""
  variant: int = HELD_OUT_VARIANT
  blind_terrain: bool = False
  """Predict as if every clip ran over open ground."""
  anchor_height: float = 0.25
  """Metres off the reference's height from which a robot is off it."""
  anchor_tilt: float = 0.8
  """Difference of the projected gravity from which a robot is off it."""
  gamma: float = 0.99
  """Discount of the summed reward."""
  chunk: int = 250
  """States differentiated at once."""
  model_epsilons: str = ""
  """Comma list of sizes of the change at which the model's own finite
  differences are taken as well, as the simulator's were: they show how
  straight a line the model answers a change with."""
  device: str | None = None
  output_file: str = ""


def _rows(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
  """Jacobian (N, M, D) of ``outputs`` (N, M) with respect to ``inputs`` (N, D),
  each row of the batch depending on its own inputs only."""
  rows = [
    torch.autograd.grad(outputs[:, index].sum(), inputs, retain_graph=True)[0]
    for index in range(outputs.shape[1])
  ]
  return torch.stack(rows, dim=1)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  a, b = a.flatten(2), b.flatten(2)
  return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp(min=1e-30)


def compare(task_id: str, cfg: JacobianConfig) -> None:
  configure_torch_backends()
  # Full single precision: a Jacobian over many steps is a long product.
  torch.backends.cuda.matmul.allow_tf32 = False
  torch.backends.cudnn.allow_tf32 = False
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  runner_cfg = cfg.runner
  check_representation_matches(task_id, runner_cfg.representation)

  env_cfg = load_env_cfg(task_id, play=True)
  command_cfg = env_cfg.commands["motion"]
  assert isinstance(command_cfg, MotionCommandCfg)
  assert cfg.motion_file is not None and cfg.checkpoint_dir is not None
  command_cfg.motion_file = expand_motion_file(cfg.motion_file)
  if isinstance(command_cfg, TerrainMotionCommandCfg):
    command_cfg.variants = (cfg.variant,)
  _disable_randomization(env_cfg)
  env_cfg.scene.num_envs = 4
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
  base_env = env.unwrapped

  wm = build_world_model(runner_cfg, env, device)
  model_dir = Path(os.path.expanduser(cfg.checkpoint_dir))
  wm.load_bundle(torch.load(model_dir / "world_model.pt", map_location=device))
  wm.dynamics.eval()
  for parameter in wm.dynamics.parameters():
    parameter.requires_grad_(False)
  # ``terrain`` is what the model reads; ``probe`` says which parts touch a box.
  representation, terrain, probe = wm.representation, wm.terrain, wm.probe
  assert terrain is not None, "the comparison is for tasks with box terrain"
  assert probe is not None
  env.reset()
  nominal_ctx = wm.sim_context.read(base_env)[:1]
  command = base_env.command_manager.get_term("motion")
  motion, anchor = command.motion, command.motion_anchor_body_index
  env.close()

  paths = [Path(f.strip()).expanduser() for f in cfg.simulator_files.split(",")]
  files = [np.load(path) for path in paths]
  first = files[0]
  sides = [int(k) for k in first["sides"]]
  for other in files[1:]:
    assert np.array_equal(other["env"], first["env"])
    assert np.array_equal(other["step"], first["step"])
  names = [f"sim{float(f['epsilon']):g}" for f in files]

  def tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(array)).to(device=device, dtype=torch.float32)

  states, actions = tensor(first["states"]), tensor(first["actions"])
  frames = torch.from_numpy(first["frame"]).to(device)
  terrain_ids = torch.from_numpy(first["env"]).to(device)
  count, steps = actions.shape[:2]
  trace = np.load(Path(cfg.deploy).expanduser() / "trace.npz")
  terrain.table = probe.table = tensor(trace["boxes"][0])

  def split(state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return state[..., :_AUX], state[..., _AUX:]

  # What touches a box, and whether the robot is still on its reference.
  with torch.no_grad():
    foot = torch.tensor([_FOOT_BODY in b for b in probe.point_bodies], device=device)
    feet_on_box = torch.zeros(count, steps + 1, dtype=torch.bool, device=device)
    body_on_box = torch.zeros_like(feet_on_box)
    on_reference = torch.ones(count, dtype=torch.bool, device=device)
    for step in range(steps + 1):
      aux, rep = split(states[:, step])
      touching = probe.touching(aux, representation.joint_pos(rep), terrain_ids)
      feet_on_box[:, step] = touching[:, foot].any(-1)
      body_on_box[:, step] = touching[:, ~foot].any(-1)
      ref_pos, ref_quat, _, _ = motion.body_state(frames[:, step])
      height = (ref_pos[:, anchor, 2] - aux[:, 2]).abs()
      ref_down = 2 * (ref_quat[:, anchor, 1:3] ** 2).sum(-1) - 1.0
      down = 2 * (aux[:, 4:6] ** 2).sum(-1) - 1.0
      on_reference &= (height < cfg.anchor_height) & (
        (ref_down - down).abs() < cfg.anchor_tilt
      )
    aux, _ = split(states[:, 0])
    ref_pos, _, _, _ = motion.body_state(frames[:, 0])
    start_gap = (ref_pos[:, anchor, :2] - aux[:, :2]).norm(dim=-1)
    print(
      f"[INFO] {count} states, {int(on_reference.sum())} with the robot on its "
      f"reference; pelvis {start_gap.median():.3f} m from the reference's at the start"
    )
    if cfg.blind_terrain:
      terrain.table = padding_boxes(terrain.table.shape[1], device).unsqueeze(0)
      terrain_ids = torch.zeros_like(terrain_ids)

  def rollout(first_action: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """The model's states (n, T, D) for ``rows`` of the batch under their
    recorded actions, the first of them replaced by ``first_action``."""
    aux, rep = split(states[rows, 0])
    ctx, ids, out = nominal_ctx.expand(len(rows), -1), terrain_ids[rows], []
    for step in range(steps):
      action = first_action if step == 0 else actions[rows, step]
      if wm.dynamics.terrain_dim == 0:
        aux, rep = wm.dynamics(rep, action, aux, ctx)
      else:
        feat = terrain(aux, representation.joint_pos(rep), ids)
        aux, rep = wm.dynamics(rep, action, aux, ctx, feat)
      out.append(torch.cat([aux, rep], dim=-1))
    return torch.stack(out, dim=1)

  # The model's rollout and its Jacobian with respect to the first action, in
  # forward mode: every state is repeated once per action dimension.
  num_actions = actions.shape[-1]
  predicted, model_jacobian = [], []
  for chunk in torch.arange(count, device=device).split(cfg.chunk):
    rows = chunk.repeat_interleave(num_actions)
    tangent = torch.eye(num_actions, device=device).repeat(len(chunk), 1)
    value, slope = torch.func.jvp(
      lambda first, rows=rows: rollout(first, rows), (actions[rows, 0],), (tangent,)
    )
    predicted.append(value[::num_actions].detach())
    slope = slope.unflatten(0, (len(chunk), num_actions))
    model_jacobian.append(slope.permute(0, 2, 3, 1).detach())
  predicted_states = torch.cat(predicted)
  jacobians = {"model": torch.cat(model_jacobian)}
  # The same by backpropagation, as training differentiates, on a few states.
  few = torch.arange(min(8, count), device=device)
  first_action = actions[few, 0].clone().requires_grad_(True)
  backward = _rows(rollout(first_action, few)[:, -1], first_action)
  forward = jacobians["model"][few, -1]
  mismatch = (backward - forward).norm() / forward.norm()
  print(f"[INFO] forward against reverse mode at the last step: {mismatch:.1e}")
  assert mismatch < 1e-3, "forward and reverse mode disagree"
  picks = torch.tensor(sides, device=device) - 1
  skews: dict[str, torch.Tensor] = {}
  for name, file in zip(names, files, strict=True):
    jacobians[name] = tensor(file["jacobian"])
    skews[name] = tensor(file["skew"])
  at = {"model": predicted_states} | {name: states[:, 1:] for name in names}
  # The model's own finite differences, taken as the simulator's were: the
  # first action raised and lowered in one dimension at a time.
  unit = torch.eye(num_actions, device=device)
  for size in [float(e) for e in cfg.model_epsilons.split(",") if e.strip()]:
    shifts = size * torch.cat([torch.zeros_like(unit[:1]), unit, -unit])
    central, skew = [], []
    with torch.no_grad():
      for chunk in torch.arange(count, device=device).split(cfg.chunk):
        rows = chunk.repeat_interleave(len(shifts))
        moved = rollout(actions[rows, 0] + shifts.repeat(len(chunk), 1), rows)
        moved = moved.unflatten(0, (len(chunk), len(shifts)))
        nominal = moved[:, :1]
        above = moved[:, 1 : 1 + num_actions]
        below = moved[:, 1 + num_actions :]
        central.append(((above - below) / (2.0 * size)).permute(0, 2, 3, 1))
        curve = ((above + below - 2.0 * nominal) / (2.0 * size)).permute(0, 2, 3, 1)
        skew.append(curve[:, picks])
    name = f"model{size:g}"
    jacobians[name], skews[name] = torch.cat(central), torch.cat(skew)
    at[name] = predicted_states
  error = (predicted_states[..., :3] - states[:, 1:, :3]).norm(dim=-1)
  marks = ", ".join(f"{k}: {100 * error[:, k - 1].median():.2f}" for k in sides)
  print(f"[INFO] model's root error in cm (median) after steps {marks}")

  def bodies(state: torch.Tensor) -> torch.Tensor:
    aux, rep = split(state)
    return representation.world_frame_bodies(aux, rep)[0].flatten(1)

  def reward(state: torch.Tensor, step: int) -> torch.Tensor:
    aux, rep = split(state)
    return representation.compute_wm_reward_from_reference(
      rep,
      aux,
      representation.joint_state(rep),
      actions[:, step],
      actions[:, max(step - 1, 0)],
      *motion.body_state(frames[:, step]),
    )

  # Carry each Jacobian of the state on to the bodies and to the summed reward,
  # by the derivative of either at the state the Jacobian was taken at.
  num_joints = representation.num_joints
  root = slice(0, 3)
  joints = slice(_AUX + 10, _AUX + 10 + num_joints)
  blocks: dict[str, dict[str, torch.Tensor]] = {
    "root": {},
    "joints": {},
    "bodies": {},
    "return": {},
  }
  halves: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {
    "root": {},
    "joints": {},
    "bodies": {},
  }
  rewards = {}
  for name, jacobian in jacobians.items():
    blocks["root"][name] = jacobian[:, picks, root]
    blocks["joints"][name] = jacobian[:, picks, joints]
    summed = torch.zeros(count, jacobian.shape[-1], device=device)
    returns, body_rows, body_at = [], [], {}
    total = torch.zeros(count, device=device)
    for step in range(steps):
      point = at[name][:, step].clone().requires_grad_(True)
      value = reward(point, step)
      slope = torch.autograd.grad(value.sum(), point)[0]
      summed = summed + cfg.gamma**step * torch.einsum(
        "nd,nda->na", slope, jacobian[:, step]
      )
      total = total + cfg.gamma**step * value.detach()
      if step + 1 in sides:
        returns.append(summed)
        point = at[name][:, step].clone().requires_grad_(True)
        body_at[step + 1] = _rows(bodies(point), point)
        body_rows.append(body_at[step + 1] @ jacobian[:, step])
    rewards[name] = total
    blocks["return"][name] = torch.stack(returns, dim=1).unsqueeze(-1)
    blocks["bodies"][name] = torch.stack(body_rows, dim=1)
    if name == "model":
      continue
    # The two one-sided differences of a finite difference.
    skew = skews[name]
    central = jacobian[:, picks]
    above, below = central + skew, central - skew
    halves["root"][name] = (above[:, :, root], below[:, :, root])
    halves["joints"][name] = (above[:, :, joints], below[:, :, joints])
    to_bodies = torch.stack([body_at[k] for k in sides], dim=1)
    halves["bodies"][name] = (to_bodies @ above, to_bodies @ below)

  out: dict[str, np.ndarray] = {
    "sides": np.array(sides),
    "env": first["env"],
    "step": first["step"],
    "on_reference": on_reference.cpu().numpy(),
    # As in wm_diagnostics: what touched a box during the window.
    "feet_on_box": torch.stack([feet_on_box[:, :k].any(1) for k in sides], dim=1)
    .cpu()
    .numpy(),
    "body_on_box": torch.stack([body_on_box[:, :k].any(1) for k in sides], dim=1)
    .cpu()
    .numpy(),
    "sim_feet": np.stack([first["touched"][:, :k, 0].any(1) for k in sides], axis=1),
    "sim_body": np.stack([first["touched"][:, :k, 1].any(1) for k in sides], axis=1),
    "root_error": error[:, picks].cpu().numpy(),
    "reward_sum_sim": rewards[names[0]].cpu().numpy(),
    "reward_sum_model": rewards["model"].cpu().numpy(),
  }
  sources = list(jacobians)
  for block, by_source in blocks.items():
    for name, value in by_source.items():
      out[f"norm/{block}/{name}"] = value.flatten(2).norm(dim=-1).cpu().numpy()
    for i, a in enumerate(sources):
      for b in sources[i + 1 :]:
        out[f"cos/{block}/{a}/{b}"] = _cosine(by_source[a], by_source[b]).cpu().numpy()
        gap = (by_source[a] - by_source[b]).flatten(2).norm(dim=-1)
        out[f"gap/{block}/{a}/{b}"] = gap.cpu().numpy()
  for block, by_source in halves.items():
    for name, (above, below) in by_source.items():
      out[f"sides/{block}/{name}"] = _cosine(above, below).cpu().numpy()
      for other in ("model",):
        model = blocks[block][other]
        out[f"cos_above/{block}/{other}/{name}"] = _cosine(model, above).cpu().numpy()
        out[f"cos_below/{block}/{other}/{name}"] = _cosine(model, below).cpu().numpy()

  keep = out["on_reference"]
  classes = {
    "all": np.ones_like(out["feet_on_box"]),
    "no contact with a box": ~out["feet_on_box"] & ~out["body_on_box"],
    "feet on a box": out["feet_on_box"] & ~out["body_on_box"],
    "hand, knee or body on a box": out["body_on_box"],
  }
  for block in blocks:
    print(f"\n{block}: median cosine with the model / share of states over 0.9")
    print("  steps  class                         states  " + "  ".join(names))
    for index, k in enumerate(sides):
      for label, member in classes.items():
        mask = member[:, index] & keep
        cells = []
        for name in names:
          values = out[f"cos/{block}/model/{name}"][mask, index]
          cells.append(f"{np.median(values):5.2f}/{(values > 0.9).mean():4.2f}")
        print(f"  {k:>5}  {label:<28}  {int(mask.sum()):>6}  " + "  ".join(cells))

  output_path = Path(os.path.expanduser(cfg.output_file))
  output_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(output_path, **out)
  print(f"[INFO] Results saved to {output_path}")


def main(argv: list[str] | None = None) -> None:
  task, cfg = parse_checkpoint_config(JacobianConfig, argv, __doc__)
  compare(task, cfg)


if __name__ == "__main__":
  main()
