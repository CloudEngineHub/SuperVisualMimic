"""How the simulator's state some steps ahead answers a change of one action.

Takes states from the trace that ``svm export`` recorded in the training
simulator, restores each in plain MuJoCo (double precision) and replays the
recorded actions for ``--steps`` control steps: once as recorded, and twice per
action dimension with the first action raised and lowered by ``--epsilon``. The
central difference of the states that result is the Jacobian of the state ``k``
steps ahead with respect to the first action, with the later actions held as
recorded. ``wm_jacobian.py`` compares a world model's Jacobian with it.

States are in the world model's coordinates, ``[root position (3), root
quaternion (4), root height, gravity, linear and angular velocity in the root
frame (10), joint positions, joint velocities]``, with the root position
relative to the env's origin.

  svm sim-jacobian --deploy deploy/<name> --output-file <file>.npz
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np
import tyro

_FOOT_BODY = "ankle_roll"
"""Substring of the names of the bodies that carry the foot collision geoms."""
_CLASSES = ("no contact with a box", "feet on a box", "hand, knee or body on a box")


@dataclass
class SimJacobianConfig:
  deploy: str
  """Directory written by ``svm export``."""
  output_file: str
  steps: int = 32
  """Control steps the recorded actions are replayed for."""
  epsilon: float = 0.01
  """Change of the first action, in the policy's units."""
  per_class: int = 600
  """States drawn per kind of contact the state starts in."""
  sides: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
  """Steps ahead at which the two one-sided differences are kept apart."""
  workers: int = 24
  seed: int = 0


def model_state(
  qpos: np.ndarray,
  qvel: np.ndarray,
  joint_qpos: np.ndarray,
  joint_dofs: np.ndarray,
  origin: np.ndarray,
) -> np.ndarray:
  """The state of a robot on a free joint in the world model's coordinates:
  the root pose relative to ``origin``, then what
  ``compute_gencoord_state`` makes of the simulator's full state."""
  quat = qpos[3:7]
  matrix = np.empty(9)
  mujoco.mju_quat2Mat(matrix, quat)
  to_root = matrix.reshape(3, 3).T
  position = qpos[0:3] - origin
  return np.concatenate(
    [
      position,
      quat,
      position[2:3],
      to_root @ np.array([0.0, 0.0, -1.0]),
      to_root @ qvel[0:3],
      # A free joint's angular velocity is in the body's own frame already.
      qvel[3:6],
      qpos[joint_qpos],
      qvel[joint_dofs],
    ]
  )


class _Simulator:
  """Plain MuJoCo on the model of an export, one robot."""

  def __init__(self, deploy: Path) -> None:
    self.meta = meta = json.loads((deploy / "meta.json").read_text())
    self.model = model = mujoco.MjModel.from_binary_path(str(deploy / "model.mjb"))
    self.data = mujoco.MjData(model)
    trace = np.load(deploy / "trace.npz")
    self.trace = {
      key: trace[key]
      for key in (
        "qpos",
        "qvel",
        "action",
        "frame",
        "boxes",
        "mocap_pos",
        "mocap_quat",
        "geom_size",
      )
    }
    self._qpos_adr = np.array(meta["joint_qpos_adr"])
    self._dof_adr = np.array(meta["joint_dof_adr"])
    self._actuator = np.array(meta["joint_actuator"])
    self._default = np.array(meta["default_joint_pos"])
    self._scale = np.array(meta["action_scale"])
    self._substeps = meta["decimation"]
    self._box_geoms = np.zeros(model.ngeom, dtype=bool)
    self._box_geoms[meta["boxes"]["geoms"]] = True
    self._foot_geoms = np.array(
      [_FOOT_BODY in model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)]
    )
    self._state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    self._saved = np.empty(mujoco.mj_stateSize(model, self._state_spec))
    self._origin = np.zeros(3)
    self._env = -1

  def place(self, env: int) -> None:
    """The boxes of ``env``, where the training simulator had them."""
    if env == self._env:
      return
    model, slots, trace = self.model, self.meta["boxes"], self.trace
    halves = trace["geom_size"][0, env][slots["geoms"]].astype(np.float64)
    for half, geom, body in zip(halves, slots["geoms"], slots["bodies"], strict=True):
      model.geom_size[geom] = half
      model.geom_rbound[geom] = np.linalg.norm(half)
      model.geom_aabb[geom] = np.concatenate([np.zeros(3), half])
      # The engine's tree over a body's geoms was built for the boxes as compiled.
      node = model.body_bvhadr[body]
      if node >= 0:
        model.bvh_aabb[node] = np.concatenate([np.zeros(3), half])
    self._mocap_pos = trace["mocap_pos"][0, env].astype(np.float64)
    self._mocap_quat = trace["mocap_quat"][0, env].astype(np.float64)
    # The simulator's world has the env's origin in it; the box table has not.
    self._origin = self._mocap_pos[0] - trace["boxes"][0, env, 0, 0:3]
    self._env = env

  def restore(self, env: int, step: int) -> None:
    """Put the robot in the state the trace has for ``env`` at ``step``."""
    model, data = self.model, self.data
    self.place(env)
    mujoco.mj_resetData(model, data)
    data.mocap_pos[self.meta["boxes"]["mocap"]] = self._mocap_pos
    data.mocap_quat[self.meta["boxes"]["mocap"]] = self._mocap_quat
    data.qpos[:] = self.trace["qpos"][step, env]
    data.qvel[:] = self.trace["qvel"][step, env]
    mujoco.mj_forward(model, data)
    # What a step would have left behind for the solver to start from.
    data.qacc_warmstart[:] = data.qacc
    mujoco.mj_getState(model, data, self._saved, self._state_spec)

  def contact(self) -> tuple[bool, bool]:
    """Whether a foot, and whether any other part of the robot, presses on a box."""
    data, feet, other = self.data, False, False
    for contact in data.contact[: data.ncon]:
      if contact.efc_address < 0:
        continue
      first, second = contact.geom1, contact.geom2
      if self._box_geoms[first] == self._box_geoms[second]:
        continue
      robot = second if self._box_geoms[first] else first
      if self._foot_geoms[robot]:
        feet = True
      else:
        other = True
    return feet, other

  def state(self) -> np.ndarray:
    """The state in the world model's coordinates."""
    data = self.data
    return model_state(
      data.qpos, data.qvel, self._qpos_adr, self._dof_adr, self._origin
    )

  def replay(
    self, actions: np.ndarray, contacts: bool = False
  ) -> tuple[np.ndarray, np.ndarray]:
    """States (T, D) after each of ``actions`` (T, A) from the restored state,
    and per step whether feet and other parts pressed on a box."""
    model, data = self.model, self.data
    mujoco.mj_setState(model, data, self._saved, self._state_spec)
    states, touched = [], np.zeros((len(actions), 2), dtype=bool)
    for index, action in enumerate(actions):
      data.ctrl[:] = 0.0
      data.ctrl[self._actuator] = self._default + self._scale * action
      for _ in range(self._substeps):
        mujoco.mj_step(model, data)
        if contacts:
          touched[index] |= self.contact()
      states.append(self.state())
    return np.stack(states), touched


_SIM: _Simulator | None = None
_CFG: SimJacobianConfig | None = None


def _start(cfg: SimJacobianConfig) -> None:
  global _SIM, _CFG
  _SIM, _CFG = _Simulator(Path(cfg.deploy).expanduser()), cfg


def _classify(env: int) -> np.ndarray:
  """Per step of ``env``'s trace, the kind of contact the state is in, or -1
  where the recorded actions do not run on for the whole replay."""
  assert _SIM is not None and _CFG is not None
  sim, steps = _SIM, _CFG.steps
  frames = sim.trace["frame"][:, env]
  kinds = np.full(len(frames), -1)
  for step in range(len(frames) - steps):
    if not np.array_equal(
      frames[step : step + steps + 1] - frames[step], np.arange(steps + 1)
    ):
      continue
    sim.restore(env, step)
    feet, other = sim.contact()
    kinds[step] = 2 if other else int(feet)
  return kinds


def _jacobian(sample: tuple[int, int]) -> dict[str, np.ndarray]:
  assert _SIM is not None and _CFG is not None
  sim, cfg = _SIM, _CFG
  env, step = sample
  sim.restore(env, step)
  start = sim.state()
  actions = sim.trace["action"][step : step + cfg.steps, env].astype(np.float64)
  nominal, touched = sim.replay(actions, contacts=True)
  recorded = sim.trace["qpos"][step + 1 : step + cfg.steps + 1, env].astype(np.float64)
  recorded[:, 0:3] -= sim._origin
  gap_root = np.linalg.norm(nominal[:, 0:3] - recorded[:, 0:3], axis=1)
  joints = slice(17, 17 + len(sim._qpos_adr))
  gap_joints = np.abs(nominal[:, joints] - recorded[:, sim._qpos_adr]).max(axis=1)

  num_actions = actions.shape[1]
  central = np.empty((cfg.steps, nominal.shape[1], num_actions))
  skew = np.empty((len(cfg.sides), nominal.shape[1], num_actions))
  for index in range(num_actions):
    raised, lowered = actions.copy(), actions.copy()
    raised[0, index] += cfg.epsilon
    lowered[0, index] -= cfg.epsilon
    above, _ = sim.replay(raised)
    below, _ = sim.replay(lowered)
    central[:, :, index] = (above - below) / (2.0 * cfg.epsilon)
    # Half the difference of the two one-sided slopes: zero where the
    # simulator answers the change in a straight line.
    curve = (above + below - 2.0 * nominal) / (2.0 * cfg.epsilon)
    skew[:, :, index] = curve[np.array(cfg.sides) - 1]
  return {
    "env": np.array(env),
    "step": np.array(step),
    "frame": sim.trace["frame"][step : step + cfg.steps + 1, env],
    "states": np.concatenate([start[None], nominal]),
    "actions": actions,
    "touched": touched,
    "jacobian": central.astype(np.float32),
    "skew": skew.astype(np.float32),
    "gap_root": gap_root,
    "gap_joints": gap_joints,
  }


def measure(cfg: SimJacobianConfig) -> None:
  deploy = Path(cfg.deploy).expanduser()
  num_envs = np.load(deploy / "trace.npz")["action"].shape[1]
  rng = np.random.default_rng(cfg.seed)
  with get_context("spawn").Pool(cfg.workers, _start, (cfg,)) as pool:
    kinds = np.stack(pool.map(_classify, range(num_envs)), axis=1)
    samples: list[tuple[int, int]] = []
    for kind, name in enumerate(_CLASSES):
      steps, envs = np.nonzero(kinds == kind)
      order = rng.permutation(len(steps))[: cfg.per_class]
      print(f"[INFO] {name}: {len(steps)} states, {len(order)} drawn")
      samples += [(int(envs[i]), int(steps[i])) for i in order]
    rows = pool.map(_jacobian, samples, chunksize=4)
  out = Path(cfg.output_file).expanduser()
  out.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    out,
    epsilon=cfg.epsilon,
    sides=np.array(cfg.sides),
    **{key: np.stack([row[key] for row in rows]) for key in rows[0]},
  )
  gap_root = np.stack([row["gap_root"] for row in rows])
  gap_joints = np.stack([row["gap_joints"] for row in rows])
  print("plain MuJoCo against the training simulator, same state and actions (median)")
  for mark in cfg.sides:
    print(
      f"  after {mark:>2} steps: root {100 * np.median(gap_root[:, mark - 1]):.3f} cm, "
      f"joints {np.median(gap_joints[:, mark - 1]):.4f} rad"
    )
  print(f"[INFO] {len(rows)} states saved to {out}")


def main(argv: list[str] | None = None) -> None:
  measure(tyro.cli(SimJacobianConfig, args=argv, description=__doc__))


if __name__ == "__main__":
  main()
