"""Baselines that train the vision policy in the simulator.

SuperVisualMimic improves the policy on rollouts imagined by the world model. The
runners here leave the world model out and learn from simulator rollouts
alone, as the usual pipelines for perceptive legged robots do:

* ``DistillRunner``: a trained state tracker labels the states the vision
  student visits, and the student regresses on the labels (DAgger).
* ``SimPpoRunner``: PPO on the tracking reward, straight from depth.
* ``DistillPpoRunner``: both at once, as PHP trains its student: imitation of
  the tracker at first, with PPO's share of the loss growing along training.

All use SuperVisualMimic's actor, sensors, clips, reset sampling and termination
rules, and write checkpoints ``evaluate.py`` reads, so a baseline differs from
the method in how the policy is trained and in nothing else.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import wandb
from tensordict import TensorDict

from supervisualmimic.learners.ppo import Ppo, PpoCfg
from supervisualmimic.models import MultiEncoderAE
from supervisualmimic.runners.runner import (
  SimReading,
  SuperVisualMimicRunner,
  SuperVisualMimicRunnerCfg,
)
from supervisualmimic.tasks.task_spec import build_actor_obs_td
from supervisualmimic.utils.wandb_artifacts import log_model_artifact


@dataclass
class SimRolloutCfg:
  num_steps_per_env: int = 24
  """Control steps every robot takes between two updates."""


@dataclass
class DistillCfg:
  teacher: str | None = None
  """Run directory of the state tracker the student imitates."""
  noise: float = 0.1
  """Standard deviation of the noise on the student's actions in the simulator."""
  teacher_share: float = 0.0
  """Share of the robots that act on the teacher's action at the start."""
  teacher_share_iterations: int = 0
  """Iterations over which that share falls to zero."""
  num_learning_epochs: int = 2
  """Passes over a rollout in one update."""
  num_mini_batches: int = 8
  """Gradient steps in one pass."""
  lr: float = 3e-4
  max_grad_norm: float = 1.0


@dataclass
class SimBaselineRunnerCfg(SuperVisualMimicRunnerCfg):
  rollout: SimRolloutCfg = field(default_factory=SimRolloutCfg)


@dataclass
class DistillRunnerCfg(SimBaselineRunnerCfg):
  distill: DistillCfg = field(default_factory=DistillCfg)


@dataclass
class SimPpoRunnerCfg(SimBaselineRunnerCfg):
  ppo: PpoCfg = field(default_factory=PpoCfg)


@dataclass
class DistillPpoCfg:
  """PHP's schedule for its depth student (``DistillationPPO`` in its code)."""

  teacher: str | None = None
  """Run directory of the state tracker the student imitates."""
  imitation_coef: float = 10.0
  """Weight of the imitation loss beside PPO's."""
  ppo_start_iteration: int = 0
  """Iteration from which PPO's share of the policy loss grows."""
  imitation_end_iteration: int = 10_000
  """Iteration at which that share reaches ``ppo_share_max``; it grows evenly."""
  ppo_share_max: float = 0.9


def _php_student_ppo() -> PpoCfg:
  """PHP's student settings where they differ from ``PpoCfg``'s: two passes of
  96 gradient steps over a rollout, a rate that starts at 3e-4, a noise that
  starts at 0.01 and learns at the actor's rate, and a smaller entropy bonus.
  The many small steps matter: with a noise this small the KL holds the rate at
  its floor once PPO has a share, and at 16 steps an update the student then
  stops learning. Only the critic keeps its own fixed rate, where PHP gives it
  the actor's."""
  return PpoCfg(
    num_learning_epochs=2,
    num_mini_batches=96,
    lr=3e-4,
    std_follows_actor=True,
    entropy_coef=0.001,
    init_noise_std=0.01,
  )


@dataclass
class DistillPpoRunnerCfg(SimPpoRunnerCfg):
  ppo: PpoCfg = field(default_factory=_php_student_ppo)
  distill: DistillPpoCfg = field(default_factory=DistillPpoCfg)


class SimRolloutRunner[CfgT: SimBaselineRunnerCfg](SuperVisualMimicRunner):
  """Rolls the vision policy out in the simulator and updates it on the rollout.

  An iteration is ``num_steps_per_env`` control steps of every robot and one
  update. The world model is built, since the actor's sensors come from its
  state representation, but it is not trained.
  """

  cfg: CfgT

  def _init_policy(self) -> None:
    if self.cfg.slot_mix.get("vision", 0.0) != 1.0:
      raise ValueError(
        "the simulator baselines train the vision policy alone: pass "
        "--runner.slot-mix.motion 0 --runner.slot-mix.vision 1"
      )
    super()._init_policy()
    self.actor: MultiEncoderAE = self.policy_learner.actor
    critic = getattr(self.policy_learner, "critic", None)
    if critic is None:
      raise ValueError("the simulator baselines need a policy config with a critic")
    self.critic: nn.Module = critic

  def _act(self, reading: SimReading) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The actions for the robots of ``reading`` and what the update needs of
    this step besides the actor's input."""
    raise NotImplementedError

  def _update(
    self, rollout: TensorDict, iteration: int
  ) -> dict[str, float | torch.Tensor]:
    """One update on a time-major rollout ``(T, B)``."""
    raise NotImplementedError

  def collect(self) -> TensorDict:
    """``num_steps_per_env`` control steps of every robot, time-major.

    The normalizers take the rollout in before the update, as in rsl_rl, so the
    update reads it through slightly newer statistics than the actor acted on.
    """
    self.actor.eval()
    steps = []
    with torch.no_grad():
      for _ in range(self.cfg.rollout.num_steps_per_env):
        reading = self._read_sim()
        actions, record = self._act(reading)
        rewards, dones, truncated = self._act_in_sim(reading, actions)
        steps.append(
          TensorDict(
            {
              "obs": reading.actor_td,
              "reward": rewards,
              "done": dones,
              "truncated": truncated,
              **record,
            },
            batch_size=[self.env.num_envs],
          )
        )
      rollout = torch.stack(steps)
    self._flush_normalization()
    return rollout

  def run(self) -> None:
    log_dir = self._create_log_dir()
    self._init_wandb(log_dir)
    self.env.reset()
    self._seed_sim_history()
    # A rollout for the normalizers alone: they start as the identity, and the
    # jump to the measured statistics would otherwise fall between acting and
    # the first update (a KL of about 1 that no learning rate removes).
    self.collect()
    print(
      f"[INFO] Starting simulator baseline for {self.cfg.max_iterations} iterations"
    )

    for iteration in range(self.cfg.max_iterations):
      start = time.time()
      rollout = self.collect()
      collect_time = time.time() - start

      start = time.time()
      logs = self._update(rollout, iteration)
      learn_time = time.time() - start

      if iteration % self.cfg.log_interval == 0:
        self.logger.log(
          it=iteration,
          total_it=self.cfg.max_iterations,
          collect_time=collect_time,
          wm_learn_time=0.0,
          policy_learn_time=learn_time,
          loss_dict=logs,
          num_collected_steps=rollout.numel(),
        )
      self._save_snapshot(log_dir, iteration)
      if iteration % self.cfg.save_interval == 0:
        files = self._save_weights(log_dir)
        if wandb.run is not None and not wandb.run.disabled:
          log_model_artifact(files)
    self._cleanup()


class _Teacher:
  """A trained state tracker that says what the student should have done.

  It is a SuperVisualMimic actor read through its motion interface, so it sees the
  reference clip; the student sees depth and the direction command. Both read
  the same proprioception history.
  """

  def __init__(self, runner: SimRolloutRunner, directory: str | None) -> None:
    if directory is None:
      raise ValueError("pass the tracker's run directory as --runner.distill.teacher")
    student = runner.actor
    self._actor = MultiEncoderAE(
      obs_dim=student.obs_dim,
      action_dim=runner._num_actions,
      task_specs=student.task_specs,
      slot_mix={"motion": 1.0},
      latent_dim=student.latent_dim,
      hidden_dims=runner.cfg.actor_hidden_dims,
      latent_bc_weight=0.0,
      history_length=runner.cfg.history_length,
    ).to(runner.device)
    source = Path(directory).expanduser() / "actor.pt"
    state = torch.load(source, map_location=runner.device)
    # A tracker trained without the vision task has no vision encoder; the
    # teacher never runs it.
    missing, unexpected = self._actor.load_state_dict(state, strict=False)
    unused = ("encoders.vision.",)
    wrong = [k for k in [*missing, *unexpected] if not k.startswith(unused)]
    if wrong:
      raise RuntimeError(f"{source} does not fit the teacher: {sorted(wrong)[:8]}")
    self._actor.eval().requires_grad_(False)
    motion = next(ts for ts in student.task_specs if ts.name == "motion")
    assert motion.extract_training_goal is not None
    self._goal = motion.extract_training_goal
    self._motion = runner.motion
    print(f"[INFO] Teacher: {source}")

  def __call__(self, reading: SimReading) -> torch.Tensor:
    """The teacher's action for the robots of ``reading``."""
    goal = self._goal(self._motion, reading.motion_times, reading.aux_state)
    return self._actor(
      build_actor_obs_td({"motion": goal}, reading.actor_td["history"])
    )


class DistillRunner(SimRolloutRunner[DistillRunnerCfg]):
  """DAgger: the student acts, a state tracker says what it should have done."""

  def _init_policy(self) -> None:
    super()._init_policy()
    cfg = self.cfg.distill
    self.teacher = _Teacher(self, cfg.teacher)
    self._optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
    self._iteration = 0

  def _teacher_share(self) -> float:
    cfg = self.cfg.distill
    if cfg.teacher_share_iterations <= 0:
      return 0.0
    left = 1.0 - self._iteration / cfg.teacher_share_iterations
    return cfg.teacher_share * max(left, 0.0)

  def _act(self, reading: SimReading) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    label = self.teacher(reading)
    actions = self.actor(reading.actor_td)
    actions = actions + torch.randn_like(actions) * self.cfg.distill.noise
    led = int(round(self._teacher_share() * actions.shape[0]))
    if led:
      actions = torch.cat([label[:led], actions[led:]])
    return actions, {"label": label}

  def _update(
    self, rollout: TensorDict, iteration: int
  ) -> dict[str, float | torch.Tensor]:
    self._iteration = iteration + 1
    cfg = self.cfg.distill
    flat = rollout.flatten(0, 1)
    self.actor.train()
    losses = []
    for _ in range(cfg.num_learning_epochs):
      order = torch.randperm(flat.shape[0], device=self.device)
      for rows in order.chunk(cfg.num_mini_batches):
        batch = flat[rows]
        loss = (self.actor(batch["obs"]) - batch["label"]).pow(2).mean()
        self._optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
        self._optimizer.step()
        losses.append(loss.detach())
    return {
      "Distill/action_loss": torch.stack(losses).mean(),
      "Distill/teacher_share": self._teacher_share(),
    }


class SimPpoRunner(SimRolloutRunner[SimPpoRunnerCfg]):
  """PPO on the tracking reward with the vision actor and a privileged critic.

  The critic reads what SuperVisualMimic's critic reads: the full state, the
  reference and the terrain around the robot.
  """

  def _init_policy(self) -> None:
    super()._init_policy()
    self.ppo = Ppo(
      self.actor, self.critic, self._num_actions, self.cfg.ppo, device=self.device
    )

  def _save_weights(self, directory: Path) -> list[str]:
    files = super()._save_weights(directory)
    torch.save(self.ppo.log_std.detach(), directory / "log_std.pt")
    return [*files, str(directory / "log_std.pt")]

  def _critic_obs(self, reading: SimReading | None = None) -> torch.Tensor:
    """The critic's input for ``reading``, or for the robots as they are now."""
    if reading is None:
      states = self.env.get_observations()["full_state"].to(self.device)
      rep_state = self._representation.represent(states)
      aux_state = self._representation.extract_aux_state(states)
      motion_times = self.motion_cmd.time_steps.to(self.device)
      sim_ctx = self._sim_context.read(self.env.unwrapped)
    else:
      rep_state, aux_state = reading.rep_state, reading.aux_state
      motion_times, sim_ctx = reading.motion_times, reading.sim_ctx
    goal, _ = self._representation.compute_wm_goal(self.motion, motion_times, aux_state)
    parts = [rep_state, goal, sim_ctx]
    if self._critic_terrain is not None:
      joints = self._representation.joint_pos(rep_state)
      parts.append(self._critic_terrain(aux_state, joints, self.motion_cmd.terrain_ids))
    return torch.cat(parts, dim=-1)

  def _act(self, reading: SimReading) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    mean = self.actor(reading.actor_td)
    actions = self.ppo.explore(mean)
    return actions, self.ppo.record(mean, actions, self._critic_obs(reading))

  def _update(
    self, rollout: TensorDict, iteration: int
  ) -> dict[str, float | torch.Tensor]:
    del iteration
    with torch.no_grad():
      last_value = self.critic(self._critic_obs()).squeeze(-1)
    self.actor.train()
    logs = self.ppo.update(rollout, last_value)
    return {f"Ppo/{name}": value for name, value in logs.items()}


class DistillPpoRunner(SimPpoRunner):
  """PHP's student training: the student acts on its own noisy actions, and its
  loss mixes imitation of a state tracker with PPO on the tracking reward.

  PPO's share of the policy loss is 0 at first and grows evenly to
  ``ppo_share_max``; the imitation's share is the rest, times
  ``imitation_coef``. The critic learns from the start.
  """

  cfg: DistillPpoRunnerCfg  # type: ignore[assignment]

  def _init_policy(self) -> None:
    super()._init_policy()
    self.teacher = _Teacher(self, self.cfg.distill.teacher)

  def _ppo_share(self, iteration: int) -> float:
    cfg = self.cfg.distill
    span = max(cfg.imitation_end_iteration - cfg.ppo_start_iteration, 1)
    grown = (iteration - cfg.ppo_start_iteration) / span
    return min(max(grown, 0.0), cfg.ppo_share_max)

  def _act(self, reading: SimReading) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    actions, record = super()._act(reading)
    record["label"] = self.teacher(reading)
    return actions, record

  def _update(
    self, rollout: TensorDict, iteration: int
  ) -> dict[str, float | torch.Tensor]:
    share = self._ppo_share(iteration)
    with torch.no_grad():
      last_value = self.critic(self._critic_obs()).squeeze(-1)
    self.actor.train()
    logs = self.ppo.update(
      rollout,
      last_value,
      ppo_share=share,
      imitation_coef=self.cfg.distill.imitation_coef,
    )
    return {
      **{f"Ppo/{name}": value for name, value in logs.items() if name != "imitation"},
      "Distill/action_loss": logs["imitation"],
      "Distill/ppo_share": share,
    }
