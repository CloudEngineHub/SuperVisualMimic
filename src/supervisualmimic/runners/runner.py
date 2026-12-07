from __future__ import annotations

import json
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from itertools import chain, count
from pathlib import Path
from typing import Annotated, Literal

import torch
import torch.nn as nn
import tyro
import wandb
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from supervisualmimic.envs.motion_tracking_env import MotionTrackingEnv
from supervisualmimic.envs.multi_task_world_model_env import MultiTaskWorldModelEnv
from supervisualmimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
  PpoPolicyLearner,
  PpoPolicyLearnerCfg,
)
from supervisualmimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supervisualmimic.models import Dynamics, MultiEncoderAE, build_mlp
from supervisualmimic.replay_buffer import FieldSpec, ReplayBuffer
from supervisualmimic.representations import StateRepresentation, create_representation
from supervisualmimic.runners.exporter import export_actor_as_onnx
from supervisualmimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from supervisualmimic.sim_context import SimContext
from supervisualmimic.tasks.action_delay import DelayedJointPositionAction
from supervisualmimic.tasks.task_spec import (
  TasksCfg,
  build_actor_obs_td,
  build_task_goals,
  make_sensor_feed,
  resolve_task_specs,
)
from supervisualmimic.terrain.command import TerrainMotionCommand
from supervisualmimic.terrain.features import HeightMap, TerrainFeatures, TerrainProbe
from supervisualmimic.utils.helpers import (
  extract_action_scale_offset,
  unpack_obs_dims,
)
from supervisualmimic.utils.logger import Logger
from supervisualmimic.utils.wandb_artifacts import (
  download_model_dir,
  log_model_artifact,
)

_PROCESS_START = time.time()
"""When the training process loaded this module: the start of a run's clock."""

RUN_FILE = "run.json"
"""In a run directory: the recipe, task and runner config of its checkpoints."""


def write_run_file(
  directory: Path, recipe: str, task: str, cfg: object, finished: bool = False
) -> None:
  """Record in ``directory`` what the checkpoints there were trained as:
  ``svm eval`` builds the model from it. ``finished`` says that the run trained
  to its last iteration."""
  record = {
    "recipe": recipe,
    "task": task,
    "finished": finished,
    "runner_cfg": asdict(cfg),  # type: ignore[call-overload]
  }
  (directory / RUN_FILE).write_text(json.dumps(record, indent=1) + "\n")


@dataclass
class BaseRunnerCfg:
  """Shared configuration fields for all runners."""

  wandb_project: str = "supervisualmimic"
  run_name: str | None = None
  wandb_run_path: str | None = None
  """A W&B run ``entity/project/run_id`` whose world model starts this run."""
  init_from: str | None = None
  """Local run directory whose world model, actor and critic start this run.
  Parts it lacks, like the encoder of a newly enabled task, start fresh."""
  headless: bool = True
  buffer_size: int = 1000
  representation: str = "gencoord"  # "gencoord" or "maxcoord"
  actor_obs: str = "rep_state"  # "rep_state" or "proprio"
  actor_goal_pos: bool = False
  """Give the motion actor the reference anchor position relative to the robot,
  so it can hold its place next to obstacles."""
  log_interval: int = 10
  save_interval: int = 1000
  snapshot_interval: int = 0
  """Iterations between checkpoints kept in ``snapshots/<iteration>`` of the run
  directory, for scoring a run along its training; 0 keeps only the latest."""
  history_length: int = 1
  termination_softness: float = 0.05
  dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  wm_terrain_features: bool = True
  """Whether the world model reads the terrain around the robot. False is the
  ablation: it predicts the robot's motion without knowing where the boxes are,
  while the critic still reads them."""
  wm_terrain_kind: Literal["probes", "height-map"] = "probes"
  """How the world model reads the terrain: the clearance of probe points on the
  robot's body, or PHP's height map around the torso (see ``terrain/features``).
  The height map is the ablation."""
  critic_terrain_kind: Literal["probes", "height-map"] = "probes"
  """The same choice for the critic."""
  wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)


BpttCfg = Annotated[BpttPolicyLearnerCfg, tyro.conf.subcommand(name="bptt")]
ActorCriticCfg = Annotated[
  ActorCriticPolicyLearnerCfg, tyro.conf.subcommand(name="actor-critic")
]
PpoCfg = Annotated[PpoPolicyLearnerCfg, tyro.conf.subcommand(name="ppo")]


@dataclass
class SuperVisualMimicRunnerCfg(BaseRunnerCfg):
  max_iterations: int = 1000000
  replay_ratio: int = 16
  latent_dim: int = 32
  actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  latent_bc_weight: float = 1e-1
  """Weight on the latent BC loss pulling non-anchor encoders toward the
  anchor encoder's latent on the same state. 0 disables, and so does a slot mix
  that gives the anchor, the motion task, no robots."""
  tasks: TasksCfg = field(default_factory=TasksCfg)
  """Per-task hyperparameters."""
  slot_mix: dict[str, float] = field(
    default_factory=lambda: {"motion": 1.0, "velocity": 0.0, "vision": 0.0}
  )
  """Fractional slot allocation per task. Must sum to 1.0. A task that is not
  enabled has to stay at 0. The motion task may be at 0 too: ``vision`` at 1.0
  trains the vision policy with no tracker."""
  policy: BpttCfg | ActorCriticCfg | PpoCfg = field(default_factory=ActorCriticCfg)

  sampling_mode: Literal["uniform", "adaptive", "start", "return"] = "return"
  """RSI reset distribution: 'return' (concentrate resets on the bins where the
  policy earns low return; see ReturnSampler) or one of mjlab's native modes.
  train.py resolves this into the motion command's cfg before the env is built
  ('return' drives mjlab's 'external' mode)."""
  return_sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)


@dataclass
class WorldModel:
  """The world model plus the env dimensions that sized it."""

  representation: StateRepresentation
  dynamics: Dynamics
  sim_context: SimContext
  num_goals: int
  num_actions: int
  terrain: TerrainFeatures | None = None
  """What the dynamics read of the terrain. Set when the env's clips come with
  box terrain."""
  critic_terrain: TerrainFeatures | None = None
  """What the critic reads of it; the same object unless the kinds differ."""
  probe: TerrainProbe | None = None
  """The probe points, whatever the two above are: diagnostics use them to tell
  which parts of the robot touch a box."""

  def bundle(self) -> dict:
    """The ``world_model.pt`` contents."""
    return {
      "dynamics": self.dynamics.state_dict(),
      "sim_context": self.sim_context.state_dict(),
    }

  def load_bundle(self, bundle: dict) -> None:
    """Load a ``world_model.pt`` bundle."""
    self.dynamics.load_state_dict(bundle["dynamics"])
    self.sim_context.load_state_dict(bundle["sim_context"])


def build_world_model(cfg: BaseRunnerCfg, env, device: str) -> WorldModel:
  """Construct the representation and dynamics for ``env`` sized by ``cfg``.

  Resets ``env`` to read its observation dimensions.
  """
  if cfg.history_length > 1 and cfg.actor_obs != "proprio":
    raise RuntimeError(
      "history_length > 1 requires actor_obs='proprio' (--runner.actor-obs proprio)"
    )

  obs, _ = env.reset()
  num_full_state, num_goals = unpack_obs_dims(obs)
  num_actions = env.num_actions

  print(f"[INFO] State Dim: {num_full_state}, Goal Dim: {num_goals}")

  sim_context = SimContext.from_env(env.unwrapped)
  sim_ctx_dim = sim_context.output_dim
  print(
    f"[INFO] Sim Context: {sim_ctx_dim} dim ({[s.name for s in sim_context.specs]})"
  )

  default_joint_pos = env.unwrapped.scene["robot"].data.default_joint_pos[0].to(device)
  representation = create_representation(
    cfg.representation,
    num_full_state,
    num_actions,
    env.unwrapped.step_dt,
    env.unwrapped.cfg.decimation,
    default_joint_pos,
    actor_obs_mode=cfg.actor_obs,
    actor_goal_pos=cfg.actor_goal_pos,
  ).to(device)

  representation.bind(env.unwrapped, sim_context)

  print(
    f"[INFO] Representation: {cfg.representation} "
    f"(full={representation.full_state_dim}, rep={representation.rep_state_dim}, "
    f"pred={representation.prediction_dim})"
  )

  terrain = critic_terrain = probe = None
  motion_cmd = env.unwrapped.command_manager.get_term("motion")
  if isinstance(motion_cmd, TerrainMotionCommand):
    probe = TerrainProbe(env.unwrapped, motion_cmd.terrain_table)
    kinds: dict[str, TerrainFeatures] = {"probes": probe}
    if "height-map" in (cfg.wm_terrain_kind, cfg.critic_terrain_kind):
      kinds["height-map"] = HeightMap(env.unwrapped, motion_cmd.terrain_table)
    terrain = kinds[cfg.wm_terrain_kind]
    critic_terrain = kinds[cfg.critic_terrain_kind]
    print(
      f"[INFO] Terrain: world model reads {cfg.wm_terrain_kind} ({terrain.dim} dim), "
      f"critic reads {cfg.critic_terrain_kind} ({critic_terrain.dim} dim), "
      f"{probe.num_points} probe points, {motion_cmd.terrain_table.shape[0]} terrains"
    )

  action_scale, action_offset = extract_action_scale_offset(env)
  dynamics = Dynamics(
    representation,
    num_actions,
    sim_ctx_dim,
    action_scale,
    action_offset,
    hidden_dims=cfg.dynamics_hidden_dims,
    terrain_dim=(terrain.dim if terrain is not None and cfg.wm_terrain_features else 0),
    delayed=sim_context.find("action_delay") is not None,
  ).to(device)

  return WorldModel(
    representation=representation,
    dynamics=dynamics,
    sim_context=sim_context,
    num_goals=num_goals,
    num_actions=num_actions,
    terrain=terrain,
    critic_terrain=critic_terrain,
    probe=probe,
  )


def build_actor(
  cfg: SuperVisualMimicRunnerCfg, wm: WorldModel, device: str, env=None
) -> MultiEncoderAE:
  """Actor sized by ``cfg``; the resolved task specs live on ``actor.task_specs``.
  The vision task reads its camera and commands from ``env``."""
  representation = wm.representation
  obs_dim = (
    representation.rep_state_dim
    if cfg.actor_obs == "rep_state"
    else representation.proprio_obs_dim(wm.num_actions)
  )
  task_specs = resolve_task_specs(
    cfg.tasks,
    representation,
    wm.num_goals,
    device,
    env=env.unwrapped if env is not None else None,
  )
  # The config lists every task; one that is not enabled may only sit at zero.
  names = {ts.name for ts in task_specs}
  slot_mix = {k: v for k, v in cfg.slot_mix.items() if k in names or v != 0.0}
  return MultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=task_specs,
    slot_mix=slot_mix,
    latent_dim=cfg.latent_dim,
    hidden_dims=cfg.actor_hidden_dims,
    latent_bc_weight=cfg.latent_bc_weight,
    history_length=cfg.history_length,
  ).to(device)


def load_wandb_checkpoint(wandb_run_path: str, wm: WorldModel, device: str) -> None:
  """Warm-start ``wm`` from another W&B run's world-model bundle."""
  print(f"[INFO] Loading World Model from W&B: {wandb_run_path}")
  run = wandb.Api().run(wandb_run_path)
  wm.load_bundle(
    torch.load(download_model_dir(run) / "world_model.pt", map_location=device)
  )


@dataclass
class SimReading:
  """What a runner reads of the simulated robots before a control step."""

  states: torch.Tensor
  """Full simulator state (B, full_state_dim)."""
  sensor: torch.Tensor
  """The simulator's proprioception, without noise."""
  motion_times: torch.Tensor
  rep_state: torch.Tensor
  aux_state: torch.Tensor
  sim_ctx: torch.Tensor
  actor_td: TensorDict
  """The actor's input: sensor history and the goal of every active task."""


class Ratio:
  def __init__(self, ratio: float) -> None:
    self._ratio = ratio
    self._prev: int | None = None

  def __call__(self, step: int) -> int:
    step = int(step)
    if self._ratio == 0:
      return 0
    if self._ratio < 0:
      return 1
    if self._prev is None:
      self._prev = step
      return 1
    repeats = int((step - self._prev) * self._ratio)
    self._prev += repeats / self._ratio
    return repeats


class BaseRunner[CfgT: BaseRunnerCfg]:
  """Base class with shared initialization for all runners.

  Handles: env dimension extraction, representation creation, world model
  setup, replay buffer, action manager, and logger. Subclasses implement
  ``_init_policy()`` for their specific policy setup.
  """

  _terrain: TerrainFeatures | None = None
  _critic_terrain: TerrainFeatures | None = None
  """Terrain features of the world model; None on flat ground."""
  _delayed_action: DelayedJointPositionAction | None = None
  """The action term of a task whose joint targets reach the motors late."""

  cfg: CfgT

  def __init__(
    self,
    env,
    cfg: CfgT,
    task_id: str,
    recipe: str = "custom",
    device: str = "cuda:0",
  ):
    self.env = env
    self.cfg = cfg
    self.task_id = task_id
    self.recipe = recipe
    """Name of the recipe the run was started from (see ``recipes.py``)."""
    self.device = device
    self.log_dir: Path | None = None
    """This run's directory, once ``run()`` has made it."""

    self._init_common()
    self._init_policy()

    self.logger = Logger(
      run_name=cfg.run_name,
      num_envs=env.num_envs,
      max_episode_length=env.max_episode_length,
      device=device,
      groups=self._env_groups(),
    )

  def _env_groups(self) -> dict[str, tuple[int, int]]:
    """Named ranges of envs whose episodes are also logged on their own."""
    return {}

  def _init_common(self) -> None:
    wm = build_world_model(self.cfg, self.env, self.device)
    self._wm = wm
    self._representation = wm.representation
    self._dynamics = wm.dynamics
    self._sim_context = wm.sim_context
    self._terrain = wm.terrain
    self._critic_terrain = wm.critic_terrain
    self._num_goals = wm.num_goals
    self._num_actions = wm.num_actions

    if self.cfg.wandb_run_path is not None:
      load_wandb_checkpoint(self.cfg.wandb_run_path, wm, self.device)

    self.action_manager = self.env.unwrapped.action_manager
    if self._dynamics.delayed:
      term = self.action_manager.get_term(self.action_manager.active_terms[0])
      assert isinstance(term, DelayedJointPositionAction)
      self._delayed_action = term
    self.motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    self.motion = self.motion_cmd.motion

    self.replay_buffer = ReplayBuffer(
      schema=self._buffer_schema(),
      buffer_size=self.cfg.buffer_size,
      num_envs=self.env.num_envs,
      device=self.device,
    )
    self.world_model_learner = WorldModelLearner(
      self._dynamics,
      self._representation,
      self.cfg.wm,
      device=self.device,
      terrain=self._terrain,
    )

    self._pending_norm_updates: list[tuple] = []
    self._sim_history: torch.Tensor | None = None

  def _seed_sim_history(self) -> None:
    """Seed the real-sim obs-history ring with the noised current sensor."""
    if self.cfg.history_length == 1:
      return
    seed = self._representation.add_proprio_noise(
      self.env.get_observations()["actor"].to(self.device)
    )
    self._sim_history = seed.unsqueeze(1).repeat(1, self.cfg.history_length, 1)

  def _collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
    """The ``(B, history_length, sensor_dim)`` window for a real-sim actor step.
    history_length > 1 needs ``_seed_sim_history()`` first."""
    if self.cfg.history_length == 1:
      return sensor.unsqueeze(1)
    assert self._sim_history is not None
    return self._sim_history

  def _advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
    """Append the noised next sensor; rows whose episode just reset repeat that
    single realization, matching the warm-start padding."""
    if self.cfg.history_length == 1:
      return
    assert self._sim_history is not None
    next_sensor = self._representation.add_proprio_noise(next_actor)
    shifted = torch.cat([self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
    reset = dones.bool().view(-1, 1, 1)
    self._sim_history = torch.where(reset, next_sensor.unsqueeze(1), shifted)

  def _policy_input_dims(self) -> tuple[int, int]:
    """Compute actor and critic input dimensions from the representation."""
    actor_dim = self._representation.actor_obs_dim(
      self._num_actions, self._num_goals, self.cfg.history_length
    )
    critic_dim = (
      self._representation.rep_state_dim
      + self._num_goals
      + self._sim_context.output_dim
      + (self._critic_terrain.dim if self._critic_terrain is not None else 0)
    )
    return actor_dim, critic_dim

  def _build_mlp(
    self,
    name: str,
    input_dim: int,
    output_dim: int,
    hidden_dims: tuple[int, ...],
    **kwargs: object,
  ) -> nn.Module:
    """Build an MLPModel with input obs normalization."""
    obs = TensorDict(
      {name: torch.zeros(1, input_dim, device=self.device)},
      batch_size=[1],
      device=self.device,
    )
    return MLPModel(
      obs=obs,
      obs_groups={name: [name]},
      obs_set=name,
      output_dim=output_dim,
      hidden_dims=hidden_dims,
      obs_normalization=True,
      **kwargs,
    ).to(self.device)

  def _create_wm_env(self, batch_size: int) -> MotionTrackingEnv:
    """Create a :class:`MotionTrackingEnv` bound to this runner's world model and buffer."""
    return MotionTrackingEnv(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      batch_size=batch_size,
      replay_buffer=self.replay_buffer,
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
      device=self.device,
      terrain=self._terrain,
      critic_terrain=self._critic_terrain,
    )

  @property
  def _stores_actor_obs(self) -> bool:
    """The buffer carries the real sensor only for its sole reader, the
    history warm-start (``WorldModelEnv.sample_initial_states``)."""
    return (
      self._representation.actor_obs_mode == "proprio" and self.cfg.history_length > 1
    )

  def _buffer_schema(self) -> dict[str, FieldSpec]:
    """Override to customize the replay buffer schema (e.g. extra fields)."""
    schema = {
      "state": FieldSpec(self._representation.full_state_dim),
      "action": FieldSpec(self._num_actions),
      "prev_action": FieldSpec(self._num_actions),
      "motion_time": FieldSpec(dtype=torch.long),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
    }
    if self._stores_actor_obs:
      schema["actor_obs"] = FieldSpec(
        self._representation.proprio_obs_dim(self._num_actions)
      )
    schema["sim_ctx"] = FieldSpec(self._sim_context.output_dim)
    if self._terrain is not None:
      schema["terrain_id"] = FieldSpec(dtype=torch.long)
    if self._delayed_action is not None:
      # The raw action whose target the motors follow until ``action`` takes
      # effect. It is ``prev_action`` but for an episode's first step.
      schema["held_action"] = FieldSpec(self._num_actions)
    return schema

  def _init_policy(self) -> None:
    """Subclasses implement this to create their policy learner."""
    raise NotImplementedError

  def _step_and_store(
    self,
    actions: torch.Tensor,
    curr_states: torch.Tensor,
    actor_td: TensorDict | None = None,
    extra_fields: dict[str, torch.Tensor] | None = None,
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
    """Step the env and write the transition to the replay buffer.

    When given, ``actor_td`` is queued for the actor-normalizer update.
    """
    motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    motion_times = motion_cmd.time_steps.clone()

    raw_actions = actions.detach().clone()
    prev_action = self.action_manager.action.clone()
    held_action = (
      None if self._delayed_action is None else self._delayed_action.held_action()
    )

    next_obs, rewards, dones, extras = self.env.step(actions)

    truncated = extras.get(
      "time_outs",
      torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device),
    )
    terminated = dones.bool() & ~truncated

    fields: dict[str, torch.Tensor] = {
      "state": curr_states,
      "action": raw_actions,
      "prev_action": prev_action,
      "motion_time": motion_times,
      "terminated": terminated,
      "truncated": truncated,
    }
    if held_action is not None:
      fields["held_action"] = held_action
    if extra_fields:
      fields.update(extra_fields)
    self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))

    if actor_td is not None:
      self._pending_norm_updates.append(
        (
          curr_states.clone(),
          raw_actions.clone(),
          actor_td.detach().clone(),
        )
      )
    return next_obs, rewards, dones, extras

  def _flush_normalization(self) -> None:
    """Apply queued normalizer updates. Call outside ``inference_mode()``."""
    if not self._pending_norm_updates:
      return
    states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
    self.world_model_learner.update_normalization(torch.cat(states), torch.cat(actions))
    self._update_actor_normalization(actor_inputs)
    self._pending_norm_updates.clear()

  def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
    """Subclasses override to update the actor obs normalizer."""
    raise NotImplementedError

  def _create_log_dir(self, *extra_parts: str) -> Path:
    """Create and return a timestamped log directory that is this run's alone."""
    parent = Path("logs", self.task_id, *extra_parts)
    parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # Two runs that are started together reach this line in the same second;
    # sharing a directory, each would overwrite the other's checkpoints.
    for suffix in chain([""], (f"-{n}" for n in count(2))):
      log_dir = parent / f"{timestamp}{suffix}"
      try:
        log_dir.mkdir()
        break
      except FileExistsError:
        continue
    print(f"[INFO] Logging to {log_dir}")
    write_run_file(log_dir, self.recipe, self.task_id, self.cfg)
    self.log_dir = log_dir
    return log_dir

  def _init_wandb(self, log_dir: Path, name_suffix: str = "") -> None:
    """Open the W&B run. Without a W&B login the run trains without it."""
    wandb_config = {
      "recipe": self.recipe,
      "task": self.task_id,
      "env_cfg": asdict(self.env.cfg),
      "runner_cfg": asdict(self.cfg),
    }

    mode = None
    if "WANDB_MODE" not in os.environ and not wandb.api.api_key:
      print(
        "[INFO] No Weights & Biases login found: training without it. Run"
        " `uv run wandb login` to log runs there."
      )
      mode = "disabled"
    default_name = f"{self.task_id}{name_suffix}-{log_dir.name}"
    wandb.init(
      project=self.cfg.wandb_project,
      name=self.cfg.run_name or default_name,
      config=wandb_config,
      mode=mode,
    )

  def _cleanup(self) -> None:
    """Mark the run as finished, close the environment and finish the W&B run."""
    if self.log_dir is not None:
      write_run_file(self.log_dir, self.recipe, self.task_id, self.cfg, finished=True)
    env_close_fn = getattr(self.env, "close", None)
    if env_close_fn:
      env_close_fn()
    wandb.finish()


class SuperVisualMimicRunner(BaseRunner[SuperVisualMimicRunnerCfg]):
  """Trains WM + multi-encoder actor end-to-end via BPTT/AC.

  Slots are contiguous blocks of the env batch; each block routes through its
  task's encoder. Motion-tracking reward is the only reward path; tasks differ
  only in what goal modality their encoder consumes.
  """

  def _init_policy(self) -> None:
    actor = build_actor(self.cfg, self._wm, self.device, env=self.env)
    self._active_task_specs = [
      ts for ts in actor.task_specs if self.cfg.slot_mix.get(ts.name, 0.0) > 0.0
    ]
    names = [ts.name for ts in actor.task_specs]
    self._sim_slots = dict(
      zip(names, actor.slot_ranges(self.env.num_envs), strict=True)
    )
    # What the sensors of a sensed goal read of the simulated robots, and the
    # envs whose episode began on the last step.
    self._sim_feed = make_sensor_feed(self._active_task_specs)
    self._sim_restarted: torch.Tensor | None = None

    print("[INFO] Sim slot ranges:")
    for ts in actor.task_specs:
      lo, hi = self._sim_slots[ts.name]
      print(f"  {ts.name}: [{lo}, {hi}) — goal_dim={ts.goal_dim}")
    _, critic_input_dim = self._policy_input_dims()
    critic = build_mlp(
      critic_input_dim,
      self.cfg.critic_hidden_dims,
      output_dim=1,
    ).to(self.device)

    policy_cfg = self.cfg.policy

    self.wm_env = MultiTaskWorldModelEnv(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      batch_size=policy_cfg.batch_size,
      replay_buffer=self.replay_buffer,
      task_specs=self._active_task_specs,
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
      device=self.device,
      terrain=self._terrain,
      critic_terrain=self._critic_terrain,
      slots=dict(zip(names, actor.slot_ranges(policy_cfg.batch_size), strict=True)),
    )
    if self.cfg.init_from is not None:
      self._load_initial_weights(actor, critic)
    if torch.cuda.is_available():
      self.wm_env.step = torch.compile(self.wm_env.step)
      self.wm_env.reset = torch.compile(self.wm_env.reset)

    self._configure_reset_sampling()

    if isinstance(policy_cfg, PpoPolicyLearnerCfg):
      self.policy_learner = PpoPolicyLearner(
        actor, critic, self.wm_env, policy_cfg, device=self.device
      )
    elif isinstance(policy_cfg, ActorCriticPolicyLearnerCfg):
      self.policy_learner = ActorCriticPolicyLearner(
        actor, critic, self.wm_env, policy_cfg, device=self.device
      )
    else:
      self.policy_learner = BpttPolicyLearner(
        actor, self.wm_env, policy_cfg, device=self.device
      )

  def _load_initial_weights(self, actor: MultiEncoderAE, critic: nn.Module) -> None:
    """Start from the checkpoint in ``cfg.init_from``."""
    assert self.cfg.init_from is not None
    source = Path(self.cfg.init_from).expanduser()

    def load(name: str) -> dict:
      return torch.load(source / name, map_location=self.device)

    self._wm.load_bundle(load("world_model.pt"))
    missing, unexpected = actor.load_state_dict(load("actor.pt"), strict=False)
    if unexpected:
      raise RuntimeError(f"{source} has actor weights this run lacks: {unexpected}")
    critic.load_state_dict(load("critic.pt"))
    fresh = sorted({".".join(key.split(".")[:2]) for key in missing})
    print(f"[INFO] Initialized from {source}; fresh actor parts: {fresh or 'none'}")

  def _env_groups(self) -> dict[str, tuple[int, int]]:
    if len(self._active_task_specs) < 2:
      return {}
    return {ts.name: self._sim_slots[ts.name] for ts in self._active_task_specs}

  def _build_sim_obs_td(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    sim_actor_obs: torch.Tensor,
    motion_times: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> TensorDict:
    proprio = self.cfg.actor_obs == "proprio"
    sensor = self._representation.compute_actor_sensor(
      rep_state,
      sim_ctx,
      aux_state=aux_state,
      sim_actor_obs=sim_actor_obs if proprio else None,
      noisy=proprio,
    )
    if self._sim_feed is not None:
      self._sim_feed.advance(
        aux_state, self._representation.joint_pos(rep_state), self._sim_restarted
      )
    goals = build_task_goals(
      self._active_task_specs,
      self._sim_slots,
      self.motion,
      motion_times,
      aux_state,
      self._sim_feed,
      self.motion_cmd.terrain_ids if self._terrain is not None else None,
    )
    return build_actor_obs_td(goals, self._collection_history(sensor))

  def _configure_reset_sampling(self) -> None:
    self._sampler: ReturnSampler | None = None
    env_mode = self.motion_cmd.cfg.sampling_mode
    expected = (
      "external" if self.cfg.sampling_mode == "return" else self.cfg.sampling_mode
    )
    if env_mode != expected:
      raise RuntimeError(
        f"runner sampling_mode='{self.cfg.sampling_mode}' needs the motion command "
        f"in '{expected}' mode but the env was built with '{env_mode}'; resolve it "
        "into the env cfg before env creation ('external' also needs an mjlab with "
        "MotionCommand external-mode support)"
      )
    if self.cfg.sampling_mode != "return":
      return
    self._sampler = ReturnSampler(
      cfg=self.cfg.return_sampler,
      bin_count=self.motion_cmd.bin_count,
      frame_count=self.motion.time_step_total,
      num_envs=self.env.num_envs,
      max_step_reward=self.wm_env.max_step_reward,
      device=self.device,
    )

  def _read_sim(self) -> SimReading:
    """Read the simulated robots before a control step. Call once a step: it
    moves the sensors of a sensed goal on by one state."""
    obs = self.env.get_observations()
    states = obs["full_state"].to(self.device)
    sensor = obs["actor"].to(self.device)

    # Pre-step frames; env.step() advances time_steps in place.
    motion_times = self.motion_cmd.time_steps.to(self.device).clone()

    rep_state = self._representation.represent(states)
    aux_state = self._representation.extract_aux_state(states)
    sim_ctx = self._sim_context.read(self.env.unwrapped)
    actor_td = self._build_sim_obs_td(
      rep_state, aux_state, sensor, motion_times, sim_ctx
    )
    return SimReading(
      states=states,
      sensor=sensor,
      motion_times=motion_times,
      rep_state=rep_state,
      aux_state=aux_state,
      sim_ctx=sim_ctx,
      actor_td=actor_td,
    )

  def _act_in_sim(
    self, reading: SimReading, actions: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply ``actions`` to the robots of ``reading`` and book the step: replay
    buffer, sensor history, episode log, reset sampling. Returns the reward and
    whether each robot's episode ended and, if so, by running out of time."""
    extra_fields = {"sim_ctx": reading.sim_ctx}
    if self._stores_actor_obs:
      extra_fields["actor_obs"] = reading.sensor
    if self._terrain is not None:
      # Read before the step: a reset during it moves the env to a new terrain.
      extra_fields["terrain_id"] = self.motion_cmd.terrain_ids.clone()

    next_obs, rewards, dones, extras = self._step_and_store(
      actions,
      reading.states,
      actor_td=reading.actor_td,
      extra_fields=extra_fields,
    )
    self._advance_sim_history(next_obs["actor"].to(self.device), dones)
    self._sim_restarted = dones.to(self.device).bool()
    manager = self.env.unwrapped.termination_manager
    terminated = manager.terminated
    self.logger.process_env_step(rewards, terminated, extras)
    truncated = manager.time_outs.to(self.device, torch.bool)

    if self._sampler is not None:
      # A failure on a step that also times out counts as the time-out.
      clip_end = manager.get_term("motion_end").to(self.device, torch.bool)
      weights = self._sampler.record(
        reading.motion_times,
        rewards,
        terminated.to(self.device, torch.bool) & ~truncated,
        clip_end,
        truncated & ~clip_end,
      )
      if weights is not None:
        self.motion_cmd.set_sampling_distribution(weights)
    return rewards, self._sim_restarted, truncated

  def step(self) -> int:
    with torch.inference_mode():
      reading = self._read_sim()
      actions = self.policy_learner.explore(self.policy_learner.actor(reading.actor_td))
      self._act_in_sim(reading, actions)

    self._flush_normalization()
    return self.env.num_envs

  def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
    self.policy_learner.actor.train()
    for actor_td in actor_inputs:
      self.policy_learner.actor.update_normalization(actor_td)

  def _save_weights(self, directory: Path) -> list[str]:
    """Write the world model, the actor and the critic, if there is one, to
    ``directory``: what ``evaluate.py`` and ``init_from`` read."""
    files = {
      "world_model.pt": self._wm.bundle(),
      "actor.pt": self.policy_learner.actor.state_dict(),
    }
    critic = getattr(self.policy_learner, "critic", None)
    if critic is not None:
      files["critic.pt"] = critic.state_dict()
    for name, state in files.items():
      torch.save(state, directory / name)
    return [str(directory / name) for name in files]

  def _save_snapshot(self, log_dir: Path, iteration: int) -> None:
    """Keep this iteration's weights if it is one ``snapshot_interval`` asks for."""
    interval = self.cfg.snapshot_interval
    if interval <= 0 or iteration % interval != 0:
      return
    snapshot = log_dir / "snapshots" / str(iteration)
    snapshot.mkdir(parents=True, exist_ok=True)
    self._save_weights(snapshot)
    # How long the run took to get here, start-up included: what a score of this
    # snapshot is plotted against.
    info = {"iteration": iteration, "elapsed_seconds": time.time() - _PROCESS_START}
    (snapshot / "info.json").write_text(json.dumps(info))

  def run(self) -> None:
    log_dir = self._create_log_dir()
    self._init_wandb(log_dir)

    self.env.reset()
    self._seed_sim_history()

    print(f"[INFO] Starting training loop for {self.cfg.max_iterations} iterations...")

    should_train = Ratio(
      self.env.num_envs
      / self.cfg.wm.num_batches
      / self.cfg.wm.batch_size
      / self.cfg.wm.horizon
      * self.cfg.replay_ratio
    )

    num_collected_steps = 0
    start_time = time.time()
    wm_learn_time = 0.0
    policy_learn_time = 0.0
    loss_dict: dict[str, torch.Tensor] = {}
    log_count = 0
    uploader = ThreadPoolExecutor(max_workers=1)
    upload: Future | None = None

    for step in range(self.cfg.max_iterations):
      num_collected_steps += self.step()

      for _ in range(should_train(step)):
        if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
          continue

        data = (
          self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
          for _ in range(self.cfg.wm.num_batches)
        )

        start_wm_time = time.time()
        wm_logs = self.world_model_learner.update(data)
        wm_learn_time += time.time() - start_wm_time

        start_policy_time = time.time()
        policy_logs = self.policy_learner.update()
        policy_learn_time += time.time() - start_policy_time

        loss_dict.update(wm_logs)
        loss_dict.update(policy_logs)

      if step % self.cfg.log_interval == 0:
        elapsed_time = time.time() - start_time
        total_train_time = wm_learn_time + policy_learn_time
        collect_time = elapsed_time - total_train_time

        self.logger.log(
          it=log_count,
          total_it=self.cfg.max_iterations // self.cfg.log_interval,
          collect_time=collect_time,
          wm_learn_time=wm_learn_time,
          policy_learn_time=policy_learn_time,
          loss_dict=loss_dict,
          num_collected_steps=num_collected_steps,
        )

        log_count += 1
        start_time = time.time()
        wm_learn_time = 0
        policy_learn_time = 0
        num_collected_steps = 0

      self._save_snapshot(log_dir, step)
      if step % self.cfg.save_interval == 0:
        assert wandb.run is not None  # _init_wandb ran before the loop
        # The previous version must be logged before its files are overwritten.
        if upload is not None:
          upload.result()
        checkpoint_files = self._save_weights(log_dir)
        # Skip ONNX export on huge datasets.
        if (
          self._representation.actor_obs_mode == "proprio"
          and self.motion.time_step_total <= 15_000
        ):
          checkpoint_files += export_actor_as_onnx(
            actor=self.policy_learner.actor,
            env=self.env.unwrapped,
            path=str(log_dir),
            run_name=wandb.run.name,
            term_widths=self._representation.proprio_term_widths(self._num_actions),
          )
        upload = uploader.submit(log_model_artifact, checkpoint_files)

    uploader.shutdown()
    self._cleanup()
