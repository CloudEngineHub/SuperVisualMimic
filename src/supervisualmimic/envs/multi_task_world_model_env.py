"""Multi-task differentiable world model env for concurrent encoder training."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from tensordict import TensorDict

from supervisualmimic.envs.world_model_env import WorldModelEnv
from supervisualmimic.tasks.task_spec import (
  build_actor_obs_td,
  build_task_goals,
  make_sensor_feed,
)

if TYPE_CHECKING:
  from supervisualmimic.models import Dynamics
  from supervisualmimic.replay_buffer import ReplayBuffer
  from supervisualmimic.representations import StateRepresentation
  from supervisualmimic.tasks.task_spec import TaskSpec
  from supervisualmimic.terrain.features import TerrainFeatures


class MultiTaskWorldModelEnv(WorldModelEnv):
  """WM env for motion tracking with per-slot goal modalities.

  Reward is motion-tracking for every slot; tasks differ only in what
  ``goal_<name>`` key the actor's encoder consumes. ``get_observations``
  emits all per-task goal keys full-batch and the actor slices its own
  slot range. The obs-history ring (history_length > 1) lives in the base.

  ``task_specs`` are the tasks that drive robots. The motion task need not be
  one of them: a task that senses its goal trains on its own.
  """

  def __init__(
    self,
    dynamics: Dynamics,
    representation: StateRepresentation,
    env: Any,
    batch_size: int,
    replay_buffer: ReplayBuffer,
    task_specs: list[TaskSpec],
    history_length: int,
    termination_softness: float,
    device: str = "cpu",
    terrain: TerrainFeatures | None = None,
    slots: dict[str, tuple[int, int]] | None = None,
    critic_terrain: TerrainFeatures | None = None,
  ) -> None:
    self.task_specs = task_specs
    # Rows of the batch each task's encoder reads; a sensed goal needs them.
    self._slots = slots or {}
    # What the sensors of a sensed goal read of the imagined robot.
    self._feed = make_sensor_feed(task_specs)
    if self._feed is not None and self._feed.max_lag >= history_length:
      raise ValueError(
        f"a sensor {self._feed.max_lag} steps late needs a longer history than "
        f"{history_length}: a rollout starts from the states that led up to it"
      )
    super().__init__(
      dynamics=dynamics,
      representation=representation,
      env=env,
      batch_size=batch_size,
      replay_buffer=replay_buffer,
      history_length=history_length,
      termination_softness=termination_softness,
      device=device,
      terrain=terrain,
      critic_terrain=critic_terrain,
    )

  def _on_reset(self, batch: TensorDict) -> None:
    if self._feed is not None:
      # The sensors' past is the real states that led up to the sampled one.
      states = batch["state_window"]
      rep_states = self.representation.represent(states.flatten(0, 1))
      joints = self.representation.joint_pos(rep_states)
      self._feed.begin(
        self.representation.extract_aux_state(states),
        joints.unflatten(0, states.shape[:2]),
      )
    super()._on_reset(batch)

  def _compute_commands(self) -> None:
    if self._feed is not None:
      self._feed.advance(self.aux_state, self.representation.joint_pos(self.rep_state))
    super()._compute_commands()

  def _build_task_goals(self) -> None:
    # The motion task's goal is the actor goal already built in _update_goal; reuse it.
    rest = [ts for ts in self.task_specs if ts.name != "motion"]
    self._task_goal_obs: dict[str, torch.Tensor] = {}
    if len(rest) < len(self.task_specs):
      self._task_goal_obs["motion"] = self._actor_goal_obs
    goals = build_task_goals(
      rest,
      self._slots,
      self.motion,
      self.motion_times,
      self.aux_state,
      self._feed,
      self.terrain_ids if self.terrain is not None else None,
    )
    self._task_goal_obs.update({name: goal.clone() for name, goal in goals.items()})

  def get_observations(self) -> TensorDict:
    return build_actor_obs_td(
      self._task_goal_obs, self._sensor_history(), critic=self._critic_obs()
    )
