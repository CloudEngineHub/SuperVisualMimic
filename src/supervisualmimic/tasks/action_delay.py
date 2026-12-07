"""Joint targets that reach the motors late.

On the robot a joint target takes a few milliseconds to act: the policy's
inference, the bus, the motor driver's cycle. ``DelayedJointPositionAction``
gives every robot a lag of whole physics steps. For that many physics steps of
a control step the motors still follow the target of the control step before,
then the new one; a lag of ``decimation`` is a whole control step. The lag is
drawn once an episode by the ``draw_action_lag`` event.

An episode's first action has no target before it. Until it arrives the motors
hold the pose the episode starts in, as mjlab's own delayed actuators do.

The world model reads the lag through ``sim_context.ActionDelaySpec`` and the
target still in force through ``held_action``, so a transition stays a function
of what the model is given.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.managers.event_manager import EventTermCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

DELAY_EVENT = "action_delay"
"""The event whose lag the world model reads (``sim_context.ActionDelaySpec``)."""


@dataclass(kw_only=True)
class DelayedJointPositionActionCfg(JointPositionActionCfg):
  """Joint position control whose targets arrive ``lag`` physics steps late."""

  def build(self, env: ManagerBasedRlEnv) -> DelayedJointPositionAction:
    return DelayedJointPositionAction(self, env)


class DelayedJointPositionAction(JointPositionAction):
  def __init__(self, cfg: DelayedJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    if cfg.clip is not None:
      # ``held_action`` gives a target as the raw action that commands it.
      raise ValueError("a delayed action cannot be clipped")
    self.lag = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    """Physics steps by which each robot's targets are late."""
    self._held = torch.zeros_like(self._raw_actions)
    # Robots whose episode has had no action yet.
    self._fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
    self._substep = 0

  def held_action(self) -> torch.Tensor:
    """The target in force until the next action takes effect, as the raw action
    that commands it: the last action, or at the start of an episode the pose
    the robot is in. Read it before the env steps."""
    bias = self._entity.data.encoder_bias[:, self._target_ids]
    pose = self._entity.data.joint_pos[:, self._target_ids] + bias
    resting = (pose - self._offset) / self._scale
    return torch.where(self._fresh.unsqueeze(-1), resting, self._raw_actions)

  def process_actions(self, actions: torch.Tensor) -> None:
    self._held = self.held_action()
    super().process_actions(actions)
    self._fresh[:] = False
    self._substep = 0

  def apply_actions(self) -> None:
    """Called once a physics step: the held target while the new one is under way."""
    late = (self._substep < self.lag).unsqueeze(-1)
    held = self._held * self._scale + self._offset
    command = torch.where(late, held, self._processed_actions)
    bias = self._entity.data.encoder_bias[:, self._target_ids]
    self._entity.set_joint_position_target(command - bias, joint_ids=self._target_ids)
    self._substep += 1

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self._fresh[slice(None) if env_ids is None else env_ids] = True


def draw_action_lag(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  lag_range: tuple[int, int],
  action_name: str = "joint_pos",
) -> None:
  """Reset event: draw how many physics steps late the joint targets of the
  episodes starting in ``env_ids`` arrive, uniformly from ``lag_range``
  (both ends included)."""
  term = env.action_manager.get_term(action_name)
  if not isinstance(term, DelayedJointPositionAction):
    raise TypeError(f"action '{action_name}' is not a DelayedJointPositionAction")
  low, high = lag_range
  if not 0 <= low <= high <= env.cfg.decimation:
    raise ValueError(
      f"lag_range {lag_range} has to lie within one control step "
      f"(0 to {env.cfg.decimation} physics steps)"
    )
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  term.lag[env_ids] = torch.randint(low, high + 1, (len(env_ids),), device=env.device)


def delay_actions(
  cfg: ManagerBasedRlEnvCfg,
  lag_range: tuple[int, int],
  event: str = DELAY_EVENT,
  action_name: str = "joint_pos",
) -> None:
  """Make the joint targets of ``cfg`` arrive late by a lag drawn from
  ``lag_range`` each episode. Under any other ``event`` name than
  ``DELAY_EVENT`` the world model is not told: a test of a policy that was
  trained without delay."""
  plain = cfg.actions[action_name]
  if not isinstance(plain, DelayedJointPositionActionCfg):
    cfg.actions[action_name] = DelayedJointPositionActionCfg(
      **{f.name: getattr(plain, f.name) for f in fields(plain)}
    )
  cfg.events[event] = EventTermCfg(
    func=draw_action_lag,
    mode="reset",
    params={"lag_range": tuple(lag_range), "action_name": action_name},
  )
