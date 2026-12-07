"""Tests for supervisualmimic.tasks.action_delay and the world model's delayed input."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from supervisualmimic.models import Dynamics
from supervisualmimic.sim_context import ActionDelaySpec
from supervisualmimic.tasks.action_delay import (
  DelayedJointPositionAction,
  draw_action_lag,
)

NUM_ENVS, NUM_JOINTS, DECIMATION = 3, 2, 4
SCALE, OFFSET = 0.5, 0.1


def _term(joint_pos: torch.Tensor, bias: float = 0.0):
  """A delayed action over a stand-in entity that records the targets it is set."""
  term = DelayedJointPositionAction.__new__(DelayedJointPositionAction)
  sent: list[torch.Tensor] = []
  entity = SimpleNamespace(
    data=SimpleNamespace(
      encoder_bias=torch.full((NUM_ENVS, NUM_JOINTS), bias), joint_pos=joint_pos
    ),
    set_joint_position_target=lambda target, joint_ids: sent.append(target.clone()),
  )
  term._entity = entity
  term._target_ids = torch.arange(NUM_JOINTS)
  term._raw_actions = torch.zeros(NUM_ENVS, NUM_JOINTS)
  term._processed_actions = torch.zeros(NUM_ENVS, NUM_JOINTS)
  term._scale, term._offset = SCALE, torch.full((NUM_ENVS, NUM_JOINTS), OFFSET)
  term.cfg = SimpleNamespace(clip=None)
  term.lag = torch.zeros(NUM_ENVS, dtype=torch.long)
  term._held = torch.zeros(NUM_ENVS, NUM_JOINTS)
  term._fresh = torch.ones(NUM_ENVS, dtype=torch.bool)
  term._substep = 0
  return term, sent


def _control_step(term, sent, action: torch.Tensor) -> torch.Tensor:
  """Targets (decimation, envs, joints) the motors get over one control step."""
  del sent[:]
  term.process_actions(action)
  for _ in range(DECIMATION):
    term.apply_actions()
  return torch.stack(sent)


def test_a_lag_holds_the_previous_target_for_that_many_physics_steps():
  term, sent = _term(torch.zeros(NUM_ENVS, NUM_JOINTS))
  term.lag[:] = torch.tensor([0, 1, 4])
  first, second = (
    torch.full((NUM_ENVS, NUM_JOINTS), 1.0),
    torch.full((NUM_ENVS, NUM_JOINTS), -2.0),
  )
  _control_step(term, sent, first)
  targets = _control_step(term, sent, second)
  old, new = first * SCALE + OFFSET, second * SCALE + OFFSET
  for env, lag in enumerate([0, 1, 4]):
    assert torch.equal(targets[:lag, env], old[env].expand(lag, -1))
    assert torch.equal(targets[lag:, env], new[env].expand(DECIMATION - lag, -1))


def test_an_episode_starts_holding_the_pose_it_starts_in():
  pose = torch.tensor([[0.3, -0.2]]).expand(NUM_ENVS, -1).clone()
  term, sent = _term(pose, bias=0.01)
  term.lag[:] = 2
  # The held target as the world model is given it, read before the step.
  held = term.held_action()
  assert torch.allclose(held * SCALE + OFFSET, pose + 0.01)
  action = torch.full((NUM_ENVS, NUM_JOINTS), 1.0)
  targets = _control_step(term, sent, action)
  # The motors' target is the pose itself: the encoder's bias cancels.
  assert torch.allclose(targets[:2], pose.expand(2, -1, -1), atol=1e-6)
  assert torch.allclose(targets[2:], (action * SCALE + OFFSET - 0.01).expand(2, -1, -1))
  # From then on the held action is the last one, until an episode restarts.
  assert torch.equal(term.held_action(), action)
  term._raw_actions = action.clone()
  term.reset(torch.tensor([1]))
  held = term.held_action()
  assert torch.equal(held[0], action[0])
  assert torch.allclose(held[1] * SCALE + OFFSET, pose[1] + 0.01)


def test_the_lag_is_drawn_per_episode_within_its_range():
  term, _ = _term(torch.zeros(NUM_ENVS, NUM_JOINTS))
  manager = MagicMock()
  manager.get_term.return_value = term
  env = SimpleNamespace(
    action_manager=manager,
    cfg=SimpleNamespace(decimation=DECIMATION),
    num_envs=NUM_ENVS,
    device="cpu",
  )
  draw_action_lag(env, torch.tensor([0, 2]), lag_range=(3, 3))
  assert term.lag.tolist() == [3, 0, 3]
  seen = set()
  for _ in range(200):
    draw_action_lag(env, None, lag_range=(0, 4))
    seen |= set(term.lag.tolist())
  assert seen == {0, 1, 2, 3, 4}
  with pytest.raises(ValueError):
    draw_action_lag(env, None, lag_range=(0, DECIMATION + 1))
  manager.get_term.return_value = object()
  with pytest.raises(TypeError):
    draw_action_lag(env, None, lag_range=(0, 1))


def test_the_sim_context_reads_the_lag():
  term, _ = _term(torch.zeros(NUM_ENVS, NUM_JOINTS))
  term.lag[:] = torch.tensor([0, 2, 4])
  manager = MagicMock()
  manager.get_term.return_value = term
  event = SimpleNamespace(params={"lag_range": (0, 4), "action_name": "joint_pos"})
  env = SimpleNamespace(
    cfg=SimpleNamespace(events={"action_delay": event}), action_manager=manager
  )
  spec = ActionDelaySpec()
  assert spec.bind(env) == [(0.0, 4.0)]
  assert spec.read(env).tolist() == [[0.0], [2.0], [4.0]]


def _dynamics(delayed: bool) -> Dynamics:
  representation = SimpleNamespace(
    rep_state_dim=5,
    prediction_dim=5,
    dt=0.02,
    apply_prediction=lambda aux, rep, prediction, dt: (aux, rep + prediction),
  )
  return Dynamics(
    representation,
    num_actions=NUM_JOINTS,
    sim_ctx_dim=1,
    action_scale=torch.ones(1, NUM_JOINTS),
    action_offset=torch.zeros(1, NUM_JOINTS),
    hidden_dims=(8,),
    delayed=delayed,
  )


def test_a_delayed_model_reads_the_held_action():
  torch.manual_seed(0)
  model = _dynamics(delayed=True)
  rep, aux = torch.randn(4, 5), torch.randn(4, 7)
  action, ctx = torch.randn(4, NUM_JOINTS), torch.randn(4, 1)
  held = torch.randn(4, NUM_JOINTS)
  _, one = model(rep, action, aux, ctx, held=held)
  _, other = model(rep, action, aux, ctx, held=held + 1.0)
  assert not torch.allclose(one, other)
  with pytest.raises(AssertionError):
    model(rep, action, aux, ctx)


def test_a_model_without_delay_keeps_its_input():
  model = _dynamics(delayed=False)
  assert model.mlp[0].in_features == 5 + NUM_JOINTS + 1
  assert _dynamics(delayed=True).mlp[0].in_features == 5 + 2 * NUM_JOINTS + 1
