import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict

from supervisualmimic.learners.policy_learner import (
  PpoPolicyLearner,
  PpoPolicyLearnerCfg,
)
from supervisualmimic.learners.ppo import Ppo, PpoCfg, gae
from tests.test_policy_learner import _ConstantCritic, _DummyActor, _TwoStepEnv


class _ConstantActor(nn.Module):
  """Outputs one learned number whatever it observes."""

  def __init__(self):
    super().__init__()
    self.mean = nn.Parameter(torch.zeros(1))

  def forward(self, obs: TensorDict) -> torch.Tensor:
    return obs["x"] * 0.0 + self.mean


class _ZeroCritic(nn.Module):
  def __init__(self):
    super().__init__()
    self.bias = nn.Parameter(torch.zeros(1))

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return obs * 0.0 + self.bias


def _bandit_rollout(ppo: Ppo, rows: int, target: float) -> TensorDict:
  """One step each of ``rows`` robots rewarded for acting near ``target``."""
  obs = TensorDict({"x": torch.zeros(rows, 1)}, batch_size=[rows])
  with torch.no_grad():
    mean = ppo.actor(obs)
    actions = ppo.explore(mean)
    step = {
      "obs": obs,
      "reward": -(actions.squeeze(-1) - target).pow(2),
      "done": torch.ones(rows),
      **ppo.record(mean, actions, torch.zeros(rows, 1)),
    }
  return torch.stack([TensorDict(step, batch_size=[rows])])


def test_gae_matches_a_hand_computation():
  returns = gae(
    rewards=torch.tensor([[1.0], [1.0]]),
    values=torch.tensor([[0.5], [0.25]]),
    last_value=torch.tensor([2.0]),
    dones=torch.tensor([[0.0], [1.0]]),
    gamma=0.9,
    lam=0.8,
  )

  # The second step ends the episode: its return is its reward. The first adds
  # 0.9 * 0.25 - 0.5 and 0.9 * 0.8 of the second step's advantage 0.75.
  assert returns[1].item() == pytest.approx(1.0)
  assert returns[0].item() == pytest.approx(0.5 + 0.725 + 0.9 * 0.8 * 0.75)


def test_gae_discounts_the_future_by_the_chance_of_ending():
  returns = gae(
    rewards=torch.tensor([[1.0]]),
    values=torch.tensor([[0.0]]),
    last_value=torch.tensor([2.0]),
    dones=torch.tensor([[0.5]]),
    gamma=1.0,
    lam=1.0,
  )

  assert returns.item() == pytest.approx(1.0 + 0.5 * 2.0)


def test_ppo_moves_the_policy_towards_the_reward():
  torch.manual_seed(0)
  cfg = PpoCfg(lr=0.05, desired_kl=0.0, init_noise_std=0.5, entropy_coef=0.0)
  actor = _ConstantActor()
  ppo = Ppo(actor, _ZeroCritic(), num_actions=1, cfg=cfg)

  for _ in range(40):
    ppo.update(_bandit_rollout(ppo, rows=256, target=1.0), torch.zeros(256))

  assert abs(actor.mean.item() - 1.0) < 0.3


def test_a_step_of_no_weight_does_not_move_the_policy():
  torch.manual_seed(0)
  cfg = PpoCfg(lr=0.05, desired_kl=0.0, entropy_coef=0.0)
  actor = _ConstantActor()
  ppo = Ppo(actor, _ZeroCritic(), num_actions=1, cfg=cfg)
  rollout = _bandit_rollout(ppo, rows=64, target=1.0)
  rollout["weight"] = torch.zeros(1, 64)

  ppo.update(rollout, torch.zeros(64))

  assert actor.mean.item() == 0.0
  assert ppo.log_std.exp().item() == pytest.approx(cfg.init_noise_std)


def test_a_large_policy_step_lowers_the_learning_rate():
  cfg = PpoCfg(lr=1e-3, desired_kl=0.01)
  ppo = Ppo(_ConstantActor(), _ZeroCritic(), num_actions=1, cfg=cfg)

  ppo._follow_kl(torch.tensor(0.05))
  assert ppo.lr == pytest.approx(1e-3 / 1.5)
  ppo._follow_kl(torch.tensor(0.001))
  assert ppo.lr == pytest.approx(1e-3)


def test_the_kl_moves_the_rate_of_the_actor_alone():
  cfg = PpoCfg(lr=1e-3, std_lr=3e-3, critic_lr=2e-3, desired_kl=0.01)
  ppo = Ppo(_ConstantActor(), _ZeroCritic(), num_actions=1, cfg=cfg)

  ppo._follow_kl(torch.tensor(0.05))

  actor, std, critic = (group["lr"] for group in ppo._optimizer.param_groups)
  assert actor == pytest.approx(1e-3 / 1.5)
  assert (std, critic) == (3e-3, 2e-3)


def _labelled(rollout: TensorDict, label: float) -> TensorDict:
  rollout["label"] = torch.full_like(rollout["action"], label)
  return rollout


def test_imitation_alone_follows_the_teacher_and_leaves_the_noise_be():
  torch.manual_seed(0)
  cfg = PpoCfg(lr=0.05, init_noise_std=0.5)
  actor = _ConstantActor()
  ppo = Ppo(actor, _ZeroCritic(), num_actions=1, cfg=cfg)

  # The reward asks for 1 and the teacher for -1: at no share of PPO the
  # teacher wins, the noise keeps its size and the KL does not touch the rate.
  for _ in range(40):
    rollout = _labelled(_bandit_rollout(ppo, rows=256, target=1.0), -1.0)
    ppo.update(rollout, torch.zeros(256), ppo_share=0.0, imitation_coef=10.0)

  assert abs(actor.mean.item() + 1.0) < 0.1
  assert ppo.log_std.exp().item() == pytest.approx(0.5)
  assert ppo.lr == pytest.approx(0.05)


def test_ppo_takes_over_as_its_share_grows():
  torch.manual_seed(0)
  cfg = PpoCfg(lr=0.05, desired_kl=0.0, init_noise_std=0.5, entropy_coef=0.0)
  actor = _ConstantActor()
  ppo = Ppo(actor, _ZeroCritic(), num_actions=1, cfg=cfg)

  # At a share of 1 the label is not read at all.
  for _ in range(40):
    rollout = _labelled(_bandit_rollout(ppo, rows=256, target=1.0), -1.0)
    ppo.update(rollout, torch.zeros(256), ppo_share=1.0, imitation_coef=10.0)

  assert abs(actor.mean.item() - 1.0) < 0.3


def test_the_noise_is_learned_once_ppo_has_a_share():
  cfg = PpoCfg(std_lr=3e-3)
  ppo = Ppo(_ConstantActor(), _ZeroCritic(), num_actions=1, cfg=cfg)
  for share, rate in ((0.1, 0.0), (0.2, 3e-3)):
    rollout = _labelled(_bandit_rollout(ppo, rows=64, target=1.0), 0.0)
    ppo.update(rollout, torch.zeros(64), ppo_share=share, imitation_coef=10.0)
    assert ppo._optimizer.param_groups[1]["lr"] == rate


def test_the_noise_can_take_the_rate_of_the_actor():
  cfg = PpoCfg(lr=1e-3, std_lr=3e-3, std_follows_actor=True, desired_kl=0.01)
  ppo = Ppo(_ConstantActor(), _ZeroCritic(), num_actions=1, cfg=cfg)

  ppo._follow_kl(torch.tensor(0.05))

  actor, std, _ = (group["lr"] for group in ppo._optimizer.param_groups)
  assert actor == std == pytest.approx(1e-3 / 1.5)


def test_ppo_learner_scores_imagined_rollouts():
  torch.manual_seed(0)
  # Hardly any action noise: the env pays 1 a step plus the action.
  cfg = PpoPolicyLearnerCfg(horizon=2, ppo=PpoCfg(init_noise_std=1e-6))
  learner = PpoPolicyLearner(_DummyActor(), _ConstantCritic(1.0), _TwoStepEnv(), cfg)

  stats = learner.update()

  assert stats["Policy/reward"].item() == pytest.approx(1.0, abs=1e-4)
  assert {"Policy/kl", "Policy/surrogate", "Policy/value"} <= set(stats)
