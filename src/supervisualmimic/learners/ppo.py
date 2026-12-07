"""PPO for an actor that outputs the mean action.

The same update serves rollouts from the simulator (``SimPpoRunner``) and
rollouts imagined by the world model (``PpoPolicyLearner``): the baselines of
SuperVisualMimic's backpropagation through the world model that use no gradient of
the dynamics. It can also be mixed with imitation of a teacher's actions, as
PHP trains its depth student (``DistillPpoRunner``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from tensordict import TensorDict


@dataclass
class PpoCfg:
  num_learning_epochs: int = 5
  """Passes over a rollout in one update."""
  num_mini_batches: int = 4
  """Gradient steps in one pass."""
  lr: float = 3e-5
  """The actor's starting rate. One step at the usual 1e-3 moves SuperVisualMimic's
  actor by a KL of about 5; with ``desired_kl`` 0.01 the rate settles between
  1e-5 and 1e-4."""
  critic_lr: float = 1e-3
  """The critic's rate, which stays fixed: at the rates the KL holds the actor
  to, a critic would not learn."""
  std_lr: float = 3e-4
  """The rate of the standard deviations, fixed for the same reason. At the
  actor's rate they move by a fifth in a thousand updates, too slowly to shed
  the action-rate penalty their noise earns; at this one a full update moves
  them by a KL of about 0.001."""
  std_follows_actor: bool = False
  """Give the standard deviations the actor's rate, as it moves with the KL, in
  place of ``std_lr``: PHP's choice for its student, whose noise stays small."""
  desired_kl: float = 0.01
  """The actor's learning rate follows the policy's KL step towards this size; 0
  keeps it fixed."""
  max_grad_norm: float = 1.0
  gamma: float = 0.99
  lam: float = 0.95
  clip_param: float = 0.2
  value_loss_coef: float = 1.0
  entropy_coef: float = 0.005
  init_noise_std: float = 1.0


IMITATION_ALONE = 0.1
"""Up to this share of PPO in a loss mixed with imitation, the update is
imitation in effect: the noise is not learned and the KL does not steer the
actor's rate. PHP's value."""


def gae(
  rewards: torch.Tensor,
  values: torch.Tensor,
  last_value: torch.Tensor,
  dones: torch.Tensor,
  gamma: float,
  lam: float,
) -> torch.Tensor:
  """Returns ``A_t + V(s_t)`` of a time-major rollout. ``dones`` is whether the
  episode ended on the step, or the probability that it did."""
  returns = torch.empty_like(values)
  advantage = torch.zeros_like(last_value)
  next_value = last_value
  for t in reversed(range(values.shape[0])):
    alive = 1.0 - dones[t].float()
    delta = rewards[t] + alive * gamma * next_value - values[t]
    advantage = delta + alive * gamma * lam * advantage
    returns[t] = advantage + values[t]
    next_value = values[t]
  return returns


class Ppo:
  """Clipped-surrogate PPO with a Gaussian of one learned standard deviation
  per action dimension around the actor's output."""

  def __init__(
    self,
    actor: nn.Module,
    critic: nn.Module,
    num_actions: int,
    cfg: PpoCfg,
    device: str = "cpu",
  ) -> None:
    self.actor = actor
    self.critic = critic
    self.cfg = cfg
    self.log_std = nn.Parameter(
      torch.full((num_actions,), math.log(cfg.init_noise_std), device=device)
    )
    self.lr = cfg.lr
    groups = [
      {"params": list(actor.parameters()), "lr": cfg.lr},
      {"params": [self.log_std], "lr": cfg.std_lr},
      {"params": list(critic.parameters()), "lr": cfg.critic_lr},
    ]
    self._params = [p for group in groups for p in group["params"]]
    self._optimizer = torch.optim.Adam(groups)
    self._std_learns = True

  def explore(self, mean: torch.Tensor) -> torch.Tensor:
    """A sample of the policy around ``mean``."""
    return mean + torch.randn_like(mean) * self.log_std.exp()

  def log_prob(self, mean: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    return (
      torch.distributions.Normal(mean, self.log_std.exp()).log_prob(actions).sum(-1)
    )

  def record(
    self, mean: torch.Tensor, actions: torch.Tensor, critic_obs: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    """What ``update`` needs of a step besides its observation and outcome."""
    return {
      "action": actions,
      "mean": mean,
      "log_prob": self.log_prob(mean, actions),
      "critic_obs": critic_obs,
      "value": self.critic(critic_obs).squeeze(-1),
    }

  def update(
    self,
    rollout: TensorDict,
    last_value: torch.Tensor,
    ppo_share: float = 1.0,
    imitation_coef: float = 0.0,
  ) -> dict[str, float | torch.Tensor]:
    """One update on a time-major rollout ``(T, B)`` of ``obs`` (the actor's
    input), ``reward``, ``done`` and the keys of ``record``. ``truncated`` marks
    episodes the clock stopped; ``weight`` is how much a step counts, by default
    fully. ``last_value`` (B,) is the value after the last step.

    With ``ppo_share`` below 1 the policy loss is PHP's mix for its student,
    ``ppo_share * PPO + (1 - ppo_share) * imitation_coef * imitation``, where
    the imitation is the squared distance of the actor's output from the
    rollout's ``label``, a teacher's action for the same step. The critic's loss
    is not scaled. While the share is at most ``IMITATION_ALONE`` the noise
    keeps its size and the actor its rate."""
    cfg = self.cfg
    mixed = ppo_share < 1.0
    steered = ppo_share > IMITATION_ALONE
    self._std_learns = steered
    self._set_std_rate()
    with torch.no_grad():
      rewards = rollout["reward"]
      if "truncated" in rollout.keys():
        # A robot stopped by the clock would have gone on: count what was ahead.
        rewards = rewards + cfg.gamma * rollout["value"] * rollout["truncated"]
      returns = gae(
        rewards, rollout["value"], last_value, rollout["done"], cfg.gamma, cfg.lam
      )
      std = self.log_std.exp().clone()
    flat = rollout.flatten(0, 1)
    flat["return"] = returns.flatten()
    flat["advantage"] = flat["return"] - flat["value"]
    if "weight" not in flat.keys():
      flat["weight"] = torch.ones_like(flat["return"])

    stats: dict[str, list[torch.Tensor]] = {"surrogate": [], "value": [], "kl": []}
    if mixed:
      stats["imitation"] = []
    for _ in range(cfg.num_learning_epochs):
      order = torch.randperm(flat.shape[0], device=flat.device)
      for rows in order.chunk(cfg.num_mini_batches):
        batch = flat[rows]
        weight = batch["weight"] / batch["weight"].sum().clamp_min(1e-8)
        mean = self.actor(batch["obs"])
        value = self.critic(batch["critic_obs"]).squeeze(-1)
        new_std = self.log_std.exp()
        with torch.no_grad():
          # KL of the new Gaussian from the one that acted.
          kl = (
            torch.log(new_std / std)
            + (std.pow(2) + (batch["mean"] - mean).pow(2)) / (2.0 * new_std.pow(2))
            - 0.5
          ).sum(-1)
          kl = (weight * kl).sum()
          if steered:
            self._follow_kl(kl)

        advantage = batch["advantage"]
        centre = (weight * advantage).sum()
        spread = (weight * (advantage - centre).pow(2)).sum().sqrt()
        advantage = (advantage - centre) / (spread + 1e-8)
        ratio = torch.exp(self.log_prob(mean, batch["action"]) - batch["log_prob"])
        clipped = ratio.clamp(1.0 - cfg.clip_param, 1.0 + cfg.clip_param)
        surrogate = -(weight * torch.min(ratio * advantage, clipped * advantage)).sum()
        # The value moves at most clip_param from the one that scored the rollout.
        near = batch["value"] + (value - batch["value"]).clamp(
          -cfg.clip_param, cfg.clip_param
        )
        value_loss = (
          weight
          * torch.max((value - batch["return"]).pow(2), (near - batch["return"]).pow(2))
        ).sum()
        entropy = (0.5 + 0.5 * math.log(2.0 * math.pi) + self.log_std).sum()
        policy_loss = surrogate - cfg.entropy_coef * entropy
        if mixed:
          imitation = (weight * (mean - batch["label"]).pow(2).mean(-1)).sum()
          policy_loss = (
            ppo_share * policy_loss + (1.0 - ppo_share) * imitation_coef * imitation
          )
          stats["imitation"].append(imitation.detach())
        loss = policy_loss + cfg.value_loss_coef * value_loss

        self._optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self._params, cfg.max_grad_norm)
        self._optimizer.step()
        stats["surrogate"].append(surrogate.detach())
        stats["value"].append(value_loss.detach())
        stats["kl"].append(kl)
    return {
      **{name: torch.stack(values).mean() for name, values in stats.items()},
      "noise_std": self.log_std.exp().mean().detach(),
      "lr": self.lr,
    }

  def _follow_kl(self, kl: torch.Tensor) -> None:
    """Lower the actor's learning rate after a large policy step, raise it after
    a small one."""
    cfg = self.cfg
    if cfg.desired_kl <= 0.0:
      return
    if kl > cfg.desired_kl * 2.0:
      self.lr = max(1e-5, self.lr / 1.5)
    elif kl < cfg.desired_kl / 2.0:
      self.lr = min(1e-2, self.lr * 1.5)
    self._optimizer.param_groups[0]["lr"] = self.lr
    self._set_std_rate()

  def _set_std_rate(self) -> None:
    """The rate of the standard deviations: none while imitation is alone,
    else their own or the actor's."""
    rate = self.lr if self.cfg.std_follows_actor else self.cfg.std_lr
    self._optimizer.param_groups[1]["lr"] = rate if self._std_learns else 0.0
