from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from rsl_rl.modules import EmpiricalNormalization
from tensordict import TensorDict

if TYPE_CHECKING:
  from supervisualmimic.representations import StateRepresentation
  from supervisualmimic.tasks.task_spec import TaskSpec


class _CudaGraphNormalization(EmpiricalNormalization):
  """EmpiricalNormalization with in-place _std update for CUDA graph compatibility.

  The upstream update() does ``self._std = torch.sqrt(self._var)`` which creates
  a new tensor, invalidating data pointers captured by CUDA graphs (the
  captured training updates). This subclass uses copy_() instead.
  """

  @torch.jit.unused
  def update(self, x: torch.Tensor) -> None:
    std_buf = self._std
    super().update(x)
    std_buf.copy_(self._std)
    self._std = std_buf


def build_mlp(
  input_dim: int,
  hidden_dims: tuple[int, ...],
  output_dim: int,
) -> nn.Sequential:
  """Build an MLP: ``input_dim → (Linear → LN → GELU)* → Linear(output_dim)``."""
  layers: list[nn.Module] = []
  curr = input_dim
  for h in hidden_dims:
    layers += [nn.Linear(curr, h), nn.LayerNorm(h), nn.GELU()]
    curr = h
  layers.append(nn.Linear(curr, output_dim))
  return nn.Sequential(*layers)


class Dynamics(nn.Module):
  """Differentiable forward model: ``(rep_state, action, aux_state) -> (next_aux, next_rep)``.

  ``action`` is the raw post-clamp policy output — same distribution the
  policy sees back as ``last_action`` in its observation. Dynamics applies
  ``proc = action * scale + offset`` internally before normalization.

  With ``terrain_dim > 0`` the model also reads ``terrain_feat``, the robot's
  clearance from the terrain at the current state (see ``TerrainProbe``).

  With ``delayed`` the action reaches the motors late (see
  ``tasks/action_delay.py``) and the model also reads ``held``, the raw action
  whose target the motors follow until then; by how much it is late is a column
  of ``sim_ctx``.
  """

  def __init__(
    self,
    representation: StateRepresentation,
    num_actions: int,
    sim_ctx_dim: int,
    action_scale: torch.Tensor,
    action_offset: torch.Tensor,
    hidden_dims: tuple[int, ...],
    terrain_dim: int = 0,
    delayed: bool = False,
  ):
    super().__init__()

    self.num_rep_state = representation.rep_state_dim
    self.num_actions = num_actions
    self.terrain_dim = terrain_dim
    self.delayed = delayed
    self.dt = representation.dt
    self._apply_prediction = representation.apply_prediction

    self.register_buffer("action_scale", action_scale.clone())
    self.register_buffer("action_offset", action_offset.clone())

    self.state_normalizer = _CudaGraphNormalization(self.num_rep_state)
    self.action_normalizer = _CudaGraphNormalization(num_actions)

    self.mlp = build_mlp(
      self.num_rep_state
      + num_actions * (2 if delayed else 1)
      + sim_ctx_dim
      + terrain_dim,
      hidden_dims,
      output_dim=representation.prediction_dim,
    )

  def proc(self, action: torch.Tensor) -> torch.Tensor:
    """Map raw policy output to proc joint commands: ``action * scale + offset``."""
    return action * self.action_scale + self.action_offset

  def forward(
    self,
    rep_state: torch.Tensor,
    action: torch.Tensor,
    aux_state: torch.Tensor,
    sim_ctx: torch.Tensor,
    terrain_feat: torch.Tensor | None = None,
    held: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    state_norm = self.state_normalizer(rep_state)
    action_norm = self.action_normalizer(self.proc(action))
    inputs = [state_norm, action_norm]
    if self.delayed:
      assert held is not None, "this world model needs the action still in force"
      inputs.append(self.action_normalizer(self.proc(held)))
    inputs.append(sim_ctx)
    if self.terrain_dim > 0:
      assert terrain_feat is not None, "this world model needs terrain features"
      inputs.append(terrain_feat)
    prediction = self.mlp(torch.cat(inputs, dim=-1))
    return self._apply_prediction(aux_state, rep_state, prediction, self.dt)

  def normalizers(self) -> list[_CudaGraphNormalization]:
    return [self.state_normalizer, self.action_normalizer]


class HistoryGoalEncoder(nn.Module):
  """A goal encoder that also reads the proprioception history.

  ``embed`` is the part that depends on the goal alone and ``head`` joins it with
  the history. The latent-BC pass reuses the embedding, so the goal must carry
  no gradient of its own.
  """

  def embed(self, goal: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError

  def head(self, embedding: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError

  def forward(self, goal: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    return self.head(self.embed(goal), history)


class DepthEncoder(HistoryGoalEncoder):
  """Encoder of a depth image followed by a command.

  The goal is ``[image (height * width), command]``. A small CNN turns the image
  into ``feature_dim`` features; an MLP maps those, the command and the
  proprioception history ``(B, history_length, obs_dim)`` to the latent.
  """

  def __init__(
    self,
    image_shape: tuple[int, int],
    command_dim: int,
    obs_dim: int,
    history_length: int,
    hidden_dims: tuple[int, ...],
    latent_dim: int,
    feature_dim: int,
  ):
    super().__init__()
    self._image_shape = image_shape
    self._num_pixels = image_shape[0] * image_shape[1]
    self.cnn = nn.Sequential(
      nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
      nn.ELU(inplace=True),
      nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
      nn.ELU(inplace=True),
      nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
      nn.ELU(inplace=True),
      nn.Flatten(),
    )
    with torch.no_grad():
      flat = self.cnn(torch.zeros(1, 1, *image_shape)).shape[1]
    self.project = nn.Linear(flat, feature_dim)
    self.mlp = build_mlp(
      feature_dim + command_dim + history_length * obs_dim,
      hidden_dims,
      output_dim=latent_dim,
    )

  def embed(self, goal: torch.Tensor) -> torch.Tensor:
    image = goal[:, : self._num_pixels].reshape(-1, 1, *self._image_shape)
    feature = torch.nn.functional.elu(self.project(self.cnn(image)))
    return torch.cat([feature, goal[:, self._num_pixels :]], dim=-1)

  def head(self, embedding: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    return self.mlp(torch.cat([embedding, history.flatten(start_dim=1)], dim=-1))


class MultiEncoderAE(nn.Module):
  """Per-task goal encoders + shared decoder, tanh-bounded latent.

  Slots are contiguous blocks of the batch routed to each task's encoder.
  ``slot_mix`` is resolved into ``(lo, hi)`` per forward from the current
  batch size, so one instance serves both sim collection and BPTT rollout.

  Aux loss: latent BC pulling each non-anchor encoder's latent toward the
  anchor encoder's latent on the same state (anchor query stop-grad). It needs
  an anchor that drives robots of its own: with an empty anchor slot every
  encoder trains on the return alone.

  Obs TensorDict layout:
    ``obs_td["history"]``            — last ``history_length`` obs frames
                                       (sensor or rep_state), (B, H, obs_dim),
                                       newest last; flattened into the
                                       decoder input
    ``obs_td[f"goal_{task.name}"]``  — full-batch goal per task; only the
                                       task's slot range is read
  """

  def __init__(
    self,
    obs_dim: int,
    action_dim: int,
    task_specs: list[TaskSpec],
    slot_mix: dict[str, float],
    latent_dim: int,
    hidden_dims: tuple[int, ...],
    latent_bc_weight: float,
    history_length: int,
  ):
    super().__init__()
    if not task_specs:
      raise ValueError("task_specs must be non-empty")
    self.obs_dim = obs_dim
    self.history_length = history_length
    self.latent_dim = latent_dim
    self.latent_bc_weight = latent_bc_weight
    self.task_specs = task_specs
    self._task_names = [ts.name for ts in task_specs]
    # Anchor: the first task. The aux-loss hook regularizes each non-anchor
    # encoder against the anchor encoder on the same state.
    self._anchor = self._task_names[0]
    self._aux_loss = torch.zeros(0)

    self.obs_normalizer = _CudaGraphNormalization(obs_dim)
    self.goal_normalizers = nn.ModuleDict(
      {
        ts.name: _CudaGraphNormalization(ts.goal_dim)
        for ts in task_specs
        if ts.normalize_goal
      }
    )
    self.encoders = nn.ModuleDict(
      {
        ts.name: build_mlp(ts.goal_dim, hidden_dims, output_dim=latent_dim)
        if ts.build_encoder is None
        else ts.build_encoder(obs_dim, history_length, hidden_dims, latent_dim)
        for ts in task_specs
      }
    )
    self.decoder = build_mlp(
      latent_dim + history_length * obs_dim,
      hidden_dims,
      output_dim=action_dim,
    )

    self.set_slot_mix(slot_mix)

  def set_slot_mix(self, slot_mix: dict[str, float]) -> None:
    """Set fractional slot allocation per task. Missing entries default to 0."""
    unknown = set(slot_mix) - set(self._task_names)
    if unknown:
      raise ValueError(f"slot_mix has unknown tasks {sorted(unknown)}")
    fractions = [slot_mix.get(name, 0.0) for name in self._task_names]
    if any(frac < 0.0 for frac in fractions):
      raise ValueError(f"slot_mix fractions must be non-negative; got {slot_mix}")
    total = sum(fractions)
    if abs(total - 1.0) > 1e-6:
      raise ValueError(f"slot_mix must sum to 1.0; got {total}")
    self._slot_fractions = fractions

  def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
    """Contiguous ``(lo, hi)`` per task at the given batch size; last absorbs remainder."""
    ranges: list[tuple[int, int]] = []
    off = 0
    last = len(self._slot_fractions) - 1
    for i, frac in enumerate(self._slot_fractions):
      hi = batch_size if i == last else off + int(round(batch_size * frac))
      ranges.append((off, hi))
      off = hi
    return ranges

  def _goal(self, name: str, obs_td: TensorDict, lo: int, hi: int) -> torch.Tensor:
    """Rows ``[lo, hi)`` of the task's goal, normalized if the task asks for it."""
    goal = obs_td[f"goal_{name}"][lo:hi]
    return self.goal_normalizers[name](goal) if name in self.goal_normalizers else goal

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    slots = self.slot_ranges(obs_td.shape[0])
    history_n = self.obs_normalizer(obs_td["history"])
    enc_outs: list[torch.Tensor] = []
    embeddings: dict[str, torch.Tensor] = {}
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if lo == hi:
        continue
      goal_n = self._goal(name, obs_td, lo, hi)
      encoder = self.encoders[name]
      if isinstance(encoder, HistoryGoalEncoder):
        embeddings[name] = encoder.embed(goal_n)
        enc_outs.append(encoder.head(embeddings[name], history_n[lo:hi]))
      else:
        enc_outs.append(encoder(goal_n))

    self._aux_loss = self._compute_aux_loss(obs_td, slots, history_n, embeddings)

    z = torch.cat([torch.tanh(eo) for eo in enc_outs], dim=0)
    return self.decoder(torch.cat([z, history_n.flatten(start_dim=1)], dim=-1))

  def _compute_aux_loss(
    self,
    obs_td: TensorDict,
    slots: list[tuple[int, int]],
    history_n: torch.Tensor,
    embeddings: dict[str, torch.Tensor],
  ) -> torch.Tensor:
    """Per-env BC loss pulling each non-anchor encoder's latent toward the
    anchor encoder's latent on the same state.

    Goals are detached before the BC encoder forwards so BC's gradient only
    updates the non-anchor encoder's parameters — never the decoder or the
    anchor encoder. A history encoder reuses its goal ``embeddings`` from the
    forward pass and reads the history detached.

    Anchor query is also under ``no_grad``. Skipped in eval mode, and when the
    anchor has no slot: an encoder that drives no robot is not trained, so its
    latent is nothing to imitate and its goal is not in ``obs_td``.
    Returns ``(num_envs,)``; anchor / empty slots contribute zero.
    """
    out = torch.zeros(obs_td.shape[0], device=obs_td.device)
    anchor_lo, anchor_hi = slots[0]
    if not self.training or self.latent_bc_weight == 0.0 or anchor_lo == anchor_hi:
      return out
    anchor = self._anchor
    anchor_goal_d = self._goal(anchor, obs_td, 0, obs_td.shape[0]).detach()
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if name == anchor or lo == hi:
        continue
      encoder = self.encoders[name]
      if isinstance(encoder, HistoryGoalEncoder):
        z = torch.tanh(encoder.head(embeddings[name], history_n[lo:hi].detach()))
      else:
        z = torch.tanh(encoder(self._goal(name, obs_td, lo, hi).detach()))
      with torch.no_grad():
        z_anchor = torch.tanh(self.encoders[anchor](anchor_goal_d[lo:hi]))
      out[lo:hi] = self.latent_bc_weight * ((z - z_anchor) ** 2).mean(dim=-1)
    return out

  def auxiliary_loss(self) -> torch.Tensor:
    return self._aux_loss

  def auxiliary_stats(self) -> dict[str, torch.Tensor]:
    if self._aux_loss.numel() == 0:
      return {}
    return {"bc_loss": self._aux_loss.mean().detach()}

  @torch.jit.unused
  def update_normalization(self, obs_td: TensorDict) -> None:
    obs = obs_td["history"][:, -1]
    self.obs_normalizer.update(obs)
    for name, (lo, hi) in zip(
      self._task_names, self.slot_ranges(obs.shape[0]), strict=True
    ):
      if lo == hi or name not in self.goal_normalizers:
        continue
      self.goal_normalizers[name].update(obs_td[f"goal_{name}"][lo:hi])
