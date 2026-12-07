"""The vision interface: ray-cast depth, sensed goals and the depth encoder."""

from __future__ import annotations

import math

import pytest
import torch

from supervisualmimic.models import DepthEncoder, MultiEncoderAE
from supervisualmimic.tasks.sensing import SensorFeed
from supervisualmimic.tasks.task_spec import (
  TaskSpec,
  build_task_goals,
  make_sensor_feed,
)
from supervisualmimic.terrain.boxes import padding_boxes
from supervisualmimic.terrain.depth import _NO_HIT, cast_rays, cast_rays_at_capsules
from tests.conftest import (
  ACTION_DIM,
  LATENT_DIM,
  MOTION_GOAL_DIM,
  OBS_DIM,
  make_actor_specs,
)

IMAGE_SHAPE = (10, 14)
COMMAND_DIM = 3
VISION_GOAL_DIM = IMAGE_SHAPE[0] * IMAGE_SHAPE[1] + COMMAND_DIM
BATCH = 8
HISTORY = 2


def _box(center, yaw, size) -> torch.Tensor:
  quat = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
  return torch.tensor([*center, *quat, *size])


def _cast(origin, directions, boxes) -> torch.Tensor:
  directions = torch.nn.functional.normalize(torch.tensor(directions), dim=-1)
  return cast_rays(torch.tensor([origin]), directions[None], boxes[None])[0]


class TestCastRays:
  def test_ground_and_box_top_from_above(self):
    boxes = _box((2.0, 0.0, 0.38), 0.0, (1.0, 1.0, 0.76)).view(1, 10)
    down = [[0.0, 0.0, -1.0]]
    assert _cast([0.0, 0.0, 2.0], down, boxes).item() == pytest.approx(2.0)
    assert _cast([2.0, 0.0, 2.0], down, boxes).item() == pytest.approx(1.24)

  def test_box_face_hides_the_ground_behind_it(self):
    boxes = _box((2.0, 0.0, 0.5), 0.0, (1.0, 1.0, 1.0)).view(1, 10)
    # Level with the box: the near face is at x = 1.5.
    assert _cast([0.0, 0.0, 0.5], [[1.0, 0.0, 0.0]], boxes).item() == pytest.approx(1.5)
    # Aimed at the face, half-way down it.
    hit = _cast([0.0, 0.0, 1.0], [[1.5, 0.0, -0.75]], boxes).item()
    assert hit == pytest.approx(math.hypot(1.5, 0.75), rel=1e-5)

  def test_yawed_box_presents_its_corner(self):
    side = 1.0
    boxes = _box((3.0, 0.0, 0.5), math.pi / 4, (side, side, 1.0)).view(1, 10)
    hit = _cast([0.0, 0.0, 0.5], [[1.0, 0.0, 0.0]], boxes).item()
    assert hit == pytest.approx(3.0 - side / math.sqrt(2.0), rel=1e-5)

  def test_nearest_of_several_boxes_wins(self):
    boxes = torch.stack(
      [
        _box((4.0, 0.0, 0.5), 0.0, (1.0, 1.0, 1.0)),
        _box((2.0, 0.0, 0.5), 0.0, (1.0, 1.0, 1.0)),
        padding_boxes(1)[0],
      ]
    )
    assert _cast([0.0, 0.0, 0.5], [[1.0, 0.0, 0.0]], boxes).item() == pytest.approx(1.5)

  def test_rays_that_meet_nothing(self):
    boxes = padding_boxes(2)
    rays = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    assert (_cast([0.0, 0.0, 1.0], rays, boxes) == _NO_HIT).all()


def _cast_at_capsules(origin, directions, capsules) -> torch.Tensor:
  """``capsules`` are (start, end, radius) triples."""
  directions = torch.nn.functional.normalize(torch.tensor(directions), dim=-1)
  start = torch.tensor([[start for start, _, _ in capsules]])
  end = torch.tensor([[end for _, end, _ in capsules]])
  radius = torch.tensor([radius for _, _, radius in capsules])
  origin = torch.tensor([origin])
  return cast_rays_at_capsules(origin, directions[None], start, end, radius)[0]


class TestCastRaysAtCapsules:
  # Upright, from z = 0 to z = 1, two metres ahead.
  UPRIGHT = ([2.0, 0.0, 0.0], [2.0, 0.0, 1.0], 0.1)

  def test_side_of_the_cylinder(self):
    hit = _cast_at_capsules([0.0, 0.0, 0.5], [[1.0, 0.0, 0.0]], [self.UPRIGHT])
    assert hit.item() == pytest.approx(1.9)
    # Off the axis by half a radius, the surface is further back.
    hit = _cast_at_capsules([0.0, 0.05, 0.5], [[1.0, 0.0, 0.0]], [self.UPRIGHT])
    assert hit.item() == pytest.approx(2.0 - math.sqrt(0.1**2 - 0.05**2), rel=1e-5)

  def test_rounded_ends(self):
    # Level with the top end's centre, and then just over it.
    hit = _cast_at_capsules([0.0, 0.0, 1.0], [[1.0, 0.0, 0.0]], [self.UPRIGHT])
    assert hit.item() == pytest.approx(1.9)
    hit = _cast_at_capsules([0.0, 0.0, 1.06], [[1.0, 0.0, 0.0]], [self.UPRIGHT])
    assert hit.item() == pytest.approx(2.0 - 0.08, rel=1e-5)
    over = _cast_at_capsules([0.0, 0.0, 1.11], [[1.0, 0.0, 0.0]], [self.UPRIGHT])
    assert over.item() == _NO_HIT

  def test_ray_along_the_axis_meets_the_end(self):
    hit = _cast_at_capsules([2.0, 0.0, 3.0], [[0.0, 0.0, -1.0]], [self.UPRIGHT])
    assert hit.item() == pytest.approx(1.9)

  def test_sphere(self):
    sphere = ([2.0, 0.0, 0.0], [2.0, 0.0, 0.0], 0.5)
    rays = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    hit = _cast_at_capsules([0.0, 0.0, 0.0], rays, [sphere])
    assert hit[0].item() == pytest.approx(1.5)
    assert (hit[1:] == _NO_HIT).all()

  def test_ray_from_inside_meets_it_at_once(self):
    sphere = ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.5)
    assert _cast_at_capsules([0.1, 0.0, 0.0], [[1.0, 0.0, 0.0]], [sphere]).item() == 0.0

  def test_nearest_of_several_capsules_wins(self):
    far = ([4.0, 0.0, 0.0], [4.0, 0.0, 1.0], 0.1)
    hit = _cast_at_capsules([0.0, 0.0, 0.5], [[1.0, 0.0, 0.0]], [far, self.UPRIGHT])
    assert hit.item() == pytest.approx(1.9)

  def test_tilted_capsule_matches_sampled_surface(self):
    # The distance to a capsule is the first point of the ray within its radius
    # of the segment between its ends.
    start, end = torch.tensor([1.5, -0.4, 0.2]), torch.tensor([2.2, 0.5, 0.9])
    radius = 0.15
    origin = torch.tensor([0.0, 0.1, 0.4])
    directions = torch.nn.functional.normalize(
      torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.1, 0.2], [1.0, -0.2, -0.05]]), dim=-1
    )
    hit = cast_rays_at_capsules(
      origin[None],
      directions[None],
      start[None, None],
      end[None, None],
      torch.tensor([radius]),
    )[0]
    steps = torch.linspace(0.0, 4.0, 400001, dtype=torch.float64)
    axis = (end - start).double()
    for ray, expected in zip(directions.double(), hit, strict=True):
      points = origin.double() + steps[:, None] * ray
      along = ((points - start.double()) @ axis / (axis @ axis)).clamp(0.0, 1.0)
      gap = (points - start.double() - along[:, None] * axis).norm(dim=-1)
      inside = (gap <= radius).nonzero()
      assert inside.numel() > 0
      assert steps[inside[0, 0]].item() == pytest.approx(expected.item(), abs=1e-4)


def _vision_spec(sense=None) -> TaskSpec:
  def build_encoder(obs_dim, history_length, hidden_dims, latent_dim):
    return DepthEncoder(
      IMAGE_SHAPE, COMMAND_DIM, obs_dim, history_length, hidden_dims, latent_dim, 16
    )

  return TaskSpec(
    name="vision",
    goal_dim=VISION_GOAL_DIM,
    extract_training_goal=None,
    sense_goal=sense,
    build_encoder=build_encoder,
    normalize_goal=False,
  )


class TestBuildTaskGoals:
  def test_sensed_goal_fills_only_its_slot(self):
    seen = {}

    def sense(motion_times, aux_state, joint_pos, terrain_ids, episode_noise):
      seen["rows"] = motion_times.clone()
      seen["aux"], seen["joints"], seen["noise"] = aux_state, joint_pos, episode_noise
      return torch.ones(motion_times.shape[0], VISION_GOAL_DIM)

    # The sensors see the robot one step late: where it was, not where it is.
    feed = SensorFeed(lag=(1, 1), noise_dim=2)
    rows = torch.arange(BATCH, dtype=torch.float32)
    feed.advance(rows[:, None].expand(BATCH, 7), rows[:, None].expand(BATCH, 29))
    feed.advance(torch.full((BATCH, 7), -1.0), torch.full((BATCH, 29), -1.0))
    goals = build_task_goals(
      [_vision_spec(sense)],
      {"vision": (5, 8)},
      motion=None,
      motion_times=torch.arange(BATCH),
      aux_state=torch.full((BATCH, 7), -1.0),
      feed=feed,
      terrain_ids=torch.zeros(BATCH, dtype=torch.long),
    )
    assert seen["rows"].tolist() == [5, 6, 7]
    assert seen["aux"][:, 0].tolist() == [5.0, 6.0, 7.0]
    assert seen["joints"][:, 0].tolist() == [5.0, 6.0, 7.0]
    assert seen["noise"].shape == (3, 2)
    assert goals["vision"].shape == (BATCH, VISION_GOAL_DIM)
    assert goals["vision"][:5].abs().sum() == 0
    assert (goals["vision"][5:] == 1).all()

  def test_feed_follows_the_sensing_task(self):
    assert make_sensor_feed(make_actor_specs(velocity=False)) is None
    spec = TaskSpec(
      name="vision",
      goal_dim=VISION_GOAL_DIM,
      extract_training_goal=None,
      sense_goal=lambda *a: torch.zeros(0),
      sense_lag=(3, 4),
      sense_noise_dim=7,
    )
    feed = make_sensor_feed([*make_actor_specs(velocity=False), spec])
    assert feed is not None and feed.max_lag == 4

  def test_sensed_goal_needs_terrain(self):
    with pytest.raises(ValueError, match="box terrain"):
      build_task_goals(
        [_vision_spec(lambda *a: torch.zeros(0))],
        {"vision": (0, BATCH)},
        motion=None,
        motion_times=torch.arange(BATCH),
        aux_state=torch.zeros(BATCH, 7),
      )


def _make_actor() -> MultiEncoderAE:
  return MultiEncoderAE(
    obs_dim=OBS_DIM,
    action_dim=ACTION_DIM,
    task_specs=[*make_actor_specs(velocity=False), _vision_spec()],
    slot_mix={"motion": 0.5, "vision": 0.5},
    latent_dim=LATENT_DIM,
    hidden_dims=(32, 32),
    latent_bc_weight=1.0,
    history_length=HISTORY,
  )


def _make_obs():
  from tensordict import TensorDict

  return TensorDict(
    {
      "history": torch.randn(BATCH, HISTORY, OBS_DIM),
      "goal_motion": torch.randn(BATCH, MOTION_GOAL_DIM),
      "goal_vision": torch.rand(BATCH, VISION_GOAL_DIM) - 0.5,
    },
    batch_size=[BATCH],
  )


class TestVisionActor:
  def test_vision_goal_is_not_normalized(self):
    actor = _make_actor()
    assert "vision" not in actor.goal_normalizers
    actor.train()
    actor.update_normalization(_make_obs())

  def test_forward_shape_and_slot_routing(self):
    actor = _make_actor()
    obs = _make_obs()
    action = actor(obs)
    assert action.shape == (BATCH, ACTION_DIM)
    # The vision slot is the second half: its image moves those actions only.
    changed = obs.clone()
    changed["goal_vision"] = torch.rand(BATCH, VISION_GOAL_DIM) - 0.5
    moved = (actor(changed) - action).abs().sum(dim=-1) > 0
    assert moved.tolist() == [False] * 4 + [True] * 4

  def test_encoder_reads_the_history(self):
    actor = _make_actor()
    encoder = actor.encoders["vision"]
    goal = torch.rand(BATCH, VISION_GOAL_DIM) - 0.5
    history = torch.randn(BATCH, HISTORY, OBS_DIM)
    assert not torch.allclose(encoder(goal, history), encoder(goal, history + 1.0))

  def test_latent_bc_trains_the_vision_encoder_only(self):
    actor = _make_actor()
    actor.train()
    obs = _make_obs()
    obs["history"].requires_grad_(True)
    actor(obs)
    aux = actor.auxiliary_loss()
    assert aux[:4].abs().sum() == 0 and (aux[4:] > 0).all()
    aux.sum().backward()

    def has_grad(module) -> bool:
      return any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()
      )

    assert has_grad(actor.encoders["vision"].cnn)
    assert has_grad(actor.encoders["vision"].mlp)
    assert not has_grad(actor.encoders["motion"])
    assert not has_grad(actor.decoder)
    # The BC pass reads the history detached: no gradient reaches the state.
    assert obs["history"].grad is None

  def test_vision_alone_needs_no_tracker(self):
    actor = _make_actor()
    actor.set_slot_mix({"vision": 1.0})
    actor.train()
    # No robot is the tracker's, so its goal is not built and nothing is imitated.
    obs = _make_obs().exclude("goal_motion")
    action = actor(obs)
    assert action.shape == (BATCH, ACTION_DIM)
    assert actor.auxiliary_loss().abs().sum() == 0
    actor.update_normalization(obs)
    action.sum().backward()
    assert all(p.grad is None for p in actor.encoders["motion"].parameters())
