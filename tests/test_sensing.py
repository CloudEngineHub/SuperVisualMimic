"""The sensor feed: late states and noise that lasts an episode."""

import pytest
import torch

from supervisualmimic.tasks.sensing import SensorFeed

ROWS = 6


def _state(value: float) -> tuple[torch.Tensor, torch.Tensor]:
  return torch.full((ROWS, 7), value), torch.full((ROWS, 3), value)


def test_fixed_lag_reads_the_state_of_that_many_steps_ago() -> None:
  feed = SensorFeed(lag=(2, 2), noise_dim=0)
  seen = []
  for step in range(5):
    feed.advance(*_state(float(step)))
    aux, joints, _ = feed.read()
    assert (aux[:, 0] == joints[:, 0]).all()
    seen.append(aux[0, 0].item())
  # An episode that has just begun has no past: its first state stands in.
  assert seen == [0.0, 0.0, 0.0, 1.0, 2.0]


def test_lag_is_drawn_within_its_range() -> None:
  feed = SensorFeed(lag=(1, 3), noise_dim=0)
  for step in range(10):
    feed.advance(*_state(float(step)))
  seen = torch.stack([feed.read()[0][:, 0] for _ in range(200)])
  assert set(seen.flatten().tolist()) == {6.0, 7.0, 8.0}


def test_begin_gives_the_feed_a_real_past() -> None:
  feed = SensorFeed(lag=(3, 3), noise_dim=0)
  steps = torch.arange(10, dtype=torch.float32)
  feed.begin(
    steps.view(1, 10, 1).expand(ROWS, 10, 7), steps.view(1, 10, 1).expand(ROWS, 10, 3)
  )
  assert (feed.read()[0] == 6.0).all()
  feed.advance(*_state(10.0))
  assert (feed.read()[0] == 7.0).all()
  with pytest.raises(ValueError, match="needs 4 states"):
    feed.begin(torch.zeros(ROWS, 3, 7), torch.zeros(ROWS, 3, 3))


def test_restarted_rows_lose_their_past_and_redraw_their_noise() -> None:
  feed = SensorFeed(lag=(1, 1), noise_dim=4)
  feed.advance(*_state(0.0))
  feed.advance(*_state(1.0))
  noise = feed.read()[2]
  assert noise.shape == (ROWS, 4) and (noise.abs() < 1.0).all()
  # The noise lasts as long as the episode.
  feed.advance(*_state(2.0))
  assert (feed.read()[2] == noise).all()

  restarted = torch.tensor([True, False, False, True, False, False])
  feed.advance(*_state(3.0), restarted)
  aux, _, redrawn = feed.read()
  assert aux[:, 0].tolist() == [3.0, 2.0, 2.0, 3.0, 2.0, 2.0]
  assert (redrawn[~restarted] == noise[~restarted]).all()
  assert (redrawn[restarted] != noise[restarted]).all()


def test_clear_starts_every_episode_again() -> None:
  feed = SensorFeed(lag=(1, 1), noise_dim=0)
  with pytest.raises(RuntimeError, match="no state"):
    feed.read()
  feed.advance(*_state(0.0))
  feed.advance(*_state(1.0))
  feed.clear()
  feed.advance(*_state(5.0))
  assert (feed.read()[0] == 5.0).all()
