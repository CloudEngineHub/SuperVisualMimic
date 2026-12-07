"""Direction commands given by where the robot is on its route."""

import math

import torch

from supervisualmimic.terrain.boxes import pad_boxes
from supervisualmimic.terrain.command import DIRECTION_TURN_RATE
from supervisualmimic.terrain.commander import Commander, CommanderCfg
from supervisualmimic.terrain.crossing import find_obstacles

_DT = 0.02
_STAND, _FORWARD, _LEFT_45, _RIGHT_45 = 0, 1, 2, 4


def _route(*legs: tuple[int, float, float]):
  """A route from the origin along +x, from legs of (command, seconds, metres
  per second) that turn as their command says: its path (1, T, 2), heading
  (1, T) and commands (1, T)."""
  x = y = heading = 0.0
  positions, headings, commands = [], [], []
  for command, seconds, speed in legs:
    for _ in range(round(seconds / _DT)):
      positions.append((x, y))
      headings.append(heading)
      commands.append(command)
      x += speed * math.cos(heading) * _DT
      y += speed * math.sin(heading) * _DT
      heading += math.radians(DIRECTION_TURN_RATE[command]) * _DT
  return (
    torch.tensor(positions).unsqueeze(0),
    torch.tensor(headings).unsqueeze(0),
    torch.tensor(commands).unsqueeze(0),
  )


def _commander(route, boxes=None, **overrides) -> Commander:
  path, heading, commands = route
  commander = Commander(CommanderCfg(**overrides), _DT, "cpu")
  lengths = torch.tensor([path.shape[1]])
  if boxes is None:
    boxes = pad_boxes(torch.zeros(0, 10), 2).unsqueeze(0)
  obstacles = find_obstacles(path, lengths, boxes, 25)
  commander.reset(path, heading, commands, lengths, obstacles)
  return commander


def _give(commander: Commander, x: float, y: float = 0.0, yaw: float = 0.0):
  frame, command = commander(torch.tensor([[x, y]]), torch.tensor([yaw]))
  return int(frame), int(command)


def _follow(commander: Commander, route, steps: range) -> tuple[int, int]:
  """Give the commander a robot that is where its reference is."""
  path, heading, _ = route
  given = (0, 0)
  for step in steps:
    x, y = path[0, step].tolist()
    given = _give(commander, x, y, float(heading[0, step]))
  return given


def test_a_robot_on_time_gets_the_commands_of_its_clip():
  route = _route(
    (_STAND, 1.0, 0.0),
    (_FORWARD, 2.0, 0.8),
    (_LEFT_45, 2.0, 0.8),
    (_FORWARD, 1.0, 0.8),
    (_STAND, 1.0, 0.0),
  )
  commander = _commander(route)
  for step in range(1, route[0].shape[1]):
    frame, command = _follow(commander, route, range(step, step + 1))
    assert frame == step and command == int(route[2][0, step])


def test_a_slow_robot_gets_its_commands_where_it_is_not_when_the_clock_says():
  route = _route((_FORWARD, 2.0, 0.8), (_LEFT_45, 2.0, 0.8))
  path = route[0]
  commander = _commander(route)
  turn_at = float(path[0, 100, 0])
  given = []
  for step in range(1, 160):
    x = 0.6 * step * _DT
    if x > turn_at:
      break
    frame, command = _give(commander, x)
    assert abs(float(path[0, frame, 0]) - x) <= 0.009
    given.append((x, command))
  # By the clock the turn would have come at step 100, 1.2 m along.
  assert len(given) > 120
  assert all(command == _FORWARD for x, command in given if x < turn_at - 0.01)
  assert _give(commander, turn_at + 0.01)[1] == _LEFT_45


_NO_STEERING = math.pi
"""An ``engage`` that leaves every command as the clip has it."""


def test_through_a_turn_the_point_waits_for_the_robot_to_come_round():
  route = _route((_FORWARD, 1.0, 0.8), (_LEFT_45, 2.0, 0.8), (_FORWARD, 2.0, 0.8))
  commander = _commander(route, engage=_NO_STEERING)
  _follow(commander, route, range(1, 51))
  # The robot goes straight on: the point stops where the reference has turned
  # 10 degrees more than it, and the turn is still given.
  frame, command = 0, 0
  for step in range(60):
    frame, command = _give(commander, 0.8 + 0.8 * step * _DT)
  assert command == _LEFT_45
  assert math.isclose(float(route[1][0, frame]), math.radians(10.0), abs_tol=0.02)
  # Once it has come round, wherever it is, the point moves on.
  for _ in range(100):
    frame, command = _give(commander, 5.0, yaw=math.radians(90.0))
  assert frame >= 150 and command == _FORWARD


def test_a_robot_turning_on_the_spot_is_not_kept_turning():
  route = _route((_FORWARD, 1.0, 0.8), (_LEFT_45, 2.0, 0.8), (_FORWARD, 2.0, 0.8))
  commander = _commander(route, engage=_NO_STEERING)
  _follow(commander, route, range(1, 51))
  # It turns as told but stays at the start of the turn.
  yaws = route[1][0, 50:170].tolist()
  given = [_give(commander, 0.8, yaw=yaw) for yaw in yaws]
  turning = [command for _, command in given].count(_LEFT_45)
  assert 95 <= turning <= 105
  assert given[-1] == (150, _FORWARD)


def test_where_the_reference_stands_the_point_moves_on_with_time():
  route = _route((_STAND, 1.0, 0.0), (_FORWARD, 1.0, 0.8))
  commander = _commander(route)
  for step in range(1, 51):
    assert _give(commander, 0.0) == (step, _STAND if step < 50 else _FORWARD)
  # A robot that stays where it is does not move on along a route that does.
  frame, command = 0, 0
  for _ in range(60):
    frame, command = _give(commander, 0.0)
  assert float(route[0][0, frame, 0]) < 0.25 and command == _FORWARD


def test_a_shuffle_next_to_a_standstill_is_passed_with_time_too():
  # Standing, then 1 s at 0.35 m/s, under the speed of going somewhere again.
  commander = _commander(
    _route((_FORWARD, 1.0, 0.0), (_FORWARD, 1.0, 0.35), (_FORWARD, 2, 0.8))
  )
  frame = 0
  for _ in range(95):
    frame, _ = _give(commander, 0.0)
  assert frame == 95
  # The same speed in the middle of a walk is no standstill.
  route = _route((_FORWARD, 1.0, 0.8), (_FORWARD, 1.0, 0.35), (_FORWARD, 2, 0.8))
  commander = _commander(route)
  for step in range(1, 60):
    _give(commander, 0.8 * step * _DT)
  # The robot stops 0.94 m along, in the slow stretch, and the point with it.
  for _ in range(60):
    frame, _ = _give(commander, 0.8 * 59 * _DT)
  assert abs(float(route[0][0, frame, 0]) - 0.8 * 59 * _DT) < 0.01


def test_the_point_advances_no_faster_than_its_reach():
  commander = _commander(_route((_FORWARD, 4.0, 0.8)), reach=2)
  assert [_give(commander, 3.0)[0] for _ in range(3)] == [2, 4, 6]


def test_the_point_gets_past_a_step_back_of_the_reference():
  # Forward, 0.1 m back within 0.1 s as on a landing, and forward again.
  route = _route((_FORWARD, 1.0, 0.8), (_FORWARD, 0.1, -1.0), (_FORWARD, 2, 0.8))
  commander = _commander(route)
  frame = 0
  for step in range(1, 150):
    frame, _ = _give(commander, 0.8 * step * _DT)
  assert frame > 100
  # With no more than its reach to look ahead, the point is caught there.
  caught = _commander(route, window=2 * _DT)
  for step in range(1, 150):
    frame, _ = _give(caught, 0.8 * step * _DT)
  assert frame <= 50


def test_the_point_stops_at_the_end_of_the_route():
  route = _route((_FORWARD, 1.0, 0.8), (_STAND, 0.2, 0.0))
  commander = _commander(route)
  frame, command = 0, 0
  for _ in range(100):
    frame, command = _give(commander, 5.0)
  assert frame == route[0].shape[1] - 1 == int(commander.last[0])
  assert command == _STAND


def test_a_robot_off_a_straight_leg_is_turned_back_to_it():
  route = _route((_FORWARD, 6.0, 0.8))

  def settle(y: float, yaw: float) -> int:
    commander = _commander(route)
    command = 0
    for step in range(1, 40):
      _, command = _give(commander, 0.8 * step * _DT, y, yaw)
    return command

  assert settle(0.0, 0.0) == _FORWARD
  assert settle(0.5, 0.0) == _RIGHT_45  # left of the route
  assert settle(-0.5, 0.0) == _LEFT_45
  assert settle(0.0, math.radians(20.0)) == _RIGHT_45  # heading left of it
  assert settle(0.0, math.radians(-20.0)) == _LEFT_45
  # A robot left of the route that already heads back to it is left alone.
  assert settle(0.3, -math.atan(0.3 / 0.8)) == _FORWARD


def test_a_swapped_command_is_kept_until_the_error_is_small():
  commander = _commander(_route((_FORWARD, 8.0, 0.8)), smooth=0.0)
  assert _give(commander, 0.1, yaw=math.radians(-18.0))[1] == _LEFT_45
  assert _give(commander, 0.2, yaw=math.radians(-8.0))[1] == _LEFT_45
  assert _give(commander, 0.3, yaw=math.radians(-3.0))[1] == _FORWARD
  assert _give(commander, 0.4, yaw=math.radians(-8.0))[1] == _FORWARD


def test_the_clip_command_is_given_as_it_is_near_an_obstacle():
  route = _route((_FORWARD, 8.0, 0.8))
  box = torch.tensor([3.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.4])
  commander = _commander(route, pad_boxes(box.unsqueeze(0), 2).unsqueeze(0))
  given = {}
  for step in range(1, route[0].shape[1]):
    x = 0.8 * step * _DT
    given[round(x, 3)] = _give(commander, x, 0.5)[1]
  # The box spans 2.5 to 3.5 m; steering stops 0.75 m before and after it.
  assert all(command == _RIGHT_45 for x, command in given.items() if 0.5 < x < 1.7)
  assert all(command == _FORWARD for x, command in given.items() if 1.8 < x < 4.2)
  assert all(command == _RIGHT_45 for x, command in given.items() if 4.6 < x < 6.0)


def test_only_straight_commands_are_swapped():
  for command in (_STAND, _LEFT_45, 11):
    route = _route((command, 2.0, 0.8))
    commander = _commander(route)
    for step in range(1, route[0].shape[1]):
      x, y = route[0][0, step].tolist()
      heading = float(route[1][0, step])
      assert _give(commander, x - 0.6, y + 0.6, heading + 0.5)[1] == command
