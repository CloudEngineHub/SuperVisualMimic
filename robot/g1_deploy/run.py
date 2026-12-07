"""Run an exported policy on the G1.

  python -m g1_deploy.run --deploy <export directory> --interface <network interface>

NOT RUN YET on a robot: see ``unitree.py`` and ``realsense.py``. The loop
itself, the controller and everything it calls are what ``rehearse.py`` runs
against the simulated robot. ``--dry-run`` reads the robot and the camera,
runs the policy and prints what it would send, and sends nothing.

The controller starts in damping. On the remote: ``start`` moves the joints to
the default pose (do this with the robot on its hoist), ``A`` starts the
policy, ``select`` returns to damping. The left stick forward walks or runs
and back walks backward; the right stick sideways turns.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from g1_deploy.controller import Controller, ControllerCfg
from g1_deploy.policy import Policy
from g1_deploy.realsense import RealSense
from g1_deploy.unitree import UnitreeG1


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--deploy", required=True)
  parser.add_argument("--interface", required=True)
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument("--image-age", type=float, default=ControllerCfg.image_age)
  parser.add_argument("--camera-fps", type=int, default=30)
  args = parser.parse_args()

  policy = Policy(args.deploy)
  robot = UnitreeG1(args.interface, dry_run=args.dry_run)
  camera = RealSense(fps=args.camera_fps)
  robot.wait()
  controller = Controller(
    policy, robot, camera, ControllerCfg(image_age=args.image_age)
  )
  period, late, ticks = policy.control_dt, 0, 0
  deadline = time.time()
  try:
    while True:
      now = time.time()
      command = controller.tick(now)
      ticks += 1
      if args.dry_run and ticks % 50 == 0:
        age = (
          "none"
          if controller.frame is None
          else f"{now - controller.frame.stamp:.3f} s"
        )
        print(
          f"{controller.mode}: command {policy.commands[controller.command]}, "
          f"image age {age}, targets {np.round(command.q[:6], 2)} ..."
        )
      deadline += period
      spare = deadline - time.time()
      if spare > 0.0:
        time.sleep(spare)
      else:
        # A tick that overran: do not try to catch up.
        late += 1
        deadline = time.time()
        if late % 50 == 1:
          print(
            f"{late} of {ticks} control steps took longer than {period * 1e3:.0f} ms"
          )
  except KeyboardInterrupt:
    pass
  finally:
    controller.damp()
    controller.tick(time.time())
    camera.close()


if __name__ == "__main__":
  main()
