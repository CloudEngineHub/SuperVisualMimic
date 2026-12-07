# Running an exported policy on the G1

`g1_deploy` is the code that runs on the robot. It needs `numpy` and
`onnxruntime`, plus `unitree_sdk2py` and `pyrealsense2` on the robot itself;
it does not import the training code and keeps to Python 3.8 syntax.

| File | What it does | State |
| --- | --- | --- |
| `interface.py` | Robot state and motor command in the SDK's conventions; the remote | tested |
| `policy.py` | The exported network and its observation, from the low-level state | tested, rehearsed |
| `depth.py` | A camera frame to the policy's 58 x 87 image; frames by age | tested, rehearsed |
| `controller.py` | One control step: modes, remote, frame choice, safety stops | tested, rehearsed |
| `unitree.py` | The G1 over `unitree_sdk2py` | **not run** |
| `realsense.py` | A RealSense depth stream over `pyrealsense2` | **not run** |
| `run.py` | The 50 Hz loop on the robot | **not run** |

"Rehearsed" means `svm rehearse` (`src/supervisualmimic/scripts/rehearse.py`) ran it against a
simulated robot and camera that speak the same interfaces; see below. The
three files that are not run talk to hardware and libraries that were not
available where this was written. `unitree.py` uses message fields that were
checked against the SDK's source; its channel and CRC calls were not.

## Export

    uv run svm export --checkpoint-dir logs/SuperVisualMimic-G1-Robust-Delay/<run> --out deploy/<name>

writes `policy.onnx` and `meta.json` (joint order, default pose, action scale,
motor gains, camera) for the robot, and `model.mjb` and `trace.npz` for the
rehearsal.

## Rehearsal

    uv run svm rehearse --deploy deploy/<name>

plays the held-out clips through the controller in plain MuJoCo and scores them
as `svm sim2sim` does. The simulated robot takes motor commands with gains in
the SDK's motor order and applies them `--loop-latency` after the state they
answer was read. The simulated camera delivers 424 x 240 frames at
`--camera-fps`, `--camera-latency` after they were taken, with the robot's own
meshes in view. `--camera-fps 50 --camera-latency 0` is the camera of training;
with it the score should equal `svm sim2sim --robot-in-image meshes --no-noise`.

## On the robot

1. Mount the camera where the policy's was: `meta["camera"]` gives the body,
   the offset and the pitch (PHP's rig: on the torso, 27 degrees down). The
   image processing assumes that mount; it corrects for the camera's
   resolution and field of view only.
2. Put the robot in its debug mode on the hoist, so that Unitree's own
   controller does not also command the motors.
3. `python -m g1_deploy.run --deploy <dir> --interface <nic> --dry-run` reads
   the robot and the camera and prints what it would send. Check the image age
   it reports (the policy was trained on 60 to 80 ms) and the joint targets.
4. Without `--dry-run`: the controller starts in damping; `start` moves the
   joints to the default pose, `A` starts the policy, `select` returns to
   damping. Left stick forward walks and runs, back walks backward; right stick
   sideways turns.

`stand` holds a fixed pose and does not balance. In the rehearsal a robot left
standing free in it has tipped by 24 degrees after one second, so start the
policy while the hoist still carries the robot, or as its feet touch down.

The controller leaves the policy on its own when the robot's state is older
than 50 ms or no camera frame has come for 250 ms. It does not check tilt or
joint speeds: the motions include rolls and vaults.

## Tests

    uv run pytest robot/tests
