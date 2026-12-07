# PHP's training recipe as a baseline

[Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) (PHP)
trains five PPO teachers that read a height map, one per skill, and distils
them into one depth student. The public mjlab port of PHP,
[parkour_mjlab](https://github.com/yhx1203/parkour_mjlab), trains that recipe
in the same simulator family as this repository. The scripts here run it on
the clips our own runs on PHP's data train on, and give its student the score
our depth policy gets from `svm eval`.

## Set up

```bash
baselines/php/setup.sh
```

One command, no manual step, safe to run again. It clones the port at the
commit the results were made with into `external/parkour_mjlab`, builds a
Python environment of its own there (the port needs mjlab 1.2.0; this
repository uses a later one), downloads PHP's five released motion bundles
from PHP's release and writes our split of them in the folder layout the port
reads. It needs git, uv and about 8 GB of disk. `./install.sh --with-php`
runs it as part of the installation.

## Train

```bash
baselines/php/train.sh all                 # five teachers, then the student
```

or stage by stage, which lets the five teachers train at once on five GPUs:

```bash
baselines/php/train.sh teacher low-step    # locomotion, low-step, high-step,
                                           # low-climb-76, high-climb-76
baselines/php/train.sh student             # from the newest teacher of each skill
```

Settings are environment variables, described at the top of `train.sh`.
The defaults are the port README's: 2,048 envs and 20,000 iterations for a
teacher, 1,024 envs and 30,000 iterations for the student. (The port's README
gives 200,000 iterations in its teacher command; its student command, its
released checkpoints and its registered default all say 20,000.) On one NVIDIA
RTX PRO 6000 Blackwell the five teachers took 24.9 hours in all and the
student 16. At these sizes an env takes about 21 MiB of GPU memory: 2,048 envs
do not fit a 32 GB card, 1,024 to 1,408 do (`TEACHER_ENVS=1024`).

Runs go to `external/parkour_mjlab/logs/rsl_rl/`, each with a `timing.json`:
the seconds from the start of the job to every checkpoint.

## Score

```bash
baselines/php/score.sh external/parkour_mjlab/logs/rsl_rl/g1_php_student/<run>
baselines/php/score.sh reference           # no policy: checks the scoring itself
```

For every checkpoint of the student and both terrain variants that no run
trains on, this writes `<run>/scores/it<N>_v<variant>.json` with the keys of
`svm eval`'s output: `clips_with_obstacles`, `crossed_all` and the headline
`crossed_all_on_feet`, and per clip `obstacles`, `crossed`, `lost`, `strayed`
and `distance`. There is no normalized return: the port's reward is not ours.
`SCORE=1 baselines/php/train.sh student` scores at the end of training.

With `reference` the robot is put on the reference at every step, and every
clip has to come out as crossed and on its feet.

## The same clips with our method

```bash
uv run svm train --clips php5 --runner.max-iterations 50001 \
  --runner.snapshot-interval 2500 --score True
uv run svm score --run-dir logs/SuperVisualMimic-G1/<run> --clips php5 \
  --variant 9 --out scores_v9
```

`php5` is our conversion of the same five bundles, with the same clips held
out. The first command scores terrain variant 8, the second variant 9; the
comparison counts the 20 held-out clips with obstacles on both, 40 trials, by
the clock.

## What was measured

PHP's pipeline through the port at the port's default scale, one seed: about
27 of 40 trials after 40.8 GPU-hours (24.9 for the teachers, 16 for the
student). The method's three seeds: 35 or more of 40 after 0.7 hours, 37 to 40
from 2.1 hours to the end of training at 3.9 hours. The port's default scale
is about a tenth of the samples of PHP's paper, and PHP's released student,
trained by its authors at the paper's scale, crosses 40 of 40
(`svm baseline php-student --clips php5`). The comparison is about the cost of
training, not about final quality.

## What is the port's and what is ours

| file | runs in | does |
| --- | --- | --- |
| `setup.sh` | bash | fetches the port, its environment and the bundles; writes the split |
| `make_split.py` | the port's environment | bundle folders of our training and held-out clips |
| `train.sh`, `train_port.py` | the port's environment (GPU) | trains teachers and student with the port's own script |
| `rollout_student.py` | the port's environment (GPU) | plays the student on every clip, records the robot |
| `score_rollouts.py` | this repository's environment (CPU) | scores the recording with our code |
| `score.sh` | bash | the two steps above, for every checkpoint |

**The split.** Our clip `<prefix>__<name>.npz` is the conversion of
`data/php_bundles/motions-<bundle>/<name>_motion.npz` and
`<name>_terrain.npy`. `make_split.py` maps by name and checks by content
(frame count, root path, boxes), and writes under `data/php_bundles_split/`:
`train/` and `test/`, our 266 training and 30 held-out clips in the five
folders the port expects, as symlinks; and `train_variants0-7/`, the training
clips with terrain files cut to their first eight variants. The port draws a
variant from all that a terrain file holds and has no other way to keep one
out of training; our own training uses variants 0 to 7. `train.sh` trains on
`train_variants0-7` (`SPLIT=.../train` trains on all ten, as the port does).

**The rollout is the port's**: its student task in its play configuration, as
its `scripts/play_php.py` builds it. That means the clip's own direction
commands by the clock, a depth image 3 to 4 control steps late, no
proprioceptive noise, no domain randomization, and the robot started on the
clip's first frame. Each clip plays once for its full length on the chosen
terrain variant.

**The score is ours.** `score_rollouts.py` replays the recorded steps through
the code `svm eval` uses, with the `anchor_pos` and `anchor_ori` rules of
`SuperVisualMimic-G1` read from its play configuration: the robot is `lost`
when its pelvis ends more than 0.25 m above or below the reference's or tilted
0.8 away from it. Two things are therefore not the port's:

- an episode runs to the end of its clip, as ours does for a policy that does
  not see the reference. The port's own terminations (torso more than 0.5 m
  from the reference's, tilt, a hand or foot more than 0.5 m off) are
  evaluated at each step and saved, and end nothing. `port_terminated` counts
  the clips on which one fired;
- the robot is held to the reference's pelvis, the anchor of our task, not to
  its torso, the port's.

**Differences that remain.**

- The policy's collision setting is the one it trained with, read from the
  run's `params/env.yaml`; the port's own player uses the default of 50
  whatever the training used.
- `score.sh` sets the foot friction to 1.0, as our evaluation has it, and
  turns on the port's training corruption of the depth image, as our policies
  are scored with their camera's noise. The port's play configuration has the
  robot model's friction of 0.6 and a clean image.
- The simulators are not the same build: the port runs mjlab 1.2.0 on
  mujoco-warp 3.5.0 with half-sphere mesh hands, this repository a later mjlab
  on mujoco-warp 3.16.0 with sphere hands. Each policy is played where it
  trained.
- Two runs with one seed do not give the same paths: the simulation on the GPU
  is not repeatable to the bit.

W&B: rsl_rl 5.0.1, which the port installs, opens its W&B run with a setting
the installed wandb no longer has; `train_port.py` drops that one argument and
changes nothing else. Runs log to TensorBoard files unless `WANDB=1` is set.
