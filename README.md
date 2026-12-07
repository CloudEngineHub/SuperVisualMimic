# SuperVisualMimic

**Super Visual Mimic: Learning Perceptive Humanoid Control in Hours**

[Project page and live demo](https://supervisualmimic.github.io)

<!-- TODO before release: add the paper link here and the BibTeX entry under "Citation". -->

One depth policy for a Unitree G1 that crosses sixteen kinds of obstacle
(steps, climbs, hurdles, vaults, rolls) from an onboard depth image, a
direction command and proprioception. It is trained from scratch in one run of
7.6 hours on one GPU, by differentiating a motion-tracking return through a
learned, terrain-aware world model. A state-based tracker is trained alongside
in the same run and shares the policy's decoder; at deployment only the depth
encoder and the decoder run.

The repository holds the method, the baselines it is compared with, the
evaluation and the controller for the real robot. Everything is in simulation
(MuJoCo Warp through [mjlab](https://github.com/mujocolab/mjlab)) unless
`robot/` says otherwise. The results, and a demo of the trained policy that
runs in the browser, are on the project page.

## Quick start

Linux with an NVIDIA GPU:

```bash
git clone https://github.com/SuperVisualMimic/SuperVisualMimic.git
cd SuperVisualMimic
./install.sh
uv run svm train
uv run svm eval --checkpoint-dir logs/SuperVisualMimic-G1/<run>
```

`./install.sh` needs no manual step. It installs [uv](https://docs.astral.sh/uv/)
if the machine has none, creates `.venv` with Python 3.13 and every dependency
at the versions of `uv.lock`, then downloads the motion clips, checks them
against their checksums and unpacks them (about 7 GB of disk in all, 340 MB of
it downloaded data). It can be run again at any time; what is already there is
skipped. `uv run svm check` reports what is installed and what is missing.

`uv run svm train` trains the method and prints the directory of the run;
[Train](#train) has the sizes that fit smaller GPUs and a setting that checks
in a few minutes that training runs. `uv run svm eval` plays a run's policy on
the 296 held-out clips, on terrain it never trained on, and prints how many of
the 185 clips with obstacles it crossed and ended on its feet. The first run
of either compiles the simulator's kernels, which takes a few minutes.

## The `svm` command

Everything runs through one command, `uv run svm <command>`:

| command | what it does |
| --- | --- |
| `download` | fetch the clips, and PHP's files for its baselines |
| `train` | train the method or a variant of it (`--recipe`) |
| `eval` | score a trained policy on a clip set |
| `baseline <name>` | train or evaluate a baseline |
| `score` | score every checkpoint a run kept along its training |
| `export`, `sim2sim`, `rehearse` | take a policy out of the training simulator |
| `recipes`, `check` | list what can be trained; report the installation |

`uv run svm` lists them all, and `uv run svm <command> --help` shows a
command's flags.

## Train

```bash
uv run svm train
```

trains the method as in the paper: 4,096 simulated robots, 100,000 iterations,
7.6 hours on one 96 GB GPU (an NVIDIA RTX PRO 6000 Blackwell). A run writes
`logs/SuperVisualMimic-G1/<timestamp>/` with the latest weights, `run.json`
(what it was trained as) and a checkpoint every 5,000 iterations in
`snapshots/<iteration>/`. Add `--score True` to score every checkpoint on the
held-out clips when training ends.

A recipe is a complete setting of a run. `uv run svm recipes` lists them:

| recipe | what | hours |
| --- | --- | --- |
| `ours` (default) | the method: depth policy and state-based tracker in one run | 7.6 |
| `no-tracker` | the depth encoder drives every robot | 10.4 |
| `robust` | the method under pushes and randomized motor gains | 7.5 |
| `deploy` | `robust`, with a random delay between an action and the motors | 7.6 |
| `tracker`, `distill`, `distill-ppo`, `ppo`, `wm-ppo` | the [baselines](#baselines) | 4.1 to 21 |

Any flag changes the recipe it is given with:

```bash
uv run svm train --env.seed 2                         # another seed
uv run svm train --recipe no-tracker --runner.run-name my-run
uv run svm train --clips php5 --runner.max-iterations 50001 \
  --runner.snapshot-interval 2500 --score True        # PHP's five bundles: 4 hours
uv run svm train --runner.wm-terrain-features False   # ablation: a model blind to terrain
```

**GPU memory decides the size of a run.** At the paper's size the method does
not fit a 32 GB card. Smaller settings that do:

| flags | memory | note |
| --- | --- | --- |
| `--runner.policy.batch-size 2048` | 25 GB on the clips of `php5` | on an RTX 5090, 36 of 40 held-out obstacle trials after 0.4 hours and 40 of 40 after 1.2 |
| `--num-envs 2048 --runner.policy.batch-size 2048` | 22 GB | half-size: learns less per iteration |
| `--num-envs 1024 --runner.policy.batch-size 1024 --runner.max-iterations 131` | 6 GB | a few minutes: checks that training runs |

`svm train` warns before a run that is known not to fit.

Training logs to [Weights & Biases](https://wandb.ai) (project
`supervisualmimic`) when the machine is logged in (`uv run wandb login`), and
trains without it otherwise.

## Evaluate

```bash
uv run svm eval --checkpoint-dir logs/SuperVisualMimic-G1/<run>
uv run svm eval --checkpoint-dir logs/SuperVisualMimic-G1/<run>/snapshots/50000
```

No flag has to repeat how the checkpoint was trained: the model is built from
the run's `run.json`. By default the depth policy plays the held-out clips of
the sixteen-kind set on terrain variant 8 (training uses variants 0 to 7), with
the direction commands given by the clock, as recorded in each clip. The
summary counts the clips on which the robot crossed every obstacle and ended on
its feet. Useful additions:

| flag | effect |
| --- | --- |
| `--commander.enabled True` | commands follow the robot's progress along the route, not the clock |
| `--clips php5` | another clip set of `data/` (`--motion-file <glob>` for any clips) |
| `--variant 9` | the other terrain variant that training never uses |
| `--interface motion` | score the state-based tracker of the run, which reads the reference |
| `--box-shift 0.1` | every obstacle moved 0.1 m along the path |
| `--box-height-scale 1.1` | every obstacle 10% taller |
| `--push-speed 0.5` | pushes every 1 to 3 s |
| `--action-lag 2` | every action reaches the motors 2 physics steps (10 ms) late |
| `--hide-boxes True` | the camera sees bare ground: how much the policy relies on depth |
| `--video-dir videos --max-envs 40` | one MP4 per clip, with the depth image inset |
| `--output-file eval.json` | the summary and every per-clip score |

The top of [`evaluate.py`](src/supervisualmimic/scripts/evaluate.py) explains
every score in the output file.

`uv run svm score --run-dir <run>` scores every snapshot of a run, by the clock
and with the commander, and prints the run's final score as the paper reports
it: the mean over its last four snapshots.

## Baselines

Every baseline trains the same depth policy on the same robot, camera, clips
and episode rules; only how the policy is trained differs.
[`baselines/README.md`](baselines/README.md) has the results and the details.

```bash
uv run svm baseline --help        # the list
uv run svm baseline tracker       # state-based tracker: the students' teacher
uv run svm baseline distill       # DAgger student of the newest tracker under logs/
uv run svm baseline distill-ppo   # student trained as PHP's: imitation, then PPO mixed in
uv run svm baseline ppo           # PPO from depth in the simulator
uv run svm baseline wm-ppo        # PPO on the world model's imagined rollouts
```

Two more use [Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour)
(PHP) itself. They are optional and fetched on demand, or all at once with
`./install.sh --with-php`:

```bash
uv run svm download php-student && uv run svm baseline php-student   # PHP's released student
baselines/php/setup.sh && baselines/php/train.sh all                 # PHP's training recipe
```

## Data

`uv run svm download` fetches the motion clips into `data/`:

| name | contents |
| --- | --- |
| `parkour16` | the clips of the paper: sixteen obstacle kinds alone and in courses, 1,322 to train on and 296 held out |
| `php5` | PHP's five released bundles in our format: 266 to train on and 30 held out |

A clip is one `.npz` file: a reference motion at 50 Hz, the boxes it was
generated on in ten terrain variants and a direction command for every frame.
[`docs/DATA.md`](docs/DATA.md) describes the format, how the clips were made
with PHP's motion matcher, how to make your own, and how to fetch the files on
a machine without internet access.

## Export, plain MuJoCo and the robot

```bash
uv run svm export --checkpoint-dir logs/SuperVisualMimic-G1/<run> --out deploy/<name>
uv run svm sim2sim --deploy deploy/<name>
uv run svm rehearse --deploy deploy/<name>
```

`export` writes the MuJoCo model, the policy as ONNX and what a runner needs to
know about both. `sim2sim` plays the held-out clips with them in MuJoCo's own
engine on the CPU, with nothing of the training code in the loop, and can
perturb the simulation (`--gain-scale`, `--action-delay`, `--foot-friction`,
`--payload`). [`robot/`](robot/README.md) holds the code that runs an export on
the real G1; `rehearse` plays the same clips through that code against a
simulated robot and camera with a real camera's frame rate and latency.

## Layout

| path | what |
| --- | --- |
| `src/supervisualmimic/recipes.py` | the named training runs: the method, its variants, the baselines |
| `src/supervisualmimic/terrain/` | box obstacles, terrain features for the world model, the analytic depth camera and its noise, crossing score, commander |
| `src/supervisualmimic/tasks/` | the tasks and the depth-and-direction interface |
| `src/supervisualmimic/runners/`, `learners/` | training loop, world-model and policy updates, the baselines' runners |
| `src/supervisualmimic/scripts/` | what the `svm` commands run |
| `baselines/` | the baselines' results, and PHP's recipe through its mjlab port |
| `tools/` | making clips of your own with PHP's motion matcher |
| `robot/` | the controller for the real G1 and its tests; the hardware adapters are not yet run on a robot |
| `docs/` | the data: what is downloaded, the clip format, making your own |
| `tests/` | unit tests (`uv run pytest`) |

## Citation

<!-- TODO before release: BibTeX of the paper. -->

## Acknowledgements

SuperVisualMimic is built on [SuperMimic](https://github.com/HybridRobotics/supermimic)
([paper](https://arxiv.org/abs/2610.28480)) by Qiayuan Liao, Yiyang Shao,
Junfeng Long, Kevin Zakka, Roberto Horowitz, Pieter Abbeel and Koushil
Sreenath: the world model, the training loop and the tracking task are theirs,
extended here to terrain and vision. The motions come from the motion matcher
and data of [Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour),
and its recipe runs as a baseline through the
[parkour_mjlab](https://github.com/yhx1203/parkour_mjlab) port.
[`NOTICE`](NOTICE) lists what comes from where.

## License

Released under the [Apache License 2.0](LICENSE). See [`NOTICE`](NOTICE) for
the parts derived from SuperMimic and for third-party material.
