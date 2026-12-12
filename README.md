# SuperVisualMimic

**Learning Perceptive Humanoid Control in&nbsp;Hours**

Yilang&nbsp;Liu\*, Haoxiang&nbsp;You\*, Xihang&nbsp;Xu, Eric&nbsp;Yang&nbsp;Yu,
Yandong&nbsp;Ji, Songyuan&nbsp;Zhang, Chuchu&nbsp;Fan, Ian&nbsp;Abraham<br>
<sub>\* Equal contribution</sub>

[Project page](https://supervisualmimic.github.io/) ·
arXiv (coming soon) ·
[Live demo](https://supervisualmimic.github.io/#demo)

<p align="center">
  <a href="https://supervisualmimic.github.io/#vision">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/media/parkour-dark.gif">
      <img src="docs/media/parkour.gif" width="100%" alt="A simulated Unitree G1 jumps two gaps, climbs a 1.34 m wall, and rolls to its feet. Blue rays show the depth camera's field of view.">
    </picture>
  </a>
</p>

## Overview

SuperVisualMimic trains a **depth-based parkour policy** for the Unitree G1.
Training from scratch on one GPU takes **under 7 hours** for all 16
obstacle types or **under 2 hours** for the
[Perceptive Humanoid Parkour (PHP)](https://github.com/amazon-far/php_parkour) skill set.

1. **During training**, the visual policy and a motion tracker share a motor
   decoder. Both learn to follow reference motions in a world model that
   predicts how the robot moves over terrain.
2. **On the course**, the policy uses only an **87 × 58 depth image** from
   the onboard camera, proprioception, and a direction command.

## Get started

Use Linux with an NVIDIA GPU and a recent driver. The installer sets up
`uv`, creates the Python environment, and downloads both [motion datasets](docs/DATA.md).

```bash
git clone https://github.com/SuperVisualMimic/SuperVisualMimic.git
cd SuperVisualMimic
./install.sh
```

| Run | What you train | Mean time |
| --- | --- | --- |
| [Parkour16](#parkour16) | One policy for all 16 obstacle types | 6.9 hours |
| [PHP5](#php5) | One policy on five PHP motion bundles | 1.6 hours |
| [Baselines](#baselines) | Tracker, distillation, PPO, or PHP | [Results](baselines/README.md) |

We averaged three runs per training set on one NVIDIA RTX PRO 6000 Blackwell
(96 GB) with 4,096 parallel environments.

## 🏃 Try the demo

<p align="center">
  <a href="https://supervisualmimic.github.io/#demo">
    <img src="docs/media/web-demo.gif" width="520" alt="A user steers the G1 over a box in the browser simulator.">
  </a>
</p>

<p align="center">
  <a href="https://supervisualmimic.github.io/#demo"><strong>Try the G1 in your browser →</strong></a><br>
  Steer the robot or build your own course. No installation required.
</p>

## Training

### Parkour16

```bash
uv run svm train --clips parkour16 \
  --runner.max-iterations 90001
```

### PHP5

```bash
uv run svm train --clips php5 \
  --runner.max-iterations 20001 \
  --runner.snapshot-interval 2500
```

Both commands save checkpoints in `logs/SuperVisualMimic-G1/<run>/snapshots/`.

For 24–32 GB GPUs, add `--num-envs 2048` and `--runner.policy.batch-size 2048`
to either command. These settings change training time and performance.

## Baselines

### Motion tracking and distillation

Train the state-based tracker once.

```bash
uv run svm baseline tracker
```

Choose one student. Both use the latest saved tracker as their teacher.

```bash
# DAgger
uv run svm baseline distill \
  --teacher-decoder True
```

```bash
# DAgger + PPO
uv run svm baseline distill-ppo
```

### PPO

```bash
# Model-free PPO
uv run svm baseline ppo
```

```bash
# Model-based PPO
uv run svm baseline wm-ppo
```

### Perceptive Humanoid Parkour

Train [five teachers and one student](baselines/php/README.md) using the mjlab port of PHP.

```bash
baselines/php/setup.sh
baselines/php/train.sh all
```

## Acknowledgments

SuperVisualMimic builds on [SuperMimic](https://github.com/HybridRobotics/supermimic).
We use motions from [PHP](https://github.com/amazon-far/php_parkour) and
[parkour_mjlab](https://github.com/yhx1203/parkour_mjlab) for the PHP baseline.

[Apache 2.0](LICENSE) · [Third-party notices](NOTICE)
