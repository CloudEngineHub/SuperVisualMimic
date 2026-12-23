<h1 align="center">SuperVisualMimic</h1>

<p align="center">
  <strong>Learning Perceptive Humanoid Control in&nbsp;Hours</strong>
</p>

<p align="center">
  <a href="https://yilangliu.github.io/">Yilang&nbsp;Liu</a><sup>*</sup>,
  <a href="https://haoxiangyou.github.io">Haoxiang&nbsp;You</a><sup>*</sup>,
  <a href="https://xihangyu630.github.io">Xihang&nbsp;Yu</a><sup>*</sup>,
  <a href="https://ericyangyu.github.io">Eric&nbsp;Yang&nbsp;Yu</a><sup>*</sup>,
  <a href="https://yandongji.github.io">Yandong&nbsp;Ji</a>,<br>
  <a href="https://syzhang092218-source.github.io">Songyuan&nbsp;Zhang</a>,
  <a href="https://jy-him4u.github.io/jaeyoun/">Jaeyoun&nbsp;Choi</a>,
  <a href="https://citp.princeton.edu/people/zeyu-shen">Zeyu&nbsp;Shen</a>,
  <a href="https://aeroastro.mit.edu/people/luca-carlone/">Luca&nbsp;Carlone</a>,
  <a href="https://chuchu.mit.edu">Chuchu&nbsp;Fan</a>,
  <a href="https://profiles.sydney.edu.au/ian.abraham">Ian&nbsp;Abraham</a><br>
  <sub>* Equal contribution</sub>
</p>

<p align="center">
  <a href="https://supervisualmimic.github.io/"><img src="docs/media/button-project-page.svg" height="36" alt="Project page"></a>
  &nbsp;
  <a href="https://supervisualmimic.github.io/#demo"><img src="docs/media/button-live-demo.svg" height="36" alt="Live demo"></a>
  &nbsp;
  <a href="https://arxiv.org/abs/2612.23596"><img src="docs/media/button-arxiv.svg" height="36" alt="arXiv"></a>
</p>

<p align="center">
  <a href="https://supervisualmimic.github.io/#vision">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/media/parkour-dark.gif">
      <img src="docs/media/parkour.gif" width="100%" alt="A simulated Unitree G1 jumps two gaps, climbs a 1.34 m wall, and rolls to its feet. Blue rays show the depth camera's field of view.">
    </picture>
  </a>
</p>

SuperVisualMimic trains depth-based perceptive humanoid control from scratch on a single GPU.
With **one policy**, the Unitree G1 learns to jump gaps, climb walls, and roll to its feet,
choosing each skill on its own from the terrain ahead and the user's command.

Training takes **under 7 hours** for all 16 obstacle types or
**under 2 hours** for the [Perceptive Humanoid Parkour (PHP)](https://github.com/amazon-far/php_parkour) skill set.

[Demo](#try-the-demo) · [Training](#training) · [Baselines](#baselines) · [Hardware](#hardware)

## Try the demo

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

### Installation

Use Linux with an NVIDIA GPU and a recent driver. The installer sets up
`uv`, creates the Python environment, and downloads both [motion datasets](docs/DATA.md).

```bash
git clone https://github.com/SuperVisualMimic/SuperVisualMimic.git
cd SuperVisualMimic
./install.sh
```

### Choose a training set

Train SuperVisualMimic on all 16 obstacle types with **Parkour16**, or choose
**PHP5** for a shorter run on five PHP motion bundles.

| Run | Iteration | Mean time |
| --- | ---: | ---: |
| [Parkour16](#parkour16) | 90,000 | 6.9 h |
| [PHP5](#php5) | 20,000 | 1.6 h |

We measured time to the listed checkpoint over three runs per training set on
one NVIDIA RTX PRO 6000 Blackwell (96 GB) with 4,096 parallel environments.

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

See the [baseline guide](baselines/README.md) for configurations and results.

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

### PHP baseline

This runs [PHP’s training method](baselines/php/README.md) on the same clips as PHP5.
It trains five teachers, then distills them into one student.

```bash
baselines/php/setup.sh
baselines/php/train.sh all
```

## Hardware

SuperVisualMimic policies run on a physical Unitree G1 using onboard depth and proprioception. Below are some examples.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://supervisualmimic.github.io/#hardware"><img src="docs/media/hardware-dash.gif" width="100%" alt="A Unitree G1 runs up to a box in a lab, vaults over it, and lands on its feet."></a><br>
      <strong>Dash vault</strong> · 50.8 cm box
    </td>
    <td align="center" width="50%">
      <a href="https://supervisualmimic.github.io/#hardware"><img src="docs/media/hardware-gap.gif" width="100%" alt="A Unitree G1 runs onto a platform, jumps across a gap to a second platform, and runs off."></a><br>
      <strong>Gap jump</strong> · 40 cm gap
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://supervisualmimic.github.io/#hardware"><img src="docs/media/hardware-step.gif" width="100%" alt="A Unitree G1 runs up to a box, steps onto it with one foot, and continues down the far side."></a><br>
      <strong>Box step</strong> · 38.1 cm box
    </td>
    <td align="center" width="50%">
      <a href="https://supervisualmimic.github.io/#hardware"><img src="docs/media/hardware-climb.gif" width="100%" alt="A Unitree G1 walks up to a box, climbs onto it using its hands, stands up, and steps down the far side."></a><br>
      <strong>Box climb</strong> · 50.8 cm box
    </td>
  </tr>
</table>

We plan to release our setup for hardware deployment very soon. Please stay tuned!

## Acknowledgments

SuperVisualMimic builds on [SuperMimic](https://github.com/HybridRobotics/supermimic).
We use motions from [PHP](https://github.com/amazon-far/php_parkour) and
[parkour_mjlab](https://github.com/yhx1203/parkour_mjlab) for the PHP baseline.

[Apache 2.0](LICENSE) · [Third-party notices](NOTICE)
