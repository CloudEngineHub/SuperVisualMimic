# Baselines

Every baseline here trains the same depth policy as the method: the same
actor, robot, camera model, clips, reset sampling and episode rules, and the
same evaluation. Only how the policy is trained differs. The exceptions are
the two PHP baselines at the end, which run PHP's own policy or PHP's own
training code and are scored with our rule.

| baseline | what it is | command |
| --- | --- | --- |
| `tracker` | State-based tracker alone. It reads the reference motion at every step, so it is not a depth policy: it marks what the data and the world model allow, and it is the teacher of the students. | `uv run svm baseline tracker` |
| `distill` | Two stages: the tracker, then a depth student that imitates it by DAgger in the simulator. | `uv run svm baseline distill` |
| `distill` from the decoder | The same student, started from the teacher's decoder with a fresh depth encoder. | `uv run svm baseline distill --teacher-decoder True` |
| `distill-ppo` | The student trained as PHP trains its own: imitation at first, with PPO's share of the loss growing to 0.9 over 10,000 iterations. | `uv run svm baseline distill-ppo` |
| `ppo` | PPO on the tracking reward, from depth in the simulator, with a privileged critic. | `uv run svm baseline ppo` |
| `wm-ppo` | The method with PPO on the world model's imagined rollouts in place of backpropagation through them. | `uv run svm baseline wm-ppo` |
| `php-student` | PHP's released depth student, played in our evaluation. | `uv run svm baseline php-student` |
| PHP's recipe | PHP's five teachers and distilled student, trained by its mjlab port on our split of PHP's clips. | [`php/`](php/README.md) |

`uv run svm baseline --help` prints the list. A baseline that is trained takes
every flag of `svm train` (`--env.seed 2`, `--clips php5`, `--num-envs`,
`--score True`, ...) and writes a run directory like the method's, which
`svm eval` and `svm score` read the same way.

## Running them

```bash
# One stage.
uv run svm baseline ppo --score True
uv run svm baseline wm-ppo --score True

# Two stages: the teacher first, then a student of it.
uv run svm baseline tracker
uv run svm baseline distill --score True
```

A student imitates the tracker named by `--teacher <run directory>`. Without
the flag it takes the newest run of `svm baseline tracker` under `logs/` that
has written its weights, and prints which one it took. `--score True` ends a
run by scoring every checkpoint it kept on the held-out clips, by the clock
and with the commander (see `svm score`), and prints the run's final score.

An iteration of `distill`, `distill-ppo` and `ppo` is 24 control steps of
every robot followed by one update, so these runs have far fewer iterations
than the method's, whose iteration is one control step of every robot, with
an update every two or three of them.

## Results

One NVIDIA RTX PRO 6000 Blackwell (96 GB), 4,096 robots, the sixteen-kind
clip set, from scratch. A score is the number of the 185 held-out clips with
obstacles on which the robot crossed every obstacle and ended on its feet, on
terrain that training never uses, averaged over commands by the clock and by
the commander; a final score is the mean over a run's last four checkpoints.
One number per seed.

| | hours, in all | final score, of 185 |
| --- | --- | --- |
| **Ours** (`svm train`) | 7.6 | 162.9 / 163.9 / 154.9 |
| `tracker` (reads the reference; by the clock) | 4.1 | 184.0 |
| `tracker`, then `distill` | 4.1 + 6.3 | 116.6 / 107.5 / 115.6 |
| `tracker`, then `distill --teacher-decoder True` | 4.1 + 6.3 | 117.2 / 118.1 / 118.2 |
| `tracker`, then `distill-ppo` | 4.1 + 8.2 | 126.8 / 126.1 / 133.5 |
| `wm-ppo` | 11.2 | 0.1 / 0.0 / 0.1 |
| `ppo` | 21 | 0.0 / 0.5 / 0.2 |

The students learn quickly once their teacher exists and level off below the
method. PPO crosses at most two clips at any checkpoint of any seed, whether
on the world model's rollouts or from depth in the simulator.

Notes on the settings, all of which are the recipes' defaults:

- `ppo` uses an initial action noise of 0.5 and no entropy bonus. With the
  usual settings (noise 1.0, or 0.5 with the entropy bonus) it learns to end
  its episodes within a few hundred iterations.
- `distill-ppo` takes 2 x 96 gradient steps per iteration, as PHP's student
  does. With 2 x 8 the KL rule holds the learning rate at its floor once PPO
  has a share of the loss, and the student stops learning.
- `tracker` keeps a checkpoint every 2,500 iterations, the students every 500,
  `ppo` every 1,000 and `wm-ppo` every 2,000.

## The PHP baselines

[Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) (PHP)
is the source of the motion data and the closest prior system: five PPO
teachers that read a height map, one per skill, distilled into one depth
student.

**Its released student** is two ONNX files from PHP's own release:

```bash
uv run svm download php-student
uv run svm baseline php-student                      # the sixteen-kind held-out clips
uv run svm baseline php-student --clips php5         # PHP's own five bundles
uv run svm baseline php-student --commander.enabled True
```

It gets the camera it was trained with (the robot's limbs in view, depth
noise, an image 3 to 4 control steps late), each by our model of it, and is
scored as our depth policy is. It was trained by its authors on steps and
76 cm climbs, at a scale and cost that are not published: on the sixteen-kind
set its score marks scope, not a comparison of methods.

**Its training recipe** runs through the public mjlab port of PHP, in an
environment of its own, on the clips of PHP's five bundles that our runs on
those clips train on. [`php/README.md`](php/README.md) has the two commands
and what the comparison does and does not show.
