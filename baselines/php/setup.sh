#!/usr/bin/env bash
# Set up PHP's training recipe as a baseline. Run once; it is safe to run again.
#
#   baselines/php/setup.sh
#
# It fetches, with no manual step:
#   1. the mjlab port of PHP (parkour_mjlab) at the commit the results were
#      made with, into external/parkour_mjlab, with a Python environment of its
#      own (the port needs an older mjlab than this repository);
#   2. PHP's five released motion bundles and our clips of them (about 350 MB);
#   3. our split of the bundles into training and held-out clips, in the folder
#      layout the port reads (data/php_bundles_split).
#
# Needs git, uv and about 8 GB of disk. Nothing is installed outside the
# repository (or SVM_HOME).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

PORT_URL=https://github.com/yhx1203/parkour_mjlab.git
PORT_COMMIT=0e2cb60f4af9645ea9fc0a9645ae752129f80645

echo "==> PHP's mjlab port in $PORT"
if [ ! -d "$PORT/.git" ]; then
  mkdir -p "$(dirname "$PORT")"
  git clone --quiet "$PORT_URL" "$PORT"
fi
if [ "$(git -C "$PORT" rev-parse HEAD)" != "$PORT_COMMIT" ]; then
  git -C "$PORT" fetch --quiet origin
  git -C "$PORT" checkout --quiet "$PORT_COMMIT"
fi

echo "==> Its Python environment (Python 3.11, mjlab 1.2.0)"
if [ ! -x "$PORT_PYTHON" ]; then
  uv venv --quiet --python 3.11 "$PORT/.venv"
fi
uv pip install --quiet --python "$PORT_PYTHON" -e "$PORT"

echo "==> PHP's motion bundles and our clips of them"
(cd "$REPO" && uv run --frozen svm download php-bundles php5)

echo "==> Our split, in the port's layout"
"$PORT_PYTHON" "$HERE/make_split.py" --train-variants 8

# The port registers its tasks on the bundles at its own default place, as its
# README has them. Training here names the split instead (train.sh).
for skill in locomotion low-step high-step low-climb-76 high-climb-76; do
  folder=$PORT/src/assets/motions/php_motion/php-motions-$skill-v1
  mkdir -p "$folder"
  for file in "$SVM_HOME/data/php_bundles/motions-$skill"/*_motion.npz \
              "$SVM_HOME/data/php_bundles/motions-$skill"/*_terrain.npy; do
    ln -sf "$file" "$folder/"
  done
done

echo "==> Check"
(cd "$PORT" && PHP_ONLY=1 "$PORT_PYTHON" -c "
import torch, mjlab.tasks, src.tasks
from mjlab.tasks.registry import list_tasks
tasks = [t for t in list_tasks() if 'PHP' in t]
assert 'Unitree-G1-PHP-Student' in tasks, tasks
print('  tasks:', ', '.join(tasks))
print('  GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none found')
")
echo "The PHP baseline is set up. Next: baselines/php/train.sh all"
