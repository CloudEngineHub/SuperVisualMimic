# Sourced by the scripts of this directory: where things are.
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$_here/../.." && pwd)
# data/ and external/ sit in the repository unless SVM_HOME moves them.
SVM_HOME=${SVM_HOME:-$REPO}
PORT=${PARKOUR_MJLAB_ROOT:-$SVM_HOME/external/parkour_mjlab}
PORT_PYTHON=$PORT/.venv/bin/python
HERE=$REPO/baselines/php
# Our split of PHP's bundles, as the port reads them (see make_split.py).
BUNDLES=$SVM_HOME/data/php_bundles_split
export SVM_HOME PARKOUR_MJLAB_ROOT=$PORT
export PYTHONUNBUFFERED=1
# Nothing here draws with OpenGL: the student's depth camera is mujoco-warp's.
export MUJOCO_GL=${MUJOCO_GL:-disable}
# The port logs to W&B only when asked to (WANDB=1 in train.sh).
export WANDB_MODE=${WANDB_MODE:-disabled}

require_setup() {
  if [ ! -x "$PORT_PYTHON" ] || [ ! -d "$BUNDLES/train" ]; then
    echo "[ERROR] The PHP baseline is not set up. Run: baselines/php/setup.sh" >&2
    exit 1
  fi
}

# run_dir_of <training log>: the run directory the port's train script named.
run_dir_of() {
  grep -m1 -o 'Logging experiment in directory: .*' "$1" | sed 's/.*directory: //'
}

# write_timing <run dir> <job start, seconds since the epoch>: how long the run
# took to reach each checkpoint, start-up included.
write_timing() {
  local run_dir=$1 start=$2 first=1 file iteration
  {
    printf '{"job_start": %s, "elapsed_seconds": %s, "checkpoints": {' "$start" "$(($(date +%s) - start))"
    for file in $(ls "$run_dir"/model_*.pt | sort -V); do
      iteration=${file##*model_}; iteration=${iteration%.pt}
      [ $first = 1 ] || printf ', '
      printf '"%s": %s' "$iteration" "$(($(stat -c %Y "$file") - start))"
      first=0
    done
    printf '}}\n'
  } > "$run_dir/timing.json"
}
