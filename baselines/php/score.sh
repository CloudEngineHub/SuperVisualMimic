#!/usr/bin/env bash
# Score a PHP student of the port as SuperVisualMimic's depth policy is scored.
#
#   baselines/php/score.sh <student run directory>     every checkpoint
#   baselines/php/score.sh reference                   no policy: checks the scoring
#
# The student plays every held-out clip in the port's own environment
# (rollout_student.py); the recording is scored with this repository's code
# (score_rollouts.py). For each model_<N>.pt and each terrain variant no run
# trains on, this writes <run>/scores/it<N>_v<variant>.json, whose
# crossed_all_on_feet counts the clips with obstacles on which the robot crossed
# every obstacle and ended on its feet. A checkpoint that has its score is
# skipped, so the script can run again while the student trains.
#
# The robot's feet have SuperVisualMimic's friction (1.0) and the depth image
# the port's training corruption, as our own policies are scored with their
# camera's noise. Settings, as environment variables:
#   VARIANTS   "8 9"     terrain variants
#   EVERY      1         score every n-th checkpoint
#   CLIPS      data/php_bundles_split/test      OURS   data/php5/test
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
require_setup
run=${1:?name the student run directory, or "reference"}
CLIPS=${CLIPS:-$BUNDLES/test}
OURS=${OURS:-$SVM_HOME/data/php5/test}

# score_one <output prefix> <rollout flags...>
score_one() {
  local out=$1
  shift
  "$PORT_PYTHON" "$HERE/rollout_student.py" "$@" --dataset-dir "$CLIPS" \
    --foot-friction 1.0 --output "$out.npz" > "$out.rollout.log" 2>&1 \
    || { echo "[ERROR] The rollout failed; see $out.rollout.log" >&2; exit 1; }
  (cd "$REPO" && uv run --frozen python baselines/php/score_rollouts.py \
    --rollouts "$out.npz" --output-file "$out.json" --check-against "$OURS") \
    | grep -E '^  (clips with obstacles|crossed them all|and on its feet|ended by)'
  rm -f "$out.npz" "$out.rollout.log"
}

if [ "$run" = reference ]; then
  out=${OUT:-$SVM_HOME/logs/php_reference}
  mkdir -p "$out"
  for variant in ${VARIANTS:-8 9}; do
    echo "[INFO] Reference, variant $variant"
    score_one "$out/reference_v$variant" --policy reference --variant "$variant"
  done
  exit 0
fi

run=$(cd "$run" && pwd)
mkdir -p "$run/scores"
n=0
for file in $(ls "$run"/model_*.pt | sort -V); do
  iteration=${file##*model_}; iteration=${iteration%.pt}
  n=$((n + 1))
  [ $(((n - 1) % ${EVERY:-1})) = 0 ] || continue
  for variant in ${VARIANTS:-8 9}; do
    out="$run/scores/it${iteration}_v${variant}"
    [ -s "$out.json" ] && continue
    echo "[INFO] Iteration $iteration, variant $variant"
    score_one "$out" --policy student --run-dir "$run" --checkpoint "model_$iteration.pt" \
      --variant "$variant" --depth-noise
  done
done
echo "[INFO] Scores in $run/scores"
