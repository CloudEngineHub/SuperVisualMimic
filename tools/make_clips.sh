#!/usr/bin/env bash
# Make clips of your own with PHP's motion matcher, the way the clips of the
# paper were made.
#
#   tools/make_clips.sh setup
#       Once: PHP's motion matcher and its motion databases, in an environment
#       of their own under external/ (about 0.7 GB). No manual step.
#   tools/make_clips.sh scenario <name>...
#       PHP's own scenarios, one obstacle per clip: low_speed_climb_76,
#       high_speed_hurdle, high_speed_dash_vault, ... (`list` prints them).
#   tools/make_clips.sh courses [options]
#       Courses of several obstacles (src/supervisualmimic/scripts/php_courses.py):
#       --count 160  --obstacles all  --lengths "(2,3)"  --seed 0  --name <name>
#       --kind locomotion --first 100 --count 500   more locomotion clips
#   tools/make_clips.sh list
#       PHP's scenario names.
#
# `scenario` and `courses` leave PHP's motion/terrain pairs in
# data/php_generated/motion_matching_results/<name>/ and convert them to clips
# in data/$OUT/ (OUT=my_clips by default), leaving out pairs whose reference
# sinks more than 2 cm into a box. Then:
#
#   uv run svm split --input-dir data/my_clips --output-dir data/my_set
#   uv run svm train --clips my_set
#
# JOBS=<n> sets the number of processes (default: one per CPU).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SVM_HOME=${SVM_HOME:-$REPO}
PHP=$SVM_HOME/external/php_parkour
PHP_PYTHON=$PHP/motion_matching/.venv/bin/python
export PHP_MOTION_DATABASE_DIR=$SVM_HOME/external/php_databases
WORK=$SVM_HOME/data/php_generated
OUT=$SVM_HOME/data/${OUT:-my_clips}

PHP_URL=https://github.com/amazon-far/php_parkour.git
PHP_COMMIT=c7c9ce3

setup() {
  echo "==> PHP in $PHP"
  if [ ! -d "$PHP/.git" ]; then
    mkdir -p "$(dirname "$PHP")"
    git clone --quiet "$PHP_URL" "$PHP"
  fi
  git -C "$PHP" checkout --quiet "$PHP_COMMIT"
  echo "==> Its motion matcher's environment (Python 3.10)"
  if [ ! -x "$PHP_PYTHON" ]; then
    uv venv --quiet --python 3.10 "$PHP/motion_matching/.venv"
  fi
  uv pip install --quiet --python "$PHP_PYTHON" -e "$PHP/motion_matching"
  echo "==> Its motion databases, from PHP's release"
  "$PHP_PYTHON" "$PHP/scripts/download_assets.py" databases
  echo "Set up. Next: tools/make_clips.sh scenario low_speed_climb_76"
}

require_setup() {
  if [ ! -x "$PHP_PYTHON" ] || [ ! -d "$PHP_MOTION_DATABASE_DIR" ]; then
    echo "[ERROR] PHP's motion matcher is not set up. Run: tools/make_clips.sh setup" >&2
    exit 1
  fi
  mkdir -p "$WORK"
}

# convert <name>: the pairs of one generated scenario to clips in $OUT.
convert() {
  (cd "$REPO" && uv run --frozen svm convert \
    --input "$WORK/motion_matching_results/$1" --output-dir "$OUT" \
    --prefix "$1" --max-sink 0.02)
}

case ${1:-} in
  setup) setup ;;
  list)
    require_setup
    (cd "$WORK" && "$PHP_PYTHON" -c "
import inspect, motion_matching.scenarios.builtin as builtin
for name, value in vars(builtin).items():
    if inspect.isfunction(value) and not name.startswith('_') and value.__module__ == builtin.__name__:
        print(name)") ;;
  scenario)
    require_setup
    shift
    [ $# -gt 0 ] || { echo "[ERROR] Name a scenario (tools/make_clips.sh list)." >&2; exit 2; }
    for name in "$@"; do
      (cd "$WORK" && "$PHP_PYTHON" -m motion_matching.run --mode generate \
        --scenario "$name" ${JOBS:+--jobs "$JOBS"})
      convert "$name"
    done ;;
  courses)
    require_setup
    shift
    name=courses
    args=("$@")
    for ((i = 0; i < ${#args[@]}; i++)); do
      case ${args[i]} in
        --kind) [ "${args[i + 1]:-}" = locomotion ] && [ "$name" = courses ] && name=locomotion ;;
        --name) name=${args[i + 1]} ;;
      esac
    done
    (cd "$WORK" && "$PHP_PYTHON" "$REPO/src/supervisualmimic/scripts/php_courses.py" \
      ${JOBS:+--jobs "$JOBS"} "$@")
    convert "$name" ;;
  *) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 2 ;;
esac
