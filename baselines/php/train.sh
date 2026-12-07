#!/usr/bin/env bash
# PHP's recipe through its mjlab port, on our split of PHP's clips: five PPO
# teachers, one per skill, then a depth student distilled from them.
#
#   baselines/php/train.sh all                 the five teachers, then the student
#   baselines/php/train.sh teacher low-step    one teacher
#   baselines/php/train.sh student             the student, from the newest teachers
#
# The teachers are independent of each other: five `teacher` runs can train at
# once on five GPUs, and a `student` run follows them.
#
# Skills: locomotion, low-step, high-step, low-climb-76, high-climb-76.
# Settings, as environment variables (defaults are the port's README's):
#   NAME            start of the run names (php): teachers are <NAME>-teacher-<skill>
#   TEACHER_ENVS    2048      TEACHER_ITERATIONS  20000
#   STUDENT_ENVS    1024      STUDENT_ITERATIONS  30000
#   SEED            the port's own (42)
#   SCORE=1         score every student checkpoint when it has trained (score.sh)
#   WANDB=1         log to Weights & Biases, project supervisualmimic
# On the paper's GPU the five teachers took 24.9 hours in all and the student
# 16. A run cannot resume. At these sizes an env takes about 21 MiB of GPU
# memory: 2,048 do not fit a 32 GB card, 1,024 to 1,408 do.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
require_setup

NAME=${NAME:-php}
# The training clips with terrain variants 0 to 7, as SuperVisualMimic trains.
SPLIT=${SPLIT:-$BUNDLES/train_variants0-7}
LOGGER=(--agent.logger=tensorboard)
if [ "${WANDB:-0}" = 1 ]; then
  export WANDB_MODE=online
  LOGGER=(--agent.logger=wandb --agent.wandb-project=supervisualmimic)
fi

# skill -> the name in the port's task id, and in its experiment folder.
task_name() {
  case $1 in
    locomotion) echo Locomotion ;; low-step) echo Low-Step ;; high-step) echo High-Step ;;
    low-climb-76) echo Low-Climb ;; high-climb-76) echo High-Climb ;;
    *) echo "[ERROR] Unknown skill $1" >&2; exit 2 ;;
  esac
}
experiment() {
  case $1 in
    locomotion) echo locomotion ;; low-step) echo low_step ;; high-step) echo high_step ;;
    low-climb-76) echo low_climb ;; high-climb-76) echo high_climb ;;
  esac
}
SKILLS=(locomotion low-step high-step low-climb-76 high-climb-76)

# train <task> <flags...>: one run of the port. Leaves its directory in RUN_DIR.
train() {
  local start log
  start=$(date +%s)
  log=$(mktemp)
  (cd "$PORT" && "$PORT_PYTHON" "$HERE/train_port.py" "$@" "${LOGGER[@]}" \
    ${SEED:+--agent.seed="$SEED"} --env.sim.mujoco.ccd-iterations=500) 2>&1 | tee "$log"
  RUN_DIR=$(cd "$PORT" && cd "$(run_dir_of "$log")" && pwd)
  rm -f "$log"
  write_timing "$RUN_DIR" "$start"
  echo "[INFO] Run directory: $RUN_DIR"
}

teacher() {
  local skill=$1
  train "Unitree-G1-PHP-$(task_name "$skill")-Teacher" \
    --env.scene.num-envs="${TEACHER_ENVS:-2048}" \
    --agent.max-iterations="${TEACHER_ITERATIONS:-20000}" \
    --agent.save-interval="${TEACHER_SAVE_INTERVAL:-2000}" \
    --env.commands.motion.dataset-dir="$SPLIT/php-motions-$skill-v1" \
    --agent.run-name="$NAME-teacher-$skill"
}

# The last checkpoint of the newest teacher run of a skill.
teacher_checkpoint() {
  local runs run
  runs=("$PORT/logs/rsl_rl/g1_php_$(experiment "$1")_teacher/"*"_$NAME-teacher-$1")
  run=${runs[-1]}
  if [ ! -d "$run" ]; then
    echo "[ERROR] No teacher run named $NAME-teacher-$1; train it first." >&2
    exit 1
  fi
  ls "$run"/model_*.pt | sort -V | tail -n 1
}

student() {
  local files="" skill file
  for skill in "${SKILLS[@]}"; do
    file=$(teacher_checkpoint "$skill")
    echo "[INFO] Teacher: $file"
    files+="${files:+, }'$file'"
  done
  train Unitree-G1-PHP-Student \
    --env.scene.num-envs="${STUDENT_ENVS:-1024}" \
    --agent.teacher-checkpoint-files="($files)" \
    --agent.max-iterations="${STUDENT_ITERATIONS:-30000}" \
    --agent.save-interval="${STUDENT_SAVE_INTERVAL:-1000}" \
    --env.commands.motion.dataset-dir="$SPLIT" \
    --agent.run-name="$NAME-student"
  if [ "${SCORE:-0}" = 1 ]; then
    bash "$HERE/score.sh" "$RUN_DIR"
  fi
}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
case ${1:-} in
  all) for skill in "${SKILLS[@]}"; do teacher "$skill"; done; student ;;
  teacher) teacher "${2:?name a skill: ${SKILLS[*]}}" ;;
  student) student ;;
  *) sed -n '/^# PHP.s recipe/,/^# memory:/p' "$HERE/train.sh"; exit 2 ;;
esac
