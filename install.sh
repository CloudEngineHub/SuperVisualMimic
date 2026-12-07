#!/usr/bin/env bash
# Install SuperVisualMimic: the Python environment and the clips. Run from a
# clone of the repository; safe to run again.
#
#   ./install.sh                everything a first run needs (about 7 GB)
#   ./install.sh --with-php     also the PHP baselines (about 8 GB more)
#   ./install.sh --no-data      the environment only
#
# What it does, each step skipped when already done:
#   1. installs uv, the Python package manager, if the machine has none;
#   2. creates .venv with Python 3.13 and every dependency at the versions of
#      uv.lock (uv sync);
#   3. downloads the clips, checks them against their checksums and unpacks
#      them into data/ (svm download);
#   4. with --with-php: PHP's released student, and PHP's training recipe in
#      an environment of its own (baselines/php/setup.sh).
#
# Needs Linux, git, curl or wget and, for training and evaluation, an NVIDIA
# GPU with a recent driver. SVM_HOME=<directory> puts data/ and external/
# there instead of in the repository.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

with_php=0 data=1
for arg in "$@"; do
  case $arg in
    --with-php) with_php=1 ;;
    --no-data) data=0 ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) echo "[ERROR] Unknown option $arg (see ./install.sh --help)" >&2; exit 2 ;;
  esac
done

step() { printf '\n==> %s\n' "$*"; }

if [ "$(uname -s)" != Linux ]; then
  echo "[WARN] Only Linux is tested; the simulator needs an NVIDIA GPU."
fi
if ! command -v nvidia-smi > /dev/null; then
  echo "[WARN] nvidia-smi not found: without an NVIDIA GPU the package installs,"
  echo "       but training and evaluation will not run."
fi

step "uv"
if ! command -v uv > /dev/null; then
  # uv's own installer puts it in ~/.local/bin.
  export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v uv > /dev/null; then
  echo "Installing uv (https://docs.astral.sh/uv) into ~/.local/bin"
  if command -v curl > /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  elif command -v wget > /dev/null; then
    wget -qO- https://astral.sh/uv/install.sh | sh
  else
    echo "[ERROR] Neither curl nor wget is installed; install one, or uv itself." >&2
    exit 1
  fi
fi
uv --version

step "Python environment (.venv)"
uv sync --frozen

if [ $data = 1 ]; then
  step "Clips"
  uv run --frozen svm download
fi

if [ $with_php = 1 ]; then
  step "PHP's released student"
  uv run --frozen svm download php-student
  step "PHP's training recipe"
  bash baselines/php/setup.sh
fi

step "Check"
uv run --frozen svm check || true

cat <<'DONE'

Installed. From here:
  uv run svm train                train the method (see README.md for GPU memory)
  uv run svm eval --checkpoint-dir logs/SuperVisualMimic-G1/<run>
                                  score it on the held-out clips
  uv run svm baseline --help      the baselines
DONE
