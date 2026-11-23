#!/usr/bin/env bash
# Wriggle — start from source on macOS (double-click in Finder).
# Uses .venv made by install.command; without it, the conda environment "wormtrack" if there is one.
cd "$(dirname "$0")" || exit 1
if [ -d .venv ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
  python -m wormtrack "$@"
elif command -v conda >/dev/null 2>&1 && conda env list | grep -q '^wormtrack '; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate wormtrack
  python -m wormtrack "$@"
else
  echo "Run install.command first."; read -r -p "Press Enter"; exit 1
fi
