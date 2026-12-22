#!/bin/bash
# Shared settings for the HPC scripts. Source it; do not run it.
# Layout mirrors the local workspace:  $WS/repo  $WS/datasets  $WS/outputs
set -eo pipefail
export WS="${WS:-/scratch/$USER/distance_eval}"
export CONDA_ROOT="${CONDA_ROOT:-/scratch/$USER/miniforge3}"
export ENV_SCREEN="${ENV_SCREEN:-/scratch/$USER/envs/mp3d-screen}"
export ENV_SS="${ENV_SS:-/scratch/$USER/envs/soundspaces}"

activate_conda() {
  if [ ! -x "$CONDA_ROOT/bin/conda" ]; then
    echo "Installing Miniforge into $CONDA_ROOT"
    curl -fsSL -o /tmp/miniforge_$USER.sh \
      https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash /tmp/miniforge_$USER.sh -b -p "$CONDA_ROOT"
    rm -f /tmp/miniforge_$USER.sh
  fi
  # shellcheck disable=SC1091
  source "$CONDA_ROOT/etc/profile.d/conda.sh"
}
