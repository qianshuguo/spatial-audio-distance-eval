#!/bin/bash
# Create the CPU environment for screening and previews (login node is fine, ~2 min).
source "$(dirname "$0")/common.sh"
activate_conda
if [ ! -d "$ENV_SCREEN" ]; then
  conda create -y -p "$ENV_SCREEN" python=3.13
fi
conda activate "$ENV_SCREEN"
python -m pip install -r "$WS/repo/requirements-mp3d.txt"
python -c "import trimesh, embreex; print('screening env OK:', trimesh.__version__)"
