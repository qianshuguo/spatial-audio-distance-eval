#!/bin/bash
#SBATCH --job-name=mp3d-preview
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# Aggregate the screening results, then render previews of the best candidates.
source "${WS:-/scratch/$USER/distance_eval}/repo/hpc/common.sh"
activate_conda
conda activate "$ENV_SCREEN"
cd "$WS/repo/scripts"
python screen_mp3d_rooms.py --aggregate-only
python preview_mp3d_rooms.py --top "${TOP:-30}"
