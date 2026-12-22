#!/bin/bash
#SBATCH --job-name=mp3d-screen
#SBATCH --array=0-9
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%A_%a.out
# Screen all 90 scenes in 10 array tasks (each takes every 10th scene).
# Submit via hpc/run_screening.sh, which also aggregates and renders previews.
source "${WS:-/scratch/$USER/distance_eval}/repo/hpc/common.sh"
activate_conda
conda activate "$ENV_SCREEN"
cd "$WS/repo/scripts"
python screen_mp3d_rooms.py --no-aggregate "$@"
