#!/bin/bash
#SBATCH --job-name=mp3d-rirs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%A_%a.out
# Render SoundSpaces 2.0 RIRs and RT60 for screened rooms, one room per array task.
# Submit with one array index per room, in the order given:
#   sbatch --account=<project> --array=0-1 hpc/render_rirs.sbatch \
#     ur6pFq6Qu1A_sealed_r11:11 1LXtFkjw3qL_sealed_r20:20
# Extra options go after the rooms via RENDER_ARGS, e.g. RENDER_ARGS="--rays 50000".
# The GPU is for habitat-sim's headless EGL context; the acoustics run on CPU.
source "${WS:-/scratch/$USER/distance_eval}/repo/hpc/common.sh"
activate_conda
conda activate "$ENV_SS"
ROOMS=("$@")
ROOM="${ROOMS[${SLURM_ARRAY_TASK_ID:-0}]}"
[ -n "$ROOM" ] || { echo "No room for array index ${SLURM_ARRAY_TASK_ID}"; exit 1; }
cd "$WS/repo/scripts"
# shellcheck disable=SC2086
python render_mp3d_rirs.py --rooms "$ROOM" $RENDER_ARGS
