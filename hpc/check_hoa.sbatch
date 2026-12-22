#!/bin/bash
#SBATCH --job-name=hoa-check
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
# Check third-order ambisonics in a test box, then render one trial RIR (one room, 3 m).
#   sbatch --account=<project> repo/hpc/check_hoa.sbatch
# The trial goes to outputs/hoa_check; the RIR datasets are not touched.
source "${WS:-/scratch/$USER/distance_eval}/repo/hpc/common.sh"
activate_conda
conda activate "$ENV_SS"
cd "$WS/repo/scripts"
python check_hoa.py --order 3
python render_mp3d_rirs.py --rooms "${1:-ur6pFq6Qu1A_sealed_r11:11}" --order 3 --distances 3 \
  --output "$WS/outputs/hoa_check" --overwrite
