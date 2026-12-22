#!/bin/bash
# Submit screening (array) and, when it finishes, aggregation + previews.
# Usage: ACCOUNT=<your_project> bash hpc/run_screening.sh [extra screen_mp3d_rooms.py args]
source "$(dirname "$0")/common.sh"
: "${ACCOUNT:?Set ACCOUNT to your Slurm project, e.g. ACCOUNT=torch_pr_xxx}"
cd "$(dirname "$0")"
array=$(sbatch --parsable --account="$ACCOUNT" screen_rooms.sbatch "$@")
preview=$(sbatch --parsable --account="$ACCOUNT" --dependency=afterok:"$array" preview_rooms.sbatch)
echo "Submitted screening array $array and previews $preview"
echo "Results: $WS/outputs/mp3d_room_screening/{rooms.csv,candidates.csv,previews/index.html}"
