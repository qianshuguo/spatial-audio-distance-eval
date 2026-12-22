#!/bin/bash
#SBATCH --job-name=build-soundspaces
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
# Build habitat-sim with the SoundSpaces 2.0 audio sensor (headless, CPU audio).
# Submit:  sbatch --account=<your_project> hpc/build_soundspaces.sbatch
# Needs internet (git clone; CMake downloads the RLRAudioPropagation library).
# If compute nodes have no internet, run this file with bash on a login node
# inside an interactive session instead.
# UNTESTED on Torch: see docs/mp3d_room_screening.md for the fallback plan.
source "${WS:-/scratch/$USER/distance_eval}/repo/hpc/common.sh"
# libRLRAudioPropagation.so needs GLIBC_2.29 at run time; stop early if the node is older.
GLIBC=$(getconf GNU_LIBC_VERSION | awk '{print $2}')
echo "Node $(hostname), glibc $GLIBC"
if [ "$(printf '%s\n' 2.29 "$GLIBC" | sort -V | head -n 1)" != 2.29 ]; then
  echo "ERROR: glibc $GLIBC is older than 2.29; build in an Ubuntu 20.04+ container instead."
  exit 1
fi
activate_conda
SRC=/scratch/$USER/src
mkdir -p "$SRC"
if [ ! -d "$ENV_SS" ]; then
  # Official SoundSpaces 2.0 instructions pin python 3.9 and cmake 3.14.
  # EGL/GL headers and an older compiler come from conda-forge (no sudo on HPC).
  conda create -y -p "$ENV_SS" -c conda-forge python=3.9 cmake=3.14.0 \
    gcc_linux-64=9 gxx_linux-64=9 libegl-devel libgl-devel glm libjpeg-turbo \
    zlib git make ninja
fi
conda activate "$ENV_SS"
cd "$SRC"
[ -d habitat-sim ] || git clone https://github.com/facebookresearch/habitat-sim.git
cd habitat-sim
git checkout RLRAudioPropagationUpdate
git submodule update --init --recursive
python -m pip install -r requirements.txt
export CMAKE_PREFIX_PATH="$CONDA_PREFIX"
# The conda compiler packages may set CMAKE_ARGS, which setup.py would pass on to CMake.
unset CMAKE_ARGS
# --parallel belongs to build_ext, not install; --headless/--audio are read by setup.py itself.
python setup.py build_ext --parallel "${SLURM_CPUS_PER_TASK:-8}" install --headless --audio
cd /tmp && python -c "import quaternion, habitat_sim; assert habitat_sim.audio_enabled, 'built without audio'; print('habitat_sim', habitat_sim.__version__, 'audio:', habitat_sim.audio_enabled)"
