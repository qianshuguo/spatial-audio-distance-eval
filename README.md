# Distance Evaluation

Reproducible code and configuration for the 3D-audio distance experiments.
Large datasets and generated audio live in the parent workspace and are not
committed to this repository. The local environment is `repo/.venv`, which is
also ignored by Git.

## Repository layout

```text
docs/                         method and command documentation
hpc/                          Slurm and environment scripts for NYU Torch
scripts/                      project command-line scripts
third_party/spatialscaper/    vendored SpatialScaper source, used by scripts/legacy only
requirements-render.txt       pinned dependencies for preprocessing and rendering
requirements-mp3d.txt         pinned dependencies for Matterport3D room screening
```

The expected parent workspace contains sibling `datasets/`, `outputs/`,
`docs/`, and `references/` directories. This separation keeps Git history
small while retaining everything needed to describe and rebuild the workflow.

## Setup

From the parent workspace:

```bash
python3.13 -m venv --prompt spatial-audio-distance repo/.venv
source repo/.venv/bin/activate
python -m pip install -r repo/requirements-render.txt
```

## Commands

```bash
python repo/scripts/prepare_sources.py VCTK_20
python repo/scripts/render_ambisonics.py VCTK_20-preprocessed
```

See [`docs/render_ambisonics.md`](docs/render_ambisonics.md) for the level standard, renderer
options and output format. The sources in use are VCTK and NIGENS.

Earlier scripts, docs and datasets (RWCP, TinySOL, SoundSpaces 1.0) are kept in
`scripts/legacy/`, `docs/legacy/` and `datasets/legacy/`.

Matterport3D room selection for SoundSpaces 2.0 (download, automatic
screening, preview images, HPC jobs):

```bash
python repo/scripts/fetch_mp3d_habitat.py --accept-tos
python repo/scripts/screen_mp3d_rooms.py
python repo/scripts/preview_mp3d_rooms.py --top 30
```

See [`docs/mp3d_room_screening.md`](docs/mp3d_room_screening.md). The local
`.venv` needs `pip install -r repo/requirements-mp3d.txt` for these scripts.

## Data policy

Commit source code, documentation, dependency manifests, configuration, and
small test fixtures. Keep downloaded datasets, copyrighted source audio,
generated outputs, and checkpoints outside Git. Keep caches and the local
virtual environment ignored.

The projects under `third_party/` retain their original licenses and READMEs.
Record the upstream revision whenever either vendored copy is updated.
