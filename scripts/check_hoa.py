#!/usr/bin/env python3
"""Check that the acoustic library really delivers higher-order ambisonics.

In a closed box, with the library alone:
  1. direct sound: sources in 24 directions; every channel must match the ACN/N3D
     spherical harmonics that to_ambisonics() assumes (order, sign and level);
  2. reflections only: compares indirectSHOrder 1 with the full order. In a
     diffuse field every N3D channel carries about the energy of W, so the higher
     degrees must not be empty. The first-order run shows what a fake one looks like.

Run it where check_soundspaces_install.py runs:
  python check_hoa.py --order 3
"""
import argparse
from pathlib import Path

from check_soundspaces_install import DEFAULT_THREADS, WORKSPACE_ROOT, to_ambisonics
import numpy as np

from ambisonics import HABITAT_TO_RIR, acn_degrees, sh_n3d
from diagnose_rays import box_ir, load_library

MAX_GAIN_ERROR = 0.05       # largest error of a channel gain, relative to W
MAX_DIFFUSE_ERROR_DB = 6.0  # reflections: mean energy of a degree, relative to W


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--order', type=int, default=3)
    ap.add_argument('--materials', type=Path,
                    default=WORKSPACE_ROOT / 'datasets/mp3d-habitat/mp3d_material_config.json')
    ap.add_argument('--rays', type=int, default=20000)
    ap.add_argument('--threads', type=int, default=DEFAULT_THREADS)
    args = ap.parse_args()
    lib = load_library()
    channels, degrees = (args.order + 1) ** 2, acn_degrees(args.order)
    receiver = np.array([4.0, 1.5, 2.5])
    problems = []

    print('== Direct sound: channel gains relative to W ==')
    rng = np.random.default_rng(0)
    directions = rng.normal(size=(24, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    measured = []
    for d in directions:
        ir, _ = box_ir(lib, args, 'default', receiver, receiver + d, channels=channels,
                       indirect=0, directSHOrder=args.order)
        ir = to_ambisonics(ir).astype(float)
        measured.append(ir @ ir[0] / (ir[0] @ ir[0]))
    measured = np.array(measured).T
    expected = sh_n3d(args.order, directions @ HABITAT_TO_RIR.T)
    for c in range(channels):
        scale = measured[c] @ expected[c] / (expected[c] @ expected[c])
        error = np.abs(measured[c] - expected[c]).max()
        print(f'ACN {c:2d} (degree {degrees[c]}): scale {scale:+.3f}, largest error {error:.3f}')
        if error > MAX_GAIN_ERROR:
            problems.append(f'direct sound: ACN {c} is not the expected harmonic')

    print('\n== Reflections only: mean channel energy per degree, relative to W ==')
    for order in (1, args.order):
        ir, _ = box_ir(lib, args, 'default', (2.1, 1.5, 1.7), (5.3, 1.4, 3.6), channels=channels,
                       direct=0, indirectSHOrder=order)
        energy = (ir.astype(float) ** 2).sum(axis=1)
        level = [10 * np.log10(energy[degrees == l].mean() / energy[0] + 1e-12) for l in range(args.order + 1)]
        print(f'indirectSHOrder {order}: ' + '  '.join(f'degree {l} {v:+.1f} dB' for l, v in enumerate(level)))
    problems += [f'reflections: degree {l} is {v:+.1f} dB relative to W' for l, v in enumerate(level)
                 if abs(v) > MAX_DIFFUSE_ERROR_DB]
    if problems:
        raise SystemExit('RESULT: FAIL\n  - ' + '\n  - '.join(problems))
    print('RESULT: PASS')


if __name__ == '__main__':
    main()
