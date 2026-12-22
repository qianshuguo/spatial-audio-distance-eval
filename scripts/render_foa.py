#!/usr/bin/env python3
"""Convolve prepared dry sources with the Matterport3D RIRs (9 rooms x 11 distances).

Nothing is applied after the convolution: no normalization, gain or limiting, so
level differences between distances and rooms stay as the RIRs produce them.

Clipping rule: every source is convolved with ALL RIRs, also when only some rooms
or distances are saved. If any result peaks above -1 dBFS, the whole source is
rejected and listed in rejected.csv; none of its files are kept.

Input:  folders written by prepare_sources.py
Output: <output>/<dataset>/<source>/<source>-<room>-d1.0m_FOA.wav
        FOA, ACN W,Y,Z,X, SN3D, 48 kHz, float32
        plus manifest.json, renders.csv (peak of every file) and rejected.csv

  python render_foa.py VCTK-p225-dry --check-only
  python render_foa.py VCTK-p225-dry NIGENS-dry
  python render_foa.py VCTK-p225-dry --rooms ur6pFq6Qu1A_sealed_r11_r11 --distances 1 3 6
"""
import argparse
import csv
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.io import wavfile

from prepare_sources import DATASET_ROOT, SAMPLE_RATE, SETTINGS, SETTINGS_FILE, WORKSPACE_ROOT, find_audio

MAX_PEAK_DBFS = -1.0
RIR_SECONDS = 1.0        # RIRs are 5-10 s long but have decayed long before this
MAX_CUT_ENERGY_DB = -60  # refuse to cut a RIR that still has more energy than this
DISK_MARGIN = 5e9

RENDER_FIELDS = ['file', 'dataset', 'source', 'room', 'distance_m', 'peak_dbfs']
REJECT_FIELDS = ['dataset', 'source', 'worst_peak_dbfs', 'room', 'distance_m', 'rirs_over_limit']

RIRS = []                # set in every worker process


def load_rirs(folder):
    """Read, validate and cut all RIRs; returns [(room, distance, SN3D [4, samples])]."""
    length = round(RIR_SECONDS * SAMPLE_RATE)
    rirs, distances = [], {}
    for room in sorted(p for p in folder.iterdir() if (p / 'positions.json').is_file()):
        expected = [s['distance_m'] for s in json.loads((room / 'positions.json').read_text())['sources']]
        distances[room.name] = expected
        for distance in expected:
            path = room / f'd{distance:.1f}m.wav'
            sr, ir = wavfile.read(path)
            if sr != SAMPLE_RATE or ir.ndim != 2 or ir.shape[1] != 4 or ir.dtype != np.float32:
                raise SystemExit(f'Expected a 48 kHz 4-channel float32 RIR: {path}')
            if not np.isfinite(ir).all() or not np.abs(ir).max() > 0:
                raise SystemExit(f'Empty or non-finite RIR: {path}')
            energy = (ir.astype(np.float64) ** 2).sum(axis=1)
            if energy[length:].sum() > energy.sum() * 10 ** (MAX_CUT_ENERGY_DB / 10):
                raise SystemExit(f'RIR has not decayed after {RIR_SECONDS:g} s: {path}')
            ir = ir[:length].T.copy()
            ir[1:] /= np.sqrt(3)          # N3D -> SN3D
            rirs.append((room.name, distance, ir))
    if not rirs:
        raise SystemExit(f'No RIR rooms found in {folder}')
    if len({tuple(d) for d in distances.values()}) != 1:
        raise SystemExit(f'Rooms do not share the same distances: {distances}')
    return rirs


def init_worker(rir_folder):
    RIRS.extend(load_rirs(rir_folder))


def render_source(path, folder, keep):
    """Convolve one source with all RIRs; save those in keep unless the source is rejected.

    Files are written to a temporary folder that is renamed once every RIR has passed.
    """
    sr, x = wavfile.read(path)
    if sr != SAMPLE_RATE or x.ndim != 1 or x.dtype != np.float32:
        raise ValueError(f'Not a prepared source: {path}')
    limit = 10 ** (MAX_PEAK_DBFS / 20)
    partial = folder.with_name(folder.name + '.partial') if keep else None
    if partial:
        partial.mkdir(parents=True)
    peaks, rejected = [], False
    n_out = len(x) + RIRS[0][2].shape[1] - 1
    n_fft = fft.next_fast_len(n_out, real=True)
    spectrum = fft.rfft(x, n_fft)
    for room, distance, ir in RIRS:
        y = fft.irfft(spectrum * fft.rfft(ir, n_fft), n_fft)[:, :n_out]
        peak = float(np.abs(y).max())
        if not np.isfinite(peak):
            raise ValueError(f'Non-finite result: {path} with {room} {distance} m')
        peaks.append((peak, room, distance))
        rejected |= peak > limit
        if not rejected and (room, distance) in keep:
            wavfile.write(partial / f'{folder.name}-{room}-d{distance:.1f}m_FOA.wav', SAMPLE_RATE, y.T)
    if partial:
        if rejected:
            shutil.rmtree(partial)
        else:
            partial.rename(folder)
    return peaks


def create_run_folder(parent):
    """Next free outputs/YYMMDD-run-N."""
    number = 1
    while True:
        folder = parent / f'{datetime.now():%y%m%d}-run-{number}'
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            number += 1


def find_sources(ap, names):
    """[(dataset name, path, path relative to the dataset)] of all prepared folders."""
    jobs = []
    for name in names:
        folder = DATASET_ROOT / name
        if not folder.is_dir():
            folder = Path(name).expanduser().resolve()
        settings = folder / SETTINGS_FILE
        if not settings.is_file():
            ap.error(f'{name} is not a finished prepare_sources.py folder (no {SETTINGS_FILE})')
        if json.loads(settings.read_text()) != SETTINGS:
            ap.error(f'{name} was prepared with other settings; run prepare_sources.py again')
        jobs += [(folder.name, p, p.relative_to(folder)) for p in find_audio(folder)]
    if len({(dataset, rel) for dataset, _, rel in jobs}) != len(jobs):
        ap.error('Two source folders have the same name')
    return jobs


def db(peak):
    return round(20 * np.log10(peak), 2) if peak > 0 else -np.inf


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sources', nargs='+', help='Prepared folders: names under datasets/, or paths')
    ap.add_argument('--rirs', type=Path, default=WORKSPACE_ROOT / 'datasets/mp3d-sealed_room-rirs')
    ap.add_argument('--rooms', nargs='+', help='Only save these rooms (default: all)')
    ap.add_argument('--distances', nargs='+', type=float, help='Only save these distances in m (default: all)')
    ap.add_argument('--match', default='*', help="Only sources whose file name matches, e.g. '*mic2*'")
    ap.add_argument('--limit', type=int, help='Only the first N sources, for a trial run')
    ap.add_argument('--check-only', action='store_true', help='Apply the clipping rule but save no audio')
    ap.add_argument('--output', type=Path, help='New folder; default: outputs/YYMMDD-run-N')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()

    jobs = [j for j in find_sources(ap, args.sources) if j[1].match(args.match)][:args.limit]
    if not jobs:
        ap.error('No matching sources')
    rirs = load_rirs(args.rirs)
    rooms = list(dict.fromkeys(r[0] for r in rirs))
    distances = sorted({r[1] for r in rirs})
    for wanted, available, label in ((args.rooms, rooms, 'rooms'), (args.distances, distances, 'distances')):
        unknown = set(wanted or []) - set(available)
        if unknown:
            ap.error(f'Unknown {label}: {sorted(unknown)}. Available: {available}')
    keep = set() if args.check_only else {
        (room, d) for room, d, _ in rirs
        if room in (args.rooms or rooms) and d in (args.distances or distances)}

    # 4 bytes per sample, so file size / 4 is the source length in samples.
    size = sum(p.stat().st_size / 4 + RIR_SECONDS * SAMPLE_RATE for _, p, _ in jobs) * 16 * len(keep)
    parent = args.output.parent if args.output else WORKSPACE_ROOT / 'outputs'
    parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(parent).free
    print(f'{len(jobs)} sources x {len(rirs)} RIRs checked, {len(keep)} saved per source: '
          f'up to {size / 1e9:.1f} GB ({free / 1e9:.0f} GB free)', flush=True)
    if size + DISK_MARGIN > free:
        ap.error('Not enough disk space. Save fewer with --match, --rooms or --distances, '
                 'or use --output on another disk.')
    if args.output:
        if args.output.exists():
            ap.error(f'Output already exists: {args.output}')
        args.output.mkdir()
        output = args.output
    else:
        output = create_run_folder(parent)

    manifest = {
        'complete': False, 'check_only': args.check_only,
        'format': 'FOA, ACN W,Y,Z,X, SN3D, 48 kHz, float32 WAV',
        'dry_source': SETTINGS, 'max_peak_dbfs': MAX_PEAK_DBFS,
        'processing_after_convolution': 'none', 'rir_folder': str(args.rirs.resolve()),
        'rir_seconds': RIR_SECONDS, 'rirs_checked': len(rirs),
        'rooms_checked': rooms, 'distances_checked_m': distances,
        'rooms_saved': sorted({k[0] for k in keep}), 'distances_saved_m': sorted({k[1] for k in keep}),
        'sources': args.sources, 'match': args.match, 'limit': args.limit}
    manifest_path = output / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')

    accepted = rejected = 0
    limit = 10 ** (MAX_PEAK_DBFS / 20)
    highest = 0.0
    with ((output / 'renders.csv').open('w', newline='') as f_renders,
          (output / 'rejected.csv').open('w', newline='') as f_rejected,
          ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(args.rirs,)) as pool):
        renders = csv.DictWriter(f_renders, RENDER_FIELDS)
        rejects = csv.DictWriter(f_rejected, REJECT_FIELDS)
        renders.writeheader()
        rejects.writeheader()
        futures = {pool.submit(render_source, path, output / dataset / rel.with_suffix(''), keep):
                   (dataset, rel) for dataset, path, rel in jobs}
        try:
            for done, future in enumerate(as_completed(futures), 1):
                dataset, rel = futures[future]
                peaks = future.result()
                worst, room, distance = max(peaks)
                if worst > limit:
                    rejected += 1
                    rejects.writerow({'dataset': dataset, 'source': str(rel), 'worst_peak_dbfs': db(worst),
                                      'room': room, 'distance_m': distance,
                                      'rirs_over_limit': sum(p > limit for p, _, _ in peaks)})
                    print(f'REJECTED {dataset}/{rel}: {db(worst):+.2f} dBFS in {room} at {distance} m', flush=True)
                else:
                    accepted += 1
                    highest = max(highest, worst)
                    for peak, room, distance in peaks:
                        saved = (room, distance) in keep
                        name = Path(dataset) / rel.with_suffix('') / f'{rel.stem}-{room}-d{distance:.1f}m_FOA.wav'
                        renders.writerow({'file': name if saved else '', 'dataset': dataset, 'source': str(rel),
                                          'room': room, 'distance_m': distance, 'peak_dbfs': db(peak)})
                if done % 25 == 0 or done == len(jobs):
                    print(f'{done}/{len(jobs)}', flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    manifest.update(complete=True, accepted=accepted, rejected=rejected, highest_peak_dbfs=db(highest))
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{accepted} accepted (highest peak {db(highest)} dBFS), {rejected} rejected -> {output}')


if __name__ == '__main__':
    main()
