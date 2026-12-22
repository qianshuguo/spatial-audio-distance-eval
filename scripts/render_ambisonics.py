#!/usr/bin/env python3
"""Convolve preprocessed sources with the Matterport3D RIRs (9 rooms x 11 distances).

Nothing is applied after the convolution: no normalization, gain or limiting, so
level differences between distances and rooms stay as the RIRs produce them.

The ambisonic order is that of the RIR folder (default: third order, 16 channels);
--order 1 saves only the first 4 channels, which are plain FOA.

The sound field is turned about the vertical axis so that the source is straight
ahead (+X) in every room. The RIR files keep the orientation of the 3D model, where
the source direction differs per room. W and Z are not affected.

Clipping rule: every source is convolved with ALL RIRs, also when only some rooms
or distances are saved, and in all channels of the RIRs. If any result peaks above -1 dBFS, the whole source is
rejected and listed in rejected.csv; none of its files are kept.

Input:  folders written by prepare_sources.py
Output: <output>/<dataset>-HOA3/<source>/<source>-<room>-d1.0m_HOA3.wav
        (_FOA.wav in first order) ACN (W,Y,Z,X,...), SN3D, 44.1 kHz, 16-bit
        plus manifest.json, renders.csv (peak of every file) and rejected.csv

  python render_ambisonics.py VCTK_20-preprocessed --check-only
  python render_ambisonics.py VCTK_20-preprocessed NIGENS-preprocessed
  python render_ambisonics.py VCTK_20-preprocessed --match '*mic2*' --limit 20
  python render_ambisonics.py VCTK_20-preprocessed --rooms ur6pFq6Qu1A_sealed_r11_r11 --distances 1 3 6
"""
import argparse
import csv
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from math import gcd
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.io import wavfile
from scipy.signal import resample_poly

from ambisonics import acn_degrees, order_of, rotation
from prepare_sources import (DATASET_ROOT, FULL_SCALE, SAMPLE_RATE, SETTINGS, SETTINGS_FILE, WORKSPACE_ROOT,
                             find_audio)

MAX_PEAK_DBFS = -1.0
RIR_RATE = 48000         # rate of the RIR files; they are resampled to that of the sources
RIR_SECONDS = 1.0        # RIRs are 5-10 s long but have decayed long before this
MAX_CUT_ENERGY_DB = -60  # refuse to cut a RIR that still has more energy than this
DISK_MARGIN = 5e9

RENDER_FIELDS = ['file', 'dataset', 'source', 'room', 'distance_m', 'peak_dbfs']
REJECT_FIELDS = ['dataset', 'source', 'worst_peak_dbfs', 'room', 'distance_m', 'rirs_over_limit']

RIRS = []                # set in every worker process


def source_azimuth(receiver, source):
    """Source direction in the RIR frame (front = Habitat -z, left = -x), radians, left positive."""
    dx, _, dz = np.subtract(source['habitat_xyz'], receiver['habitat_xyz'])
    return np.arctan2(-dx, -dz)


def turn_to_front(ir, azimuth):
    """Rotate ACN channels of any order about the vertical axis so that this azimuth becomes +X."""
    cos, sin = np.cos(azimuth), np.sin(azimuth)
    turn = rotation(order_of(len(ir)), [[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]])
    return (turn @ ir).astype(np.float32)


def file_suffix(order):
    return 'FOA' if order == 1 else f'HOA{order}'


def output_name(dataset, order):
    """VCTK_20-preprocessed -> VCTK_20-HOA3."""
    return f"{dataset.removesuffix('-preprocessed')}-{file_suffix(order)}"


def resample_rir(ir):
    """[samples, channels] from RIR_RATE to SAMPLE_RATE, keeping the level of a convolution with it."""
    if RIR_RATE == SAMPLE_RATE:
        return ir
    g = gcd(RIR_RATE, SAMPLE_RATE)
    # Fewer samples add up in the convolution, so each has to be larger by the rate ratio.
    return resample_poly(ir, SAMPLE_RATE // g, RIR_RATE // g, axis=0).astype(np.float32) * (RIR_RATE / SAMPLE_RATE)


def load_rirs(folder):
    """Read, validate, cut and turn all RIRs; returns [(room, distance, SN3D [channels, samples])]."""
    length = round(RIR_SECONDS * RIR_RATE)
    rirs, distances = [], {}
    for room in sorted(p for p in folder.iterdir() if (p / 'positions.json').is_file()):
        positions = json.loads((room / 'positions.json').read_text())
        distances[room.name] = [s['distance_m'] for s in positions['sources']]
        for source in positions['sources']:
            distance = source['distance_m']
            path = room / f'd{distance:.1f}m.wav'
            sr, ir = wavfile.read(path)
            if sr != RIR_RATE or ir.ndim != 2 or ir.shape[1] not in (4, 9, 16, 25) or ir.dtype != np.float32:
                raise SystemExit(f'Expected a 48 kHz ambisonic float32 RIR: {path}')
            if not np.isfinite(ir).all() or not np.abs(ir).max() > 0:
                raise SystemExit(f'Empty or non-finite RIR: {path}')
            energy = (ir.astype(np.float64) ** 2).sum(axis=1)
            if energy[length:].sum() > energy.sum() * 10 ** (MAX_CUT_ENERGY_DB / 10):
                raise SystemExit(f'RIR has not decayed after {RIR_SECONDS:g} s: {path}')
            ir = resample_rir(ir[:length]).T
            ir = turn_to_front(ir, source_azimuth(positions['receiver'], source))
            ir /= np.sqrt(2 * acn_degrees(order_of(len(ir))) + 1, dtype=np.float32)[:, None]  # N3D -> SN3D
            rirs.append((room.name, distance, ir))
    if not rirs:
        raise SystemExit(f'No RIR rooms found in {folder}')
    if len({len(ir) for _, _, ir in rirs}) != 1:
        raise SystemExit(f'RIRs of different ambisonic orders in {folder}')
    if len({tuple(d) for d in distances.values()}) != 1:
        raise SystemExit(f'Rooms do not share the same distances: {distances}')
    return rirs


def init_worker(rir_folder):
    RIRS.extend(load_rirs(rir_folder))


def render_source(path, folder, keep, order):
    """Convolve one source with all RIRs; save those in keep, up to this order, unless it is rejected.

    Files are written to a temporary folder that is renamed once every RIR has passed.
    """
    sr, x = wavfile.read(path)
    if sr != SAMPLE_RATE or x.ndim != 1 or x.dtype != np.int16:
        raise ValueError(f'Not a preprocessed source: {path}')
    x = x.astype(np.float32) / FULL_SCALE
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
            wavfile.write(partial / f'{folder.name}-{room}-d{distance:.1f}m_{file_suffix(order)}.wav',
                          SAMPLE_RATE, np.round(y[:(order + 1) ** 2].T * FULL_SCALE).astype(np.int16))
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
    ap.add_argument('--rirs', type=Path, default=WORKSPACE_ROOT / 'datasets/mp3d-sealed_room-rirs-order3')
    ap.add_argument('--order', type=int, help='Ambisonic order to save (default: that of the RIRs)')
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
    rir_order = order_of(len(rirs[0][2]))
    order = rir_order if args.order is None else args.order
    if not 1 <= order <= rir_order:
        ap.error(f'--order must be 1 to {rir_order} with these RIRs')
    channels = (order + 1) ** 2
    rooms = list(dict.fromkeys(r[0] for r in rirs))
    distances = sorted({r[1] for r in rirs})
    for wanted, available, label in ((args.rooms, rooms, 'rooms'), (args.distances, distances, 'distances')):
        unknown = set(wanted or []) - set(available)
        if unknown:
            ap.error(f'Unknown {label}: {sorted(unknown)}. Available: {available}')
    keep = set() if args.check_only else {
        (room, d) for room, d, _ in rirs
        if room in (args.rooms or rooms) and d in (args.distances or distances)}

    # 2 bytes per sample, so file size / 2 is the source length in samples.
    size = sum(p.stat().st_size / 2 + RIR_SECONDS * SAMPLE_RATE for _, p, _ in jobs) * 2 * channels * len(keep)
    parent = args.output.parent if args.output else WORKSPACE_ROOT / 'outputs'
    parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(parent).free
    print(f'{len(jobs)} sources x {len(rirs)} RIRs checked, '
          f'{len(keep)} saved per source in order {order} ({channels} ch): '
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
        'format': f'ambisonics order {order}, ACN, SN3D, {SAMPLE_RATE / 1000:g} kHz, 16-bit WAV',
        'order': order, 'channels': channels, 'rir_order_checked': rir_order,
        'orientation': 'source straight ahead (+X) in every room',
        'preprocessing': SETTINGS, 'max_peak_dbfs': MAX_PEAK_DBFS,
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
        futures = {pool.submit(render_source, path, output / output_name(dataset, order) / rel.with_suffix(''), keep, order):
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
                        name = (Path(output_name(dataset, order)) / rel.with_suffix('')
                                / f'{rel.stem}-{room}-d{distance:.1f}m_{file_suffix(order)}.wav')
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
