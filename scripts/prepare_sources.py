#!/usr/bin/env python3
"""Preprocess source recordings (VCTK, NIGENS) for RIR rendering.

Every file goes through the same fixed steps:
  1. mix to mono and resample to 44.1 kHz
  2. cut near-silence at the start and end (more than 50 dB below the loudest 20 ms)
  3. if still longer than 10 s, keep the 10 s window with the most sound in it;
     where that cuts through sound, add a 10 ms fade so the cut does not click
  4. set the RMS to -28 dBFS, measured without near-silent frames
  5. save as 16-bit WAV; a file that would clip at this level is skipped, not limited

These levels are the project standard. Do not change them per dataset: rendered
sets are only comparable when all sources share them. Clipping is handled by
render_ambisonics.py, which rejects any source that gets too loud after convolution.

  python prepare_sources.py VCTK_20     # -> datasets/VCTK_20-preprocessed
  python prepare_sources.py NIGENS      # -> datasets/NIGENS-preprocessed
"""
import argparse
import csv
import json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import resample_poly

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = WORKSPACE_ROOT / 'datasets'

SAMPLE_RATE = 44100
TARGET_RMS_DBFS = -28.0
SILENCE_DB = 50.0          # below the loudest frame: treated as near-silence
MIN_LEVEL_DBFS = -60.0     # loudest frame below this: the file is silent
FRAME = SAMPLE_RATE // 50  # 20 ms
MAX_SECONDS = 10.0
FULL_SCALE = 32768         # of 16-bit samples
FADE_MS = 10.0             # only where the 10 s cut goes through sound

SETTINGS_FILE = 'settings.json'
SETTINGS = {'sample_rate': SAMPLE_RATE, 'channels': 1, 'target_rms_dbfs': TARGET_RMS_DBFS,
            'silence_db_below_loudest_frame': SILENCE_DB,
            'max_duration_s': MAX_SECONDS, 'cut_fade_ms': FADE_MS, 'sample_format': 'int16'}
FIELDS = ['file', 'original', 'original_sample_rate', 'original_channels', 'original_duration_s',
          'start_s', 'duration_s', 'cut_to_max', 'gain_db', 'peak_dbfs']


def find_audio(folder):
    """WAV and FLAC files below folder, without macOS '._' companions."""
    return sorted(p for p in folder.rglob('*') if p.is_file()
                  and p.suffix.lower() in ('.wav', '.flac') and not p.name.startswith('._'))


def frame_energy(x):
    """Mean square of every 20 ms frame; the last one is zero-padded."""
    n_frames = -(-len(x) // FRAME)
    return (np.pad(x, (0, n_frames * FRAME - len(x))).reshape(n_frames, FRAME) ** 2).mean(axis=1)


def is_active(energy):
    return energy > energy.max() * 10 ** (-SILENCE_DB / 10)


def choose_window(active):
    """First and last+1 frame to keep: all sound, or the 10 s holding most of it (earliest if tied)."""
    sound = np.flatnonzero(active)
    start, stop = sound[0], sound[-1] + 1
    length = round(MAX_SECONDS * SAMPLE_RATE / FRAME)
    if stop - start > length:
        count = np.concatenate([[0], np.cumsum(active)])
        starts = np.arange(start, stop - length + 1)
        start = starts[np.argmax(count[starts + length] - count[starts])]
        sound = start + np.flatnonzero(active[start:start + length])
        start, stop = sound[0], sound[-1] + 1     # the window itself may begin or end in silence
    return start, stop


def prepare(audio, sample_rate):
    """Return (mono 44.1 kHz int16 at the target RMS, start in s, cut to 10 s?, gain in dB)."""
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError('empty or non-finite audio')
    x = audio.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        g = gcd(sample_rate, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, sample_rate // g)
    energy = frame_energy(x)
    if energy.max() < 10 ** (MIN_LEVEL_DBFS / 10):
        raise ValueError(f'silent (loudest 20 ms below {MIN_LEVEL_DBFS:g} dBFS)')
    active = is_active(energy)
    start, stop = choose_window(active)
    x = x[start * FRAME:stop * FRAME].copy()
    fade = np.sin(np.linspace(0, np.pi / 2, round(FADE_MS / 1000 * SAMPLE_RATE))) ** 2
    if start > 0 and active[start - 1]:
        x[:len(fade)] *= fade
    if stop < len(active) and active[stop]:
        x[-len(fade):] *= fade[::-1]
    cut = bool(active[:start].any() or active[stop:].any())
    energy = frame_energy(x)
    gain_db = TARGET_RMS_DBFS - 10 * np.log10(energy[is_active(energy)].mean())
    x = np.round(x * 10 ** (gain_db / 20) * FULL_SCALE)
    if np.abs(x).max() >= FULL_SCALE:
        raise ValueError(f'would clip in 16-bit at {TARGET_RMS_DBFS:g} dBFS RMS '
                         f'(peak {20 * np.log10(np.abs(x).max() / FULL_SCALE):+.1f} dBFS)')
    return x.astype(np.int16), start * FRAME / SAMPLE_RATE, cut, gain_db


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', help='Folder name under datasets/, or a path')
    ap.add_argument('--match', default='*', help="Only file names matching this, e.g. '*mic2*'")
    ap.add_argument('--output', type=Path, help='Default: datasets/<input name>-preprocessed')
    args = ap.parse_args()

    source = DATASET_ROOT / args.input
    if not source.is_dir():
        source = Path(args.input).expanduser().resolve()
    if not source.is_dir():
        ap.error(f'Folder not found: {args.input} (also looked in {DATASET_ROOT})')
    if (source / SETTINGS_FILE).exists():
        ap.error(f'{source.name} is already preprocessed')
    files = [p for p in find_audio(source) if p.match(args.match)]
    if not files:
        ap.error(f'No matching WAV or FLAC files in {source}')
    targets = [p.relative_to(source).with_suffix('.wav') for p in files]
    if len({str(t).lower() for t in targets}) != len(targets):
        ap.error('Two input files would get the same output name (same name as .wav and .flac?)')
    output = args.output or DATASET_ROOT / f'{source.name}-preprocessed'
    if output.exists() and any(output.iterdir()):
        ap.error(f'Output folder is not empty: {output}\nMove it away first; nothing is overwritten.')

    output.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    for path, target in zip(files, targets):
        try:
            audio, sample_rate = sf.read(path, always_2d=True)
            x, start_s, cut, gain_db = prepare(audio, sample_rate)
        except (ValueError, sf.LibsndfileError) as exc:
            skipped.append({'file': str(target), 'reason': str(exc)})
            print(f'SKIP {target}: {exc}', flush=True)
            continue
        (output / target).parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(output / target, SAMPLE_RATE, x)
        rows.append({'file': str(target), 'original': str(path), 'original_sample_rate': sample_rate,
                     'original_channels': audio.shape[1],
                     'original_duration_s': round(len(audio) / sample_rate, 3),
                     'start_s': round(start_s, 3), 'duration_s': round(len(x) / SAMPLE_RATE, 3),
                     'cut_to_max': cut, 'gain_db': round(gain_db, 2),
                     'peak_dbfs': round(20 * np.log10(np.abs(x.astype(float)).max() / FULL_SCALE), 2)})
    for name, fields, data in (('sources.csv', FIELDS, rows), ('skipped.csv', ['file', 'reason'], skipped)):
        with (output / name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(data)
    # Written last: render_ambisonics.py takes this file as proof that the folder is complete.
    (output / SETTINGS_FILE).write_text(json.dumps(SETTINGS, indent=2) + '\n')
    print(f'{len(rows)} prepared ({sum(r["cut_to_max"] for r in rows)} cut to {MAX_SECONDS:g} s), '
          f'{len(skipped)} skipped, '
          f'{sum(r["duration_s"] for r in rows) / 60:.1f} min -> {output}')


if __name__ == '__main__':
    main()
