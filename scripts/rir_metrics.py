#!/usr/bin/env python3
"""Reverberation metrics for rendered RIRs: RT60 (T20, T30), EDT, C50 and DRR.

Uses the omnidirectional channel (ambisonic W, channel 0). The decay curve is
Schroeder backward integration; T20 and T30 are line fits over -5..-25 dB and
-5..-35 dB, extrapolated to 60 dB. A value is empty when the decay does not
reach the lower end of its range. Bands: broadband and octaves 125 Hz to 4 kHz.

DRR separates the direct sound with a very short window (0.2 ms after its peak):
the rendered direct sound is a pulse of a few samples, and at 5-6 m the floor
reflection follows it by only about 2 ms, so the usual 2.5 ms window would count
early reflections as direct sound and make DRR rise with distance.

No habitat-sim needed, so it also runs on a laptop:
  python rir_metrics.py ../../datasets/mp3d-sealed_room-rirs-order3     # every room folder
  python rir_metrics.py ../../datasets/mp3d-sealed_room-rirs-order3/<scene>_r<region>
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

BANDS = (None, 125, 250, 500, 1000, 2000, 4000)
FIELDS = ['room', 'distance_m', 'band_hz', 't20_s', 't30_s', 'edt_s', 'c50_db', 'drr_db']


DIRECT_BEFORE_S, DIRECT_AFTER_S = 0.0003, 0.0002


def direct_window(ir, sr):
    """Samples of the direct sound: around the first peak after the onset."""
    onset = int(np.argmax(np.abs(ir) > 0.2 * np.abs(ir).max()))
    peak = onset + int(np.argmax(np.abs(ir[onset:onset + int(DIRECT_AFTER_S * sr) + 1])))
    return slice(max(0, peak - int(DIRECT_BEFORE_S * sr)), peak + int(DIRECT_AFTER_S * sr) + 1)


def band_filter(x, sr, fc):
    if fc is None:
        return x
    lo, hi = fc / np.sqrt(2), min(fc * np.sqrt(2), 0.45 * sr)
    return sosfiltfilt(butter(4, [lo, hi], btype='band', fs=sr, output='sos'), x)


def decay_time(edc_db, sr, top, bottom):
    """Seconds for a 60 dB decay from a line fit to EDC between top and bottom dB."""
    if edc_db.min() > bottom:
        return None
    i0 = int(np.argmax(edc_db <= top))
    i1 = int(np.argmax(edc_db <= bottom))
    if i1 - i0 < 4:
        return None
    t = np.arange(i0, i1) / sr
    slope = np.polyfit(t, edc_db[i0:i1], 1)[0]
    return -60.0 / slope if slope < 0 else None


def metrics(ir, sr):
    """Rows of band metrics for one omnidirectional IR."""
    onset = int(np.argmax(np.abs(ir) > 0.2 * np.abs(ir).max()))
    direct = direct_window(ir, sr)
    # Drop the tail below -140 dB: it adds nothing and makes the filters very slow.
    ir = ir[:int(np.flatnonzero(np.abs(ir) > 1e-7 * np.abs(ir).max())[-1]) + 1]
    rows = []
    for fc in BANDS:
        y = band_filter(ir, sr, fc)[onset:]
        e = y ** 2
        edc = np.cumsum(e[::-1])[::-1]
        edc_db = 10 * np.log10(edc / edc[0] + 1e-30)
        c50_n = int(0.05 * sr)
        rows.append({
            'band_hz': 'broadband' if fc is None else fc,
            't20_s': decay_time(edc_db, sr, -5, -25),
            't30_s': decay_time(edc_db, sr, -5, -35),
            'edt_s': decay_time(edc_db, sr, 0, -10),
            'c50_db': 10 * np.log10(e[:c50_n].sum() / (e[c50_n:].sum() + 1e-30)),
        })
    yb = ir ** 2
    rows[0]['drr_db'] = 10 * np.log10(yb[direct].sum() / (yb.sum() - yb[direct].sum() + 1e-30))
    return rows


def analyze_room(room_dir):
    """Write rt60.csv for one room folder of d<distance>m.wav files; return its rows."""
    out = []
    for wav in sorted(room_dir.glob('d*m.wav'), key=lambda p: float(re.findall(r'[\d.]+', p.stem)[0])):
        sr, x = wavfile.read(wav)
        x = x.astype(np.float64)
        w = x[:, 0] if x.ndim == 2 else x
        dist = float(re.findall(r'[\d.]+', wav.stem)[0])
        for row in metrics(w, sr):
            out.append({'room': room_dir.name, 'distance_m': dist, **row})
    write_csv(room_dir / 'rt60.csv', out)
    return out


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ('' if r.get(k) is None else
                             f'{r[k]:.4f}' if isinstance(r.get(k), float) else r.get(k, ''))
                         for k in FIELDS})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path', type=Path, help='A room folder, or a folder of room folders')
    args = ap.parse_args()
    if any(args.path.glob('d*m.wav')):
        analyze_room(args.path)
        print(f'Wrote {args.path / "rt60.csv"}')
        return
    rows = [r for d in sorted(p for p in args.path.iterdir() if any(p.glob('d*m.wav')))
            for r in analyze_room(d)]
    write_csv(args.path / 'rt60_summary.csv', rows)
    for room in dict.fromkeys(r['room'] for r in rows):
        t30 = [r['t30_s'] for r in rows if r['room'] == room and r['band_hz'] == 500 and r['t30_s']]
        print(f'{room}: T30 @500 Hz median {np.median(t30):.2f} s' if t30 else f'{room}: T30 n/a')
    print(f'Wrote {args.path / "rt60_summary.csv"}')


if __name__ == '__main__':
    main()
