#!/usr/bin/env python3
"""Render SoundSpaces 2.0 ambisonic RIRs for screened Matterport3D rooms, then RT60.

For each room (scene:region) it takes the line chosen by screen_mp3d_rooms.py:
one receiver and sources at 1-6 m. It renders one RIR per source and writes

  <output>/<scene>_r<region>/d1.0m.wav ... d6.0m.wav   ambisonics, ACN, N3D, float32
  <output>/<scene>_r<region>/positions.json            coordinates and render settings
  <output>/<scene>_r<region>/rt60.csv                  see rir_metrics.py

The default is third order: 16 channels, of which the first 4 are first order
(W,Y,Z,X). Every order has its own folder (mp3d-sealed_room-rirs-order3). Run check_hoa.py before relying on a higher order.

The agent is not rotated: front is Habitat -z, left -x, up +y. render_ambisonics.py
expects this format (ACN, N3D, vertical on channel index 2).
Run check_soundspaces_install.py on one room first: it confirms the coordinate
mapping and the ambisonic axis convention this script relies on.

Each room is also checked while rendering: it stops if the acoustic mesh lacks
the sealing shell or rays escape fast enough to shorten the reverberation.

  python render_mp3d_rirs.py --rooms ur6pFq6Qu1A_sealed_r11:11
"""
import argparse
import json
from pathlib import Path

import quaternion  # noqa: F401  (must be imported before habitat_sim)
import numpy as np
from scipy.io import wavfile

from check_soundspaces_install import (DEFAULT_THREADS, EARLY_DEPTH, SCREENING_DIRS, WORKSPACE_ROOT,
                                       check_early_loss,
                                       MIN_DIRECTION_COSINE, RAY_DEPTH, TRANSMISSION,
                                       check_room_mesh, direction_cosine, find_room, make_sim,
                                       onset, pattern_match, place_receiver, to_ambisonics)
from rir_metrics import analyze_room


def render_room(args, scene, region):
    settings, rec, source_json = find_room(args.screening, scene, region)
    room_dir = args.output / f'{scene}_r{region}'
    line = rec['line']
    if args.distances:
        unknown = set(args.distances) - {s['distance_m'] for s in line['sources']}
        if unknown:
            raise SystemExit(f'{scene}:{region} has no source at {sorted(unknown)} m')
        line['sources'] = [s for s in line['sources'] if s['distance_m'] in args.distances]
    wavs = [room_dir / f'd{s["distance_m"]:.1f}m.wav' for s in line['sources']]
    if not args.overwrite and all(w.exists() for w in wavs):
        print(f'{room_dir.name}: already rendered, skipping (use --overwrite)')
        return room_dir
    room_dir.mkdir(parents=True, exist_ok=True)

    args.ear_height = settings['ear_height']
    problems, early_efficiency = check_early_loss(args, scene, line)
    if problems:
        raise SystemExit(f'{scene}:{region}: ' + '; '.join(problems))
    sim, sensor = make_sim(args.root, scene, args)
    try:
        place_receiver(sim, line)
        efficiency = None
        for src, wav in zip(line['sources'], wavs):
            sensor.setAudioSourceTransform(np.array(src['habitat_xyz']))
            ir = to_ambisonics(np.array(sim.get_sensor_observations()['audio_sensor']))
            if not np.isfinite(ir).all() or not np.abs(ir).max() > 0:
                raise SystemExit(f'{scene}:{region}: empty or non-finite IR at {src["distance_m"]} m')
            if efficiency is None:
                problems, efficiency = check_room_mesh(sensor, args.root, scene,
                                                       room_dir / 'acoustic_mesh.obj')
                if problems:
                    raise SystemExit(f'{scene}:{region}: ' + '; '.join(problems))
            offset = np.array(src['habitat_xyz']) - np.array(line['receiver']['habitat_xyz'])
            if len(ir) != (args.order + 1) ** 2:
                raise SystemExit(f'{scene}:{region}: got {len(ir)} channels for order {args.order}')
            start = round(onset(ir[0], args.sample_rate) * args.sample_rate)
            cosine, match = direction_cosine(ir, offset, start), pattern_match(ir, offset, start)
            if cosine < MIN_DIRECTION_COSINE:
                raise SystemExit(f'{scene}:{region}: direct sound at {src["distance_m"]} m does not point '
                                 f'to the source (cosine {cosine:.2f})')
            if match < MIN_DIRECTION_COSINE:
                raise SystemExit(f'{scene}:{region}: direct sound at {src["distance_m"]} m does not fit '
                                 f'order {args.order} (match {match:.2f})')
            wavfile.write(wav, args.sample_rate, ir.T.astype(np.float32))
            print(f'{room_dir.name} {src["distance_m"]:.1f} m: {ir.shape[0]} ch, '
                  f'{ir.shape[1] / args.sample_rate:.2f} s, match {match:.3f} -> {wav.name}', flush=True)
    finally:
        sim.close()

    (room_dir / 'positions.json').write_text(json.dumps({
        'scene': scene, 'region': region, 'room_type': rec['room_type'],
        'volume_m3': rec['volume_m3'], 'area_m2': rec['area_m2'], 'height_m': rec['height_m'],
        'screening_record': str(source_json),
        'receiver': line['receiver'], 'sources': line['sources'],
        'direction_mp3d_xy': line['direction_mp3d_xy'],
        'render': {'format': f'ambisonics order {args.order}, ACN, N3D, float32 WAV', 'order': args.order,
                   'frame': 'front = Habitat -z, left = -x, up = +y; agent unrotated',
                   'transmission': TRANSMISSION, 'indirect_ray_depth': RAY_DEPTH,
                   'sample_rate': args.sample_rate, 'indirect_rays': args.rays,
                   'ray_efficiency': efficiency,
                   f'ray_efficiency_first_{EARLY_DEPTH}_reflections': early_efficiency,
                   'materials': str(args.materials), 'ear_height_m': args.ear_height},
    }, indent=2))
    analyze_room(room_dir)
    return room_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rooms', nargs='+', required=True, metavar='SCENE:REGION')
    ap.add_argument('--order', type=int, choices=range(1, 5), default=3, help='Ambisonic order (default 3)')
    ap.add_argument('--distances', nargs='+', type=float, help='Only these distances in m, for a trial run')
    ap.add_argument('--screening', type=Path, nargs='+', default=SCREENING_DIRS,
                    help='Screening output folders, searched in order')
    ap.add_argument('--root', type=Path, default=WORKSPACE_ROOT / 'datasets/mp3d-habitat/mp3d')
    ap.add_argument('--materials', type=Path,
                    default=WORKSPACE_ROOT / 'datasets/mp3d-habitat/mp3d_material_config.json')
    ap.add_argument('--sample-rate', type=int, default=48000)
    ap.add_argument('--rays', type=int, default=20000, help='Indirect rays per render')
    ap.add_argument('--threads', type=int, default=DEFAULT_THREADS, help='CPU threads for the acoustics')
    ap.add_argument('--output', type=Path,
                    help='Default: datasets/mp3d-sealed_room-rirs-order<N>')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    if args.output is None:
        args.output = WORKSPACE_ROOT / f'datasets/mp3d-sealed_room-rirs-order{args.order}'
    if args.distances and args.output.resolve().parent == WORKSPACE_ROOT / 'datasets':
        ap.error('--distances is for trial runs; give an --output outside datasets/')
    for room in args.rooms:
        scene, region = room.split(':')
        render_room(args, scene, int(region))


if __name__ == '__main__':
    main()
