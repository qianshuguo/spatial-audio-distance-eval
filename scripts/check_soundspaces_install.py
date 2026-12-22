#!/usr/bin/env python3
"""Check a SoundSpaces 2.0 (habitat-sim --audio) install and the coordinate mapping.

Renders ambisonic RIRs for one screened room at the nearest and farthest source
and checks that:
  1. the scene loads and the audio sensor returns finite, non-silent IRs;
  2. the acoustic engine really uses the sealed room, in the right orientation:
     it exports its own mesh, and every corner of the shell must be there;
  3. rays hardly escape, over the first 50 reflections and in total;
  4. the direct-sound delay difference matches the distance difference / c;
  5. the direct-sound direction in the converted FOA signal (see to_foa)
     points from receiver to source.
Checks 4 and 5 depend only on the source and receiver points, so they cannot
detect a rotated or missing room mesh; checks 2 and 3 do that.

Run inside the habitat-sim environment on a Linux node, for example:
  python check_soundspaces_install.py --scene ur6pFq6Qu1A_sealed_r11 --region 11
"""
import argparse
import json
import os
from pathlib import Path

# Hide habitat-sim's load messages unless the caller asks for them.
os.environ.setdefault('MAGNUM_LOG', 'quiet')
os.environ.setdefault('HABITAT_SIM_LOG', 'quiet')

import quaternion  # noqa: F401  (must be imported before habitat_sim, see SoundSpaces notes)
import habitat_sim
import numpy as np
from scipy.io import wavfile

from ambisonics import HABITAT_TO_RIR, order_of, rotation, sh_n3d

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
SPEED_OF_SOUND = 343.0
# Searched in order; the final sealed rooms come first.
SCREENING_DIRS = [WORKSPACE_ROOT / 'datasets/mp3d-sealed_rooms',
                  WORKSPACE_ROOT / 'outputs/mp3d_room_screening',
                  WORKSPACE_ROOT / 'datasets/mp3d-room_selection']
# The library's ray efficiency is cumulative: it falls as rays may reflect more
# often. So judge the loss per reflection, which acts like extra absorption of
# every surface. Real surfaces absorb 0.02-0.7, so 0.001 changes RT60 by a few
# percent at most. It is tested over the first reflections and over the full depth.
MAX_LOSS_PER_REFLECTION = 0.001
EARLY_DEPTH = 50
MIN_DIRECTION_COSINE = 0.9
# The library's defaults let sound pass through walls and stop rays after 200
# reflections. The first loses rays from a sealed room; the second cuts long
# decays short (a 120 m3 box is cut at about 1.8 s).
TRANSMISSION = False
RAY_DEPTH = 1000
DEFAULT_THREADS = int(os.environ.get('SLURM_CPUS_PER_TASK') or os.cpu_count() or 1)


def find_room(screening_dirs, scene, region):
    """The first passing record for scene:region among the screening outputs."""
    for d in screening_dirs:
        path = d / 'scenes' / f'{scene}.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        rec = next((r for r in data['regions'] if r['region'] == region), None)
        if rec and rec['status'] == 'pass':
            return data['settings'], rec, path
    raise SystemExit(f'{scene}:{region} has no passing screening record in '
                     + ', '.join(str(d) for d in screening_dirs))


def shell_corners(seal):
    """Corners of the sealing shell in the Habitat frame, from <scene>.seal.json."""
    return np.array([[x, z, -y] for z in seal['shell_z_m'] for x, y in seal['shell_polygon_mp3d_xy']])


def nearest_obj_vertex(obj_path, points, chunk=200000):
    """Distance from each point to the nearest vertex of an OBJ file, and the vertex bounds."""
    best = np.full(len(points), np.inf)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)

    def update(rows):
        v = np.array(rows, dtype=float)
        np.minimum(lo, v.min(0), out=lo)
        np.maximum(hi, v.max(0), out=hi)
        for i, p in enumerate(points):
            best[i] = min(best[i], np.sqrt(((v - p) ** 2).sum(1).min()))

    rows = []
    with open(obj_path) as f:
        for text in f:
            if text.startswith('v '):
                rows.append(text.split()[1:4])
                if len(rows) == chunk:
                    update(rows)
                    rows = []
    if rows:
        update(rows)
    return best, lo, hi


def check_ray_loss(efficiency, depth):
    """Problems with the share of rays still in the room after up to `depth` reflections."""
    loss = 1 - max(efficiency, 0.0) ** (1 / depth)
    print(f'Rays kept over {depth} reflections: {100 * efficiency:.2f}% '
          f'(loss per reflection {loss:.5f}, limit {MAX_LOSS_PER_REFLECTION})')
    if loss > MAX_LOSS_PER_REFLECTION:
        return [f'rays escape: {100 * efficiency:.1f}% left after {depth} reflections']
    return []


def place_receiver(sim, line):
    state = sim.get_agent(0).get_state()
    state.position = np.array(line['receiver']['habitat_floor_xyz'])
    state.rotation = np.quaternion(1, 0, 0, 0)
    state.sensor_states = {}
    sim.get_agent(0).set_state(state, True)


def check_early_loss(args, scene, line):
    """Ray loss over the first reflections, in a separate short simulation."""
    sim, sensor = make_sim(args.root, scene, args, ray_depth=EARLY_DEPTH)
    try:
        place_receiver(sim, line)
        sensor.setAudioSourceTransform(np.array(line['sources'][0]['habitat_xyz']))
        sim.get_sensor_observations()
        efficiency = float(sensor.getRayEfficiency())
    finally:
        sim.close()
    return check_ray_loss(efficiency, EARLY_DEPTH), efficiency


def check_room_mesh(sensor, root, scene, obj_path, tolerance=0.01):
    """Problems with the mesh used by the acoustic engine. Call after one simulation."""
    efficiency = float(sensor.getRayEfficiency())
    problems = check_ray_loss(efficiency, RAY_DEPTH)
    seal_path = root / scene / f'{scene}.seal.json'
    if not seal_path.exists():
        print(f'{scene} has no .seal.json (not a sealed scene): shell check skipped')
        return problems, efficiency
    if not sensor.writeSceneMeshOBJ(str(obj_path)):
        problems.append('the acoustic engine could not export its mesh')
        return problems, efficiency
    corners = shell_corners(json.loads(seal_path.read_text()))
    dist, lo, hi = nearest_obj_vertex(obj_path, corners)
    obj_path.unlink()
    found = int((dist <= tolerance).sum())
    print(f'Acoustic mesh bounds (x, y-up, z): {np.round(lo, 2)} .. {np.round(hi, 2)}')
    print(f'Shell corners found in the acoustic mesh: {found}/{len(corners)} '
          f'(largest distance {dist.max():.3f} m)')
    if found < len(corners):
        problems.append('the shell is missing or misplaced in the acoustic mesh: the semantic mesh '
                        'was not used, or it is rotated')
    return problems, efficiency


def make_sim(root, scene, args, transmission=TRANSMISSION, ray_depth=RAY_DEPTH):
    """Simulator and audio sensor; transmission or ray_depth None keeps the acoustic library's own default."""
    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_id = str(root / scene / f'{scene}.glb')
    backend.scene_dataset_config_file = str(root / 'mp3d.scene_dataset_config.json')
    backend.load_semantic_mesh = True
    backend.enable_physics = False
    agent = habitat_sim.agent.AgentConfiguration()
    sim = habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent]))

    spec = habitat_sim.AudioSensorSpec()
    spec.uuid = 'audio_sensor'
    spec.enableMaterials = True
    spec.channelLayout.type = habitat_sim.sensor.RLRAudioPropagationChannelLayoutType.Ambisonics
    spec.channelLayout.channelCount = (args.order + 1) ** 2
    spec.position = [0.0, args.ear_height, 0.0]
    spec.acousticsConfig.sampleRate = args.sample_rate
    spec.acousticsConfig.indirect = True
    # The library sets the order of direct sound and reflections separately.
    spec.acousticsConfig.directSHOrder = args.order
    spec.acousticsConfig.indirectSHOrder = args.order
    spec.acousticsConfig.indirectRayCount = args.rays
    spec.acousticsConfig.threadCount = args.threads
    if transmission is not None:
        spec.acousticsConfig.transmission = transmission
    if ray_depth is not None:
        spec.acousticsConfig.indirectRayDepth = ray_depth
    sim.add_sensor(spec)
    sensor = sim.get_agent(0)._sensors['audio_sensor']
    sensor.setAudioMaterialsJSON(str(args.materials))
    return sim, sensor


def to_foa(ir):
    """First-order IR as ACN W, Y, Z, X (front -z, left -x, up +y), still N3D.

    The library's channels 1-3 follow the world axes +y, +z, +x (measured with
    diagnose_rays.py), so they are reordered and two signs change.
    """
    return np.stack([ir[0], -ir[3], ir[1], -ir[2]])


def to_ambisonics(ir):
    """IR of any order as ACN (front -z, left -x, up +y), still N3D. Same as to_foa for order 1.

    Assumes the library's channels are standard ACN harmonics on the world axes;
    check_hoa.py verifies this for the higher orders.
    """
    return (rotation(order_of(len(ir)), HABITAT_TO_RIR) @ ir).astype(ir.dtype)


def pattern_match(ir, offset, start):
    """Similarity (1 = identical) of the direct sound in all channels to a source at the Habitat-frame offset."""
    win = slice(max(0, start - 8), start + 24)
    measured = ir[:, win].astype(float) @ ir[0, win].astype(float)
    expected = sh_n3d(order_of(len(ir)), HABITAT_TO_RIR @ np.asarray(offset, dtype=float))[:, 0]
    return float(measured @ expected / (np.linalg.norm(measured) * np.linalg.norm(expected) + 1e-12))


def direction_cosine(foa, offset, start):
    """Cosine between the direct-sound direction in a FOA IR and the true Habitat-frame offset."""
    win = slice(max(0, start - 8), start + 24)
    y, z, x = (float(np.sum(foa[0, win] * foa[c, win])) for c in (1, 2, 3))
    measured, expected = np.array([x, y, z]), np.array([-offset[2], -offset[0], offset[1]])
    return float(measured @ expected / (np.linalg.norm(measured) * np.linalg.norm(expected) + 1e-12))


def onset(w, sample_rate):
    a = np.abs(w)
    return int(np.argmax(a > 0.2 * a.max())) / sample_rate


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=WORKSPACE_ROOT / 'datasets/mp3d-habitat/mp3d')
    ap.add_argument('--screening', type=Path, nargs='+', default=SCREENING_DIRS,
                    help='Screening output folders, searched in order')
    ap.add_argument('--materials', type=Path,
                    default=WORKSPACE_ROOT / 'datasets/mp3d-habitat/mp3d_material_config.json')
    ap.add_argument('--scene', required=True)
    ap.add_argument('--region', type=int, required=True)
    ap.add_argument('--sample-rate', type=int, default=48000)
    ap.add_argument('--rays', type=int, default=20000)
    ap.add_argument('--threads', type=int, default=DEFAULT_THREADS)
    ap.add_argument('--output', type=Path, default=WORKSPACE_ROOT / 'outputs/soundspaces_check')
    args = ap.parse_args()
    args.order = 1

    settings, rec, _ = find_room(args.screening, args.scene, args.region)
    args.ear_height = settings['ear_height']
    line = rec['line']
    early_problems, _ = check_early_loss(args, args.scene, line)
    sim, sensor = make_sim(args.root, args.scene, args)

    lo, hi = sim.pathfinder.get_bounds()
    print(f'Habitat navmesh bounds (x, y-up, z): {np.round(lo, 2)} .. {np.round(hi, 2)}')
    print(f'Receiver in Habitat frame: {line["receiver"]["habitat_xyz"]}')

    place_receiver(sim, line)

    args.output.mkdir(parents=True, exist_ok=True)
    receiver = np.array(line['receiver']['habitat_xyz'])
    results, problems = [], []
    for src in (line['sources'][0], line['sources'][-1]):
        sensor.setAudioSourceTransform(np.array(src['habitat_xyz']))
        ir = to_foa(np.array(sim.get_sensor_observations()['audio_sensor']))
        if not np.isfinite(ir).all() or not np.abs(ir).max() > 0:
            raise SystemExit(f'FAIL: empty or non-finite IR at {src["distance_m"]} m')
        if not results:
            problems, _ = check_room_mesh(sensor, args.root, args.scene,
                                          args.output / f'{args.scene}_acoustic_mesh.obj')
        path = args.output / f'{args.scene}_r{args.region}_d{src["distance_m"]:.1f}m.wav'
        wavfile.write(path, args.sample_rate, ir.T.astype(np.float32))
        t0 = onset(ir[0], args.sample_rate)
        k = int(t0 * args.sample_rate)
        cos = direction_cosine(ir, np.array(src['habitat_xyz']) - receiver, k)
        results.append((src['distance_m'], t0, cos))
        print(f'{src["distance_m"]:.1f} m: {ir.shape[0]} ch, {ir.shape[1]} samples, onset {t0 * 1e3:.2f} ms, '
              f'direction cosine {cos:+.2f}  -> {path}')

    (d1, t1, c1), (d2, t2, c2) = results
    expected_dt = (d2 - d1) / SPEED_OF_SOUND
    ok_delay = abs((t2 - t1) - expected_dt) < 0.002
    agree = min(c1, c2) > MIN_DIRECTION_COSINE
    print(f'Delay difference {1e3 * (t2 - t1):.2f} ms, expected {1e3 * expected_dt:.2f} ms: '
          f'{"OK" if ok_delay else "MISMATCH (check source and receiver positions)"}')
    print(f'Direct-sound direction: {"OK" if agree else "MISMATCH"}')
    problems += early_problems
    if not ok_delay:
        problems.append('the direct-sound delay does not match the distance')
    if not agree:
        problems.append('the direct-sound direction does not point to the source')
    if problems:
        raise SystemExit('RESULT: FAIL\n  - ' + '\n  - '.join(problems))
    print('RESULT: PASS')


if __name__ == '__main__':
    main()
