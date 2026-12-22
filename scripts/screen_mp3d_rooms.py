#!/usr/bin/env python3
"""Screen Matterport3D rooms for a fixed-receiver horizontal distance line.

For every annotated region (room), search for a straight horizontal line at ear
height: one receiver and sources at the requested distances (default 1-6 m in
0.5 m steps), all inside the same region. A line passes when, on the real mesh,
it keeps a margin from the annotated walls, has a clear line of sight, sits over
visible floor under a visible ceiling, has no obstacle near any point, and the
mesh is closed around every point. Before any line is tried, the whole room must
be sealed: no annotated windows or mirrors, almost no holes in the floor or
ceiling, and almost no rays escaping the mesh from points spread over the room.
Passing rooms are ranked by how open they are to other spaces (rays that stay
in the mesh but end outside the annotated room, e.g. through doorways).

With --annotation-only, only the .house annotations are used (no mesh needed):
rooms without windows/mirrors where the line fits inside the annotated floor
polygon are reported as `fits_annotation`, ranked by size. Use it to pick scenes worth downloading.

Uses <scene>_semantic.ply when present (falls back to the .glb). Unannotated
glass and small mesh defects still need the visual check from
preview_mp3d_rooms.py.
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from mp3d_scene import (ClearanceGrid, SceneMesh, fibonacci_sphere, mp3d_to_habitat,
                        read_house, read_objects, scene_files)

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXCLUDE = 'p x y Z s'   # outdoor areas, balconies, junk, stairs


def parse_distances(text):
    if ':' in text:
        start, stop, step = map(float, text.split(':'))
        return np.round(np.arange(start, stop + step / 2, step), 6)
    return np.array(sorted(float(x) for x in text.replace(',', ' ').split()))


def polygon_area(polygons):
    return float(sum(abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) -
                         np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 2 for p in polygons))


def feasible_lines(grid, max_d, margin, receiver_step, n_dirs):
    """All (receiver, direction) pairs whose whole segment keeps the wall margin."""
    stride = max(1, int(round(receiver_step / grid.res)))
    pts = grid.points[::stride, ::stride].reshape(-1, 2)
    vals = grid.values[::stride, ::stride].ravel()
    receivers = pts[vals >= margin]
    if not len(receivers):
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    ang = np.arange(n_dirs) * 2 * np.pi / n_dirs
    dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
    t = np.linspace(0, max_d, int(np.ceil(max_d / 0.1)) + 1)
    clear = np.concatenate([
        grid.lookup(chunk[:, None, None] + dirs[None, :, None] * t[None, None, :, None]).min(axis=2)
        for chunk in np.array_split(receivers, max(1, len(receivers) // 200))])
    ri, di = np.nonzero(clear >= margin)
    return receivers[ri], dirs[di], clear[ri, di]


def diverse(receivers, dirs, clear, k, min_shift=0.5, min_angle_deg=20):
    order = np.argsort(-clear)
    chosen = []
    cos_lim = np.cos(np.radians(min_angle_deg))
    for i in order:
        if all(np.linalg.norm(receivers[i] - receivers[j]) > min_shift or
               dirs[i] @ dirs[j] < cos_lim for j in chosen):
            chosen.append(i)
            if len(chosen) == k:
                break
    return chosen


def check_line(mesh, region, grid, r2, u2, distances, args, sphere):
    z = region.floor_z + args.ear_height
    u = np.array([u2[0], u2[1], 0.0])
    perp = np.array([-u2[1], u2[0], 0.0])
    p0 = np.array([r2[0], r2[1], z])
    pts = np.vstack([p0, p0 + distances[:, None] * u])
    max_d = distances.max()
    m = {}

    offsets = np.array([[0, 0, 0], perp * args.tube_radius, -perp * args.tube_radius,
                        [0, 0, args.tube_radius], [0, 0, -args.tube_radius]])
    los, _ = mesh.first_hit(p0 + offsets, np.repeat(u[None], len(offsets), 0))
    m['line_of_sight_m'] = float(los.min())

    down, _ = mesh.first_hit(pts, np.tile([0, 0, -1.0], (len(pts), 1)))
    up, _ = mesh.first_hit(pts, np.tile([0, 0, 1.0], (len(pts), 1)))
    m['points_without_floor'] = int(np.isinf(down).sum())
    m['points_over_furniture'] = int((down < args.ear_height - args.floor_tolerance).sum())
    m['points_without_ceiling'] = int(np.isinf(up).sum())
    m['min_ceiling_clearance_m'] = float(up.min())

    ang = np.arange(16) * 2 * np.pi / 16
    hdirs = np.stack([np.cos(ang), np.sin(ang), np.zeros(16)], 1)
    side, _ = mesh.first_hit(np.repeat(pts, 16, 0), np.tile(hdirs, (len(pts), 1)))
    m['min_point_clearance_m'] = float(side.min())

    escape, leak = [], []
    for origin in pts:
        d, _ = mesh.first_hit(np.repeat(origin[None], len(sphere), 0), sphere)
        hit = np.isfinite(d)
        escape.append(1 - hit.mean())
        hp = origin + sphere[hit] * d[hit, None]
        outside = ((grid.lookup(hp[:, :2]) < -args.leak_tolerance) |
                   (hp[:, 2] < region.floor_z - args.leak_tolerance) |
                   (hp[:, 2] > region.floor_z + region.height + args.leak_tolerance))
        leak.append(outside.mean() if len(hp) else 1.0)
    m['escape_fraction'] = float(max(escape))
    m['leak_fraction'] = float(max(leak))

    failures = []
    if m['line_of_sight_m'] < max_d + args.tube_radius:
        failures.append('line_of_sight_blocked')
    if m['points_without_floor']:
        failures.append('mesh_hole_below_point')
    if m['points_without_ceiling']:
        failures.append('no_ceiling_above_point')
    if m['min_point_clearance_m'] < args.min_clearance:
        failures.append('obstacle_near_point')
    if m['escape_fraction'] > args.max_escape:
        failures.append('mesh_not_closed')
    return pts, m, failures


def line_record(region, pts, distances, u2, poly_clear, metrics):
    floor = region.floor_z
    def point(p, d=None):
        rec = {'mp3d_xyz': np.round(p, 4).tolist(),
               'habitat_xyz': np.round(mp3d_to_habitat(p), 4).tolist(),
               'habitat_floor_xyz': np.round(mp3d_to_habitat([p[0], p[1], floor]), 4).tolist()}
        if d is not None:
            rec = {'distance_m': float(d), **rec}
        return rec
    return {'receiver': point(pts[0]),
            'sources': [point(p, d) for p, d in zip(pts[1:], distances)],
            'direction_mp3d_xy': np.round(u2, 5).tolist(),
            'wall_margin_m': float(poly_clear), **metrics}


def screen_region(mesh_loader, region, distances, args, sphere):
    area = polygon_area(region.polygons) if region.polygons else 0.0
    rec = {'region': region.index, 'label': region.label, 'room_type': region.name,
           'level': region.level, 'floor_z': region.floor_z, 'height_m': region.height,
           'area_m2': area, 'volume_m3': area * region.height}
    if region.label in args.exclude_labels:
        return {**rec, 'status': 'skipped', 'reason': 'excluded_room_type'}
    if not region.polygons:
        return {**rec, 'status': 'skipped', 'reason': 'no_floor_polygon'}
    span = np.ptp(np.concatenate(region.polygons), axis=0)
    if np.hypot(*span) < distances.max() + 2 * args.wall_margin:
        return {**rec, 'status': 'fail', 'reason': 'room_too_small'}
    grid = ClearanceGrid(region.polygons, resolution=0.05, pad=1.0)
    receivers, dirs, clear = feasible_lines(grid, distances.max(), args.wall_margin,
                                            args.receiver_step, args.directions)
    rec['feasible_lines'] = int(len(clear))
    if not len(clear):
        return {**rec, 'status': 'fail', 'reason': 'line_does_not_fit'}
    rec['max_wall_margin_m'] = float(clear.max())
    if args.annotation_only:
        rec.update(reflective_surfaces(None, mesh_loader(objects_only=True), region.index))
        fails = room_failures(rec, args)
        if fails:
            return {**rec, 'status': 'fail', 'reason': fails[0], 'room_failures': fails}
        return {**rec, 'status': 'fits_annotation', 'reason': ''}
    mesh, objects = mesh_loader()
    rec.update(reflective_surfaces(mesh, objects, region.index))
    fails = room_failures(rec, args)          # windows/mirrors: no need to ray cast
    if not fails:
        rec.update(room_sealing(mesh, region, grid, args, sphere))
        fails = room_failures(rec, args)
    if fails:
        return {**rec, 'status': 'fail', 'reason': fails[0], 'room_failures': fails}
    reasons, best = {}, None
    chosen = diverse(receivers, dirs, clear, args.lines_per_room)
    for i in chosen:
        pts, metrics, failures = check_line(mesh, region, grid, receivers[i], dirs[i],
                                            distances, args, sphere)
        for f in failures:
            reasons[f] = reasons.get(f, 0) + 1
        # Passing lines first; among failures keep the closest miss for review.
        key = (len(failures), metrics['leak_fraction'], metrics['points_over_furniture'], -clear[i])
        if best is None or key < best[0]:
            best = (key, {**line_record(region, pts, distances, dirs[i], clear[i], metrics),
                          'failures': failures})
    rec['checked_lines'] = len(chosen)
    rec['failure_counts'] = reasons
    line = best[1]
    if line['failures']:
        return {**rec, 'status': 'fail', 'reason': max(reasons, key=reasons.get),
                'closest_line': line}
    return {**rec, 'status': 'pass', 'reason': '', 'line': line}


def reflective_surfaces(mesh, objects, region_index):
    """Annotated windows and mirrors in this room (areas need the semantic mesh)."""
    area = None
    if mesh is not None and mesh.face_object is not None:
        area = np.bincount(np.maximum(mesh.face_object, 0), weights=mesh.mesh.area_faces)
    out = {'window_count': 0, 'mirror_count': 0}
    if area is not None:
        out.update(window_area_m2=0.0, mirror_area_m2=0.0)
    for obj, (region, category) in objects.items():
        if region == region_index and category in ('mirror', 'window'):
            out[category + '_count'] += 1
            if area is not None and obj < len(area):
                out[category + '_area_m2'] = round(out[category + '_area_m2'] + float(area[obj]), 3)
    return out


def room_sealing(mesh, region, grid, args, sphere):
    """Holes in floor/ceiling and ray escape measured over the whole room."""
    inside = grid.points[grid.values >= 0.3]
    stride = max(1, int(round(0.2 / grid.res)))
    sample = grid.points[::stride, ::stride][grid.values[::stride, ::stride] >= 0.3]
    if not len(sample):
        sample = inside
    z = region.floor_z + args.ear_height
    origins = np.column_stack([sample, np.full(len(sample), z)])
    down, _ = mesh.first_hit(origins, np.tile([0, 0, -1.0], (len(origins), 1)))
    up, _ = mesh.first_hit(origins, np.tile([0, 0, 1.0], (len(origins), 1)))
    floor_hole = ~(down <= args.ear_height + 0.3)
    ceiling_hole = ~(up <= region.height - args.ear_height + 0.5)
    deep = grid.points[::stride, ::stride][grid.values[::stride, ::stride] >= 0.5]
    deep = deep if len(deep) else sample
    pick = deep[np.linspace(0, len(deep) - 1, min(len(deep), args.room_probes)).astype(int)]
    rays = sphere[::2]
    esc = []
    for xy in pick:
        o = np.array([xy[0], xy[1], z])
        d, _ = mesh.first_hit(np.repeat(o[None], len(rays), 0), rays)
        esc.append(np.isinf(d).mean())
    return {'floor_hole_fraction': float(floor_hole.mean()),
            'ceiling_hole_fraction': float(ceiling_hole.mean()),
            'room_escape_fraction': float(np.mean(esc)),
            'room_escape_worst': float(np.max(esc))}


def room_failures(rec, args):
    fails = []
    if rec.get('window_count', 0) > args.max_windows:
        fails.append('has_windows')
    if rec.get('mirror_count', 0) > args.max_mirrors:
        fails.append('has_mirrors')
    if rec.get('floor_hole_fraction', 0) > args.max_floor_holes:
        fails.append('holes_in_floor')
    if rec.get('ceiling_hole_fraction', 0) > args.max_ceiling_holes:
        fails.append('holes_in_ceiling')
    if rec.get('room_escape_fraction', 0) > args.max_room_escape:
        fails.append('room_not_sealed')
    return fails


def screen_scene(root, scene, distances, args):
    house, mesh_path = scene_files(root, scene)
    regions = read_house(house)
    cache = {}
    def loader(objects_only=False):
        if objects_only:
            if 'objects' not in cache:
                cache['objects'] = read_objects(house)
            return cache['objects']
        if 'mesh' not in cache:
            objects = read_objects(house)
            cache['mesh'] = (SceneMesh(mesh_path, objects), objects)
        return cache['mesh']
    sphere = fibonacci_sphere(args.sphere_rays)
    return [{'scene': scene, **screen_region(loader, r, distances, args, sphere)} for r in regions]


def aggregate(out_dir):
    rows = []
    for p in sorted((out_dir / 'scenes').glob('*.json')):
        rows.extend(json.loads(p.read_text())['regions'])
    cols = ['scene', 'region', 'label', 'room_type', 'level', 'area_m2', 'height_m',
            'volume_m3', 'status', 'reason', 'feasible_lines', 'max_wall_margin_m', 'checked_lines', 'leak_fraction',
            'escape_fraction', 'wall_margin_m', 'min_point_clearance_m',
            'points_over_furniture', 'window_count', 'mirror_count', 'mirror_area_m2',
            'window_area_m2', 'floor_hole_fraction', 'ceiling_hole_fraction',
            'room_escape_fraction', 'room_escape_worst',
            'receiver_mp3d_xyz', 'direction_mp3d_xy']
    def flat(r):
        line = r.get('line', r.get('closest_line', {}))
        out = {c: r.get(c, line.get(c, '')) for c in cols}
        out['receiver_mp3d_xyz'] = ' '.join(map(str, line['receiver']['mp3d_xyz'])) if line else ''
        out['direction_mp3d_xy'] = ' '.join(map(str, line['direction_mp3d_xy'])) if line else ''
        for c in ('floor_hole_fraction', 'ceiling_hole_fraction', 'room_escape_fraction',
                  'room_escape_worst', 'area_m2', 'height_m', 'volume_m3', 'max_wall_margin_m', 'leak_fraction', 'escape_fraction', 'wall_margin_m',
                  'min_point_clearance_m'):
            if isinstance(out[c], float):
                out[c] = round(out[c], 4)
        return out
    flat_rows = [flat(r) for r in rows]
    # Full screen: rank by openness. Annotation-only: rank by room volume.
    passing = sorted((r for r in flat_rows if r['status'] in ('pass', 'fits_annotation')),
                     key=lambda r: (r['status'] != 'pass',
                                    r['leak_fraction'] if r['status'] == 'pass' else -r['volume_m3'],
                                    r['points_over_furniture'] if r['status'] == 'pass' else 0))
    for name, data in (('rooms.csv', flat_rows), ('candidates.csv', passing)):
        with open(out_dir / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=(['rank'] if name == 'candidates.csv' else []) + cols)
            w.writeheader()
            for i, r in enumerate(data, 1):
                w.writerow({'rank': i, **r} if name == 'candidates.csv' else r)
    counts = {}
    for r in flat_rows:
        key = r['status'] + (': ' + r['reason'] if r['reason'] else '')
        counts[key] = counts.get(key, 0) + 1
    print(f'{len(flat_rows)} regions from {len(list((out_dir / "scenes").glob("*.json")))} scenes; '
          f'{len(passing)} pass. Wrote {out_dir / "candidates.csv"}')
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f'  {v:5d}  {k}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=WORKSPACE_ROOT / 'datasets/mp3d-habitat/mp3d',
                    help='Folder with one sub-folder per scene (scene.house, scene.glb)')
    ap.add_argument('--output', type=Path,
                    help='Default: outputs/mp3d_room_screening, or outputs/mp3d_room_prescreen '
                         'with --annotation-only')
    ap.add_argument('--annotation-only', action='store_true',
                    help='Use only the .house annotations (no mesh): fast pre-screen of all scenes')
    ap.add_argument('--scenes', nargs='+', help='Scene ids; default: every scene under --root')
    ap.add_argument('--distances', default='1:6:0.5', help='start:stop:step or a list, metres')
    ap.add_argument('--ear-height', type=float, default=1.5, help='Receiver/source height above floor')
    ap.add_argument('--wall-margin', type=float, default=0.5,
                    help='Minimum distance from every point to the annotated room boundary')
    ap.add_argument('--min-clearance', type=float, default=0.3,
                    help='Minimum horizontal distance from every point to any mesh surface')
    ap.add_argument('--tube-radius', type=float, default=0.2,
                    help='Offset of the extra line-of-sight rays around the centre line')
    ap.add_argument('--floor-tolerance', type=float, default=0.2)
    ap.add_argument('--max-escape', type=float, default=0.005,
                    help='Largest fraction of rays allowed to leave the mesh from any line point')
    ap.add_argument('--max-room-escape', type=float, default=0.005,
                    help='Largest mean escape fraction from probes spread over the room')
    ap.add_argument('--max-floor-holes', type=float, default=0.01,
                    help='Largest fraction of the room floor without mesh below ear height')
    ap.add_argument('--max-ceiling-holes', type=float, default=0.01,
                    help='Largest fraction of the room without a ceiling above')
    ap.add_argument('--max-windows', type=int, default=0, help='Annotated windows allowed in the room')
    ap.add_argument('--max-mirrors', type=int, default=0, help='Annotated mirrors allowed in the room')
    ap.add_argument('--room-probes', type=int, default=25,
                    help='Positions spread over the room for the sealing check')
    ap.add_argument('--leak-tolerance', type=float, default=0.3)
    ap.add_argument('--receiver-step', type=float, default=0.25)
    ap.add_argument('--directions', type=int, default=72)
    ap.add_argument('--lines-per-room', type=int, default=24, help='Diverse lines mesh-checked per room')
    ap.add_argument('--sphere-rays', type=int, default=1000)
    ap.add_argument('--exclude-labels', default=DEFAULT_EXCLUDE,
                    help='Space-separated region label codes to skip (see mp3d_scene.REGION_LABELS)')
    ap.add_argument('--task-index', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    ap.add_argument('--task-count', type=int,
                    default=int(os.environ.get('SLURM_ARRAY_TASK_COUNT', 1)))
    ap.add_argument('--overwrite', action='store_true', help='Recompute scenes already screened')
    ap.add_argument('--no-aggregate', action='store_true', help='Skip writing the CSV summaries')
    ap.add_argument('--aggregate-only', action='store_true')
    args = ap.parse_args()
    args.exclude_labels = set(args.exclude_labels.split())
    if args.output is None:
        args.output = WORKSPACE_ROOT / ('outputs/mp3d_room_prescreen' if args.annotation_only
                                        else 'outputs/mp3d_room_screening')
    distances = parse_distances(args.distances)
    scenes_dir = args.output / 'scenes'
    scenes_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        aggregate(args.output)
        return
    scenes = args.scenes or sorted(p.name for p in args.root.iterdir()
                                   if (p / f'{p.name}.house').exists())
    scenes = scenes[args.task_index::args.task_count]
    settings = {k: (sorted(v) if isinstance(v, set) else str(v) if isinstance(v, Path) else v)
                for k, v in vars(args).items()}
    settings['distances'] = distances.tolist()
    for scene in scenes:
        out = scenes_dir / f'{scene}.json'
        if out.exists() and not args.overwrite:
            print(f'{scene}: already screened, skipping')
            continue
        t0 = time.time()
        regions = screen_scene(args.root, scene, distances, args)
        out.write_text(json.dumps({'scene': scene, 'settings': settings, 'regions': regions},
                                  indent=1) + '\n')
        n_pass = sum(r['status'] in ('pass', 'fits_annotation') for r in regions)
        print(f'{scene}: {n_pass}/{len(regions)} rooms pass ({time.time() - t0:.0f} s)', flush=True)
    if not args.no_aggregate:
        aggregate(args.output)


if __name__ == '__main__':
    main()
