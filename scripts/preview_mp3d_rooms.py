#!/usr/bin/env python3
"""Render review images for rooms that passed screen_mp3d_rooms.py.

Each image shows the candidate line in the coloured Matterport semantic mesh:
a top-down view with the ceiling removed, a side cutaway along the whole line
(the wall on the camera side is removed), and an elevated 3D view from a spot
in the room chosen so that all points are in frame. Annotated mirrors are
tinted magenta and windows cyan. Markers: red R = receiver (microphone),
yellow = source with its distance in metres; a hollow marker is hidden behind
geometry from that camera.

Also writes index.html (all images with metrics) and review.csv, where the
reviewer records keep/reject per room. Everything is rendered by CPU ray
casting, so it runs on HPC nodes without a display or GPU.
"""
import argparse
import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import trimesh

from mp3d_scene import SceneMesh, read_house, read_objects, scene_files, signed_clearance

HIGHLIGHT = {'mirror': np.array([1.0, 0.0, 1.0]), 'window': np.array([0.0, 0.85, 1.0])}

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


def shade(mesh, origins, dirs, dist, tri):
    pts = origins + dirs * np.where(np.isfinite(dist), dist, 0)[:, None]
    rgb = mesh.colors(pts, tri, dirs)
    if mesh.face_category is not None:
        for name, color in HIGHLIGHT.items():
            sel = tri >= 0
            sel[sel] = mesh.face_category[tri[sel]] == name
            rgb[sel] = 0.45 * rgb[sel] + 0.55 * color
    return rgb


def top_down(mesh, region, extent, res, cut):
    (x0, y0), (x1, y1) = extent
    xs = np.arange(x0, x1, res)
    ys = np.arange(y1, y0, -res)
    gx, gy = np.meshgrid(xs, ys)
    z = region.floor_z + cut
    origins = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], 1)
    dirs = np.tile([0, 0, -1.0], (len(origins), 1))
    dist, tri = mesh.first_hit(origins, dirs)
    rgb = shade(mesh, origins, dirs, dist, tri)
    # Darken surfaces above the floor so furniture stands out.
    lift = np.clip((cut - np.where(np.isfinite(dist), dist, cut)) / cut, 0, 1)
    rgb *= (1 - 0.35 * lift)[:, None]
    return rgb.reshape(gx.shape + (3,))


def perspective(mesh, cam, target, size, hfov_deg):
    w, h = size
    f = target - cam
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    fx = (w / 2) / np.tan(np.radians(hfov_deg) / 2)
    px, py = np.meshgrid(np.arange(w) + 0.5 - w / 2, h / 2 - (np.arange(h) + 0.5))
    dirs = f + (px[..., None] * right + py[..., None] * up) / fx
    dirs = dirs.reshape(-1, 3)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    origins = np.repeat(cam[None], len(dirs), 0)
    dist, tri = mesh.first_hit(origins, dirs)
    rgb = shade(mesh, origins, dirs, dist, tri)
    def project(p):
        v = p - cam
        depth = v @ f
        return np.array([w / 2 + fx * (v @ right) / depth, h / 2 - fx * (v @ up) / depth]), depth
    return rgb.reshape(h, w, 3), project


def side_cutaway(mesh, region, receiver, u, side, length, res, top):
    """Orthographic view across the line from `side`, removing geometry on that side."""
    s = np.arange(-0.8, length + 0.8, res)
    z = region.floor_z + np.arange(top, 0, -res)
    gs, gz = np.meshgrid(s, z)
    base = receiver[None, :2] + gs.ravel()[:, None] * u[None, :2]
    base = np.column_stack([base, gz.ravel()])
    out_dirs = np.tile(side, (len(base), 1))
    free, _ = mesh.first_hit(base, out_dirs)
    back = np.minimum(np.where(np.isfinite(free), free - 0.03, 3.0), 3.0).clip(0)
    origins = base + out_dirs * back[:, None]
    dist, tri = mesh.first_hit(origins, -out_dirs)
    img = shade(mesh, origins, -out_dirs, dist, tri).reshape(gs.shape + (3,))
    return img, (s[0], s[-1], region.floor_z, region.floor_z + top), back.reshape(gs.shape)


def safe_offset(mesh, origin, direction, want, keep=0.25):
    d, _ = mesh.first_hit(origin[None], direction[None])
    return float(np.clip(min(want, d[0] - keep), 0.0, want))


def marker(ax, x, y, lab, hidden=False, size=1.0):
    is_r = lab.startswith('R')
    ax.plot(x, y, 'o', ms=(11 if is_r else 8) * size, mfc='none' if hidden else
            ('red' if is_r else 'gold'), mec='black', mew=1.3, zorder=5)


def label(ax, x, y, dx, dy, lab):
    """Text box offset by (dx, dy) points with a thin leader line."""
    ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords='offset points', fontsize=8,
                ha='center', va='center', zorder=6,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='0.4', lw=0.5, alpha=0.9),
                arrowprops=dict(arrowstyle='-', color='0.2', lw=0.6))


def label_offsets(n, along_px, normal_px, dist=22):
    """Alternate labels on both sides of the line so neighbours do not overlap."""
    nrm = np.asarray(normal_px, float)
    nrm /= np.linalg.norm(nrm) + 1e-12
    return [tuple((dist if i % 2 == 0 else -dist) * nrm) for i in range(n)]


def oblique_camera(mesh, region, points, height):
    """Pick a camera inside the room that sees every point within a moderate field of view."""
    allp = np.concatenate(region.polygons)
    gx, gy = np.meshgrid(np.arange(allp[:, 0].min(), allp[:, 0].max(), 0.4),
                         np.arange(allp[:, 1].min(), allp[:, 1].max(), 0.4))
    cand = np.stack([gx.ravel(), gy.ravel()], 1)
    cand = cand[signed_clearance(cand, region.polygons) >= 0.35]
    target = points.mean(0)
    best = None
    for c in cand:
        cam = np.array([c[0], c[1], height])
        if np.linalg.norm(cam[:2] - target[:2]) < 1.0:
            continue
        v = points - cam
        d = v / np.linalg.norm(v, axis=1, keepdims=True)
        f = (target - cam) / np.linalg.norm(target - cam)
        half = np.degrees(np.arccos(np.clip(d @ f, -1, 1))).max()
        if half > 52:
            continue
        hit, _ = mesh.first_hit(np.repeat(cam[None], len(points), 0), v)
        visible = int((hit >= np.linalg.norm(v, axis=1) - 0.05).sum())
        # Prefer seeing every point, then a view across the line rather than along it.
        across = 1 - abs(f[:2] @ (points[-1, :2] - points[0, :2])) / (
            np.linalg.norm(f[:2]) * np.linalg.norm(points[-1, :2] - points[0, :2]) + 1e-9)
        key = (visible, round(across, 1), -half)
        if best is None or key > best[0]:
            best = (key, cam, min(2 * half + 14, 110))
    return (best[1], target, best[2]) if best else None


def render_room(mesh, regions, rec, out_path, res, view_size, shell=None):
    region = next(r for r in regions if r.index == rec['region'])
    line = rec['line']
    receiver = np.array(line['receiver']['mp3d_xyz'])
    sources = np.array([s['mp3d_xyz'] for s in line['sources']])
    dists = [s['distance_m'] for s in line['sources']]
    points = np.vstack([receiver, sources])
    labels = ['R (mic)'] + [f'{d:g} m' for d in dists]
    u = np.array(line['direction_mp3d_xy'] + [0.0])
    perp = np.array([-u[1], u[0], 0.0])
    mid = (receiver + sources[-1]) / 2
    offsets = label_offsets(len(points), u[:2], perp[:2], 24)

    allp = np.concatenate(region.polygons)
    lo = np.minimum(allp.min(0), points[:, :2].min(0)) - 0.6
    hi = np.maximum(allp.max(0), points[:, :2].max(0)) + 0.6
    cut = min(region.height - 0.15, 2.2)

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15])
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(top_down(mesh, region, (lo, hi), res, cut), extent=(lo[0], hi[0], lo[1], hi[1]))
    for r in regions:
        if r.level == region.level:
            for p in r.polygons:
                q = np.vstack([p, p[:1]])
                ax.plot(q[:, 0], q[:, 1], color='tab:blue' if r is region else 'tab:gray',
                        lw=2.2 if r is region else 0.8, ls='-' if r is region else '--')
    if shell is not None:
        q = np.array(shell['shell_polygon_mp3d_xy'])
        q = np.vstack([q, q[:1]])
        ax.plot(q[:, 0], q[:, 1], color='darkorange', lw=1.8, ls=(0, (4, 2)), zorder=3)
    ax.plot(points[:, 0], points[:, 1], '-', color='red', lw=1.2, zorder=4)
    for p, lab, off in zip(points, labels, offsets):
        marker(ax, p[0], p[1], lab)
        label(ax, p[0], p[1], off[0], off[1], lab)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect('equal')
    ax.set_title(f'Top-down, everything above {cut:.1f} m removed (blue = this room, '
                 'grey dashed = other rooms' + (', orange dashed = sealing shell' if shell else '') + ')',
                 fontsize=9)
    ax.set_xlabel('mp3d x (m)'); ax.set_ylabel('mp3d y (m)')

    # Side cutaway, looking from the side with more free space.
    length = float(np.linalg.norm(sources[-1, :2] - receiver[:2]))
    room = [safe_offset(mesh, mid, s * perp, 4.0) for s in (1, -1)]
    side = perp if room[0] >= room[1] else -perp
    img, ext, back = side_cutaway(mesh, region, receiver, u, side, length, 0.015, cut)
    a = fig.add_subplot(gs[0, 1])
    a.imshow(img, extent=ext)
    a.plot([0, length], [receiver[2], receiver[2]], '-', color='red', lw=1, zorder=4)
    for i, (p, lab) in enumerate(zip(points, labels)):
        s_along = float((p - receiver)[:2] @ u[:2])
        marker(a, s_along, p[2], lab)
        label(a, s_along, p[2], 0, 18 if i % 2 == 0 else -18, lab)
    a.set_xlabel('distance along the line from the receiver (m)')
    a.set_ylabel('height (mp3d z, m)')
    a.set_aspect('equal')
    a.set_title('Side cutaway: the wall nearest the camera is removed', fontsize=9)

    height = region.floor_z + min(region.height - 0.3, 2.6)
    view = oblique_camera(mesh, region, points, height)
    if view is None:   # fall back to a view from behind the receiver
        back_d = safe_offset(mesh, receiver, -u, 1.5)
        cam = receiver - u * back_d
        cam[2] = height
        view = (cam, receiver + u * 3.5, 90)
    cam, target, fov = view
    img, project = perspective(mesh, cam, target, view_size, fov)
    a = fig.add_subplot(gs[1, 1])
    a.imshow(img)
    px = [project(p) for p in points]
    screen = np.array([q for q, _ in px])
    along = screen[-1] - screen[0]
    normal = np.array([-along[1], along[0]])
    if normal[1] > 0:
        normal = -normal          # first label goes above the line on screen
    offs = label_offsets(len(points), along, normal * np.array([1, -1]), 20)
    a.plot(screen[:, 0], screen[:, 1], '-', color='red', lw=1, zorder=4)
    for p, lab, (q, depth), off in zip(points, labels, px, offs):
        if depth <= 0 or not (0 <= q[0] < view_size[0] and 0 <= q[1] < view_size[1]):
            continue
        v = p - cam
        d, _ = mesh.first_hit(cam[None], v[None])
        marker(a, q[0], q[1], lab, hidden=d[0] < np.linalg.norm(v) - 0.05)
        label(a, q[0], q[1], off[0], off[1], lab)
    a.set_title(f'3D view from inside the room (camera {cam[2] - region.floor_z:.1f} m above floor, '
                'hollow = hidden behind an object)', fontsize=9)
    a.axis('off')
    verdict = ('PASS' if not line.get('failures') else 'FAIL: ' + ', '.join(line['failures']))
    fig.suptitle(f"[{verdict}] {rec['scene']} region {rec['region']} ({rec['room_type']}), "
                 f"area {rec['area_m2']:.1f} m², height {rec['height_m']:.2f} m   "
                 "(cyan = annotated window, magenta = mirror)\n"
                 + ("Sealing shell seen through holes: orange = wall, green = ceiling, "
                    "brown = floor, red = other material\n" if shell else "")
                 + f"leak {line['leak_fraction']:.3f}, escape {line['escape_fraction']:.3f}, "
                 f"wall margin {line['wall_margin_m']:.2f} m, "
                 f"min clearance {line['min_point_clearance_m']:.2f} m, "
                 f"points over furniture {line['points_over_furniture']} | "
                 f"mirrors {rec.get('mirror_count', '?')} ({rec.get('mirror_area_m2', 0):.1f} m²), "
                 f"windows {rec.get('window_area_m2', 0):.1f} m²", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--screening', type=Path, default=WORKSPACE_ROOT / 'outputs/mp3d_room_screening',
                    help='Output folder of screen_mp3d_rooms.py')
    ap.add_argument('--root', type=Path, default=WORKSPACE_ROOT / 'datasets/mp3d-habitat/mp3d')
    ap.add_argument('--top', type=int, default=20, help='Render the N best-ranked candidates')
    ap.add_argument('--rooms', nargs='+', metavar='SCENE:REGION',
                    help='Render these rooms instead of the top N; failed rooms with a '
                         'mesh-checked line show their closest miss')
    ap.add_argument('--output', type=Path, help='Default: <screening>/previews')
    ap.add_argument('--resolution', type=float, default=0.02, help='Top-down metres per pixel')
    ap.add_argument('--view-size', type=int, nargs=2, default=[900, 520])
    args = ap.parse_args()
    out_dir = args.output or args.screening / 'previews'
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.screening / 'candidates.csv') as f:
        candidates = list(csv.DictReader(f))
    if args.rooms:
        with open(args.screening / 'rooms.csv') as f:
            rooms = {(r['scene'], r['region']): r for r in csv.DictReader(f)}
        ranks = {(c['scene'], c['region']): c['rank'] for c in candidates}
        selected = []
        for key in (tuple(r.split(':')) for r in args.rooms):
            if key not in rooms:
                ap.error('Not screened: ' + ':'.join(key))
            selected.append({**rooms[key], 'rank': ranks.get(key, '0')})
    else:
        selected = candidates[:args.top]

    meshes, entries = {}, []
    for c in selected:
        scene, region = c['scene'], int(c['region'])
        data = json.loads((args.screening / 'scenes' / f'{scene}.json').read_text())
        rec = next(r for r in data['regions'] if r['region'] == region)
        if 'line' not in rec:
            if 'closest_line' not in rec:
                print(f"Skip {scene}:{region}: {rec['reason']} (no line was mesh-checked)")
                continue
            rec = {**rec, 'line': rec['closest_line']}
        house, glb = scene_files(args.root, scene)   # glb = semantic PLY when present
        if scene not in meshes:
            meshes.clear()   # keep one textured scene in memory at a time
            meshes[scene] = (SceneMesh(glb, read_objects(house)), read_house(house))
        mesh, regions = meshes[scene]
        name = f"{int(c['rank']):03d}_{scene}_region{region}.png"
        seal = args.root / scene / f'{scene}.seal.json'
        shell = json.loads(seal.read_text()) if seal.exists() else None
        render_room(mesh, regions, rec, out_dir / name, args.resolution, tuple(args.view_size), shell)
        print(f'Wrote {out_dir / name}', flush=True)
        entries.append((c, name))

    rows = ''.join(
        f"<tr><td>{html.escape(c['rank'])}</td><td>{html.escape(c['scene'])}</td>"
        f"<td>{html.escape(c['region'])}</td><td>{html.escape(c['room_type'])}</td>"
        f"<td>{html.escape(c['area_m2'])}</td><td>{html.escape(c['leak_fraction'])}</td>"
        f"<td><a href='{name}'><img src='{name}' width='640'></a></td></tr>"
        for c, name in entries)
    (out_dir / 'index.html').write_text(
        "<!doctype html><meta charset='utf-8'><title>MP3D room candidates</title>"
        "<style>body{font-family:sans-serif}td{padding:4px;vertical-align:top}</style>"
        "<table><tr><th>Rank</th><th>Scene</th><th>Region</th><th>Type</th><th>Area m²</th>"
        f"<th>Leak</th><th>Preview</th></tr>{rows}</table>\n")
    review = out_dir / 'review.csv'
    if not review.exists():
        with open(review, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['rank', 'scene', 'region', 'room_type', 'image', 'decision', 'notes'])
            for c, name in entries:
                w.writerow([c['rank'], c['scene'], c['region'], c['room_type'], name, '', ''])
    print(f'Open {out_dir / "index.html"}; record decisions in {review}')


if __name__ == '__main__':
    main()
