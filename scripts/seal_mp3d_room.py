#!/usr/bin/env python3
"""Close the mesh holes of one Matterport3D room with a shell flush with its walls.

The shell follows the annotated floor polygon of the room, moved per edge onto
the scanned wall (measured by ray casting) and set --offset (default 2 cm)
behind it; the floor and ceiling plates sit the same distance below the lowest
floor and above the highest ceiling. Where the scan is intact, sound hits the
real surfaces first; where there is a hole (glass, missing ceiling, open
doorway), the shell fills it in the plane of the wall, like a patch, leaving
almost no gap. Doorways to other rooms are closed too, so the room becomes one
sealed space.

Edges whose outside is open (doorways, open-plan boundaries: no scanned wall
within --max-wall-gap) are closed in the plane of the annotated edge.

The shell is split into patches (default 0.5 m). Each patch copies the semantic
category with the largest surface area among the scanned faces near it: within
--radius along the shell and within --slab of the shell plane, i.e. the scanned
wall, ceiling or floor right in front of it rather than furniture in the room.
Windows, mirrors, misc and void faces do not vote (they are holes or noise), so
SoundSpaces 2.0 gives each patch the acoustic material of its surroundings. It reuses the id of an existing object of that
category, so the .house file stays valid.

Output: a new Habitat scene <scene>_sealed_r<region> next to the original,
with the shell added to its _semantic.ply; .glb, .house and .navmesh link to
the originals. SoundSpaces reads the semantic mesh only with materials enabled
(AudioSensorSpec.enableMaterials = True); without it the shell is ignored.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from mp3d_scene import (SceneMesh, append_to_semantic_ply, read_house, read_objects,
                        scene_files, signed_clearance)

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
SKIP_CATEGORIES = {'void', 'unknown', 'misc', 'window', 'mirror'}
SHELL_COLORS = {'wall': (255, 140, 0), 'ceiling': (120, 220, 90), 'floor': (150, 90, 40)}
OTHER_COLOR = (230, 40, 40)


def ccw(poly):
    x, y = poly[:, 0], poly[:, 1]
    area = 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return poly if area > 0 else poly[::-1]


def clean(poly, tol=1e-3):
    keep = np.linalg.norm(poly - np.roll(poly, -1, axis=0), axis=1) > tol
    return poly[keep]


def edge_normals(poly):
    d = np.roll(poly, -1, axis=0) - poly
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return np.stack([d[:, 1], -d[:, 0]], 1)     # outward for a CCW polygon


def wall_offsets(mesh, poly, region, base, max_extra, step=0.25, inset=0.3, surface_pct=75):
    """Per-edge distance from the annotated edge out to the scanned wall.

    The median hit decides whether there is a wall at all; the wall plane is the
    surface_pct percentile of the hits within reach, so furniture standing in
    front of the wall does not pull the shell into the room."""
    normals = edge_normals(poly)
    heights = region.floor_z + np.array([0.3, 1.0, 1.7, 2.4])
    heights = heights[heights < region.floor_z + region.height - 0.1]
    out, measured = [], []
    for i, n in enumerate(normals):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        length = np.linalg.norm(b - a)
        ts = np.arange(0.1, max(length - 0.1, 0.1) + 1e-9, step) / max(length, 1e-9)
        pts = a + np.outer(np.clip(ts, 0, 1), b - a) - n * inset
        origins = np.array([[p[0], p[1], z] for p in pts for z in heights])
        dirs = np.tile([n[0], n[1], 0.0], (len(origins), 1))
        d, _ = mesh.first_hit(origins, dirs)
        d = d[np.isfinite(d)] - inset
        wall = float(np.median(d)) if len(d) >= 3 else np.inf
        if wall <= max_extra:
            near = d[d <= max_extra]
            wall = float(np.percentile(near, surface_pct))
            out.append(base + max(wall, 0.05 - inset))
        else:   # No wall within reach: an opening, so close it at the annotated edge.
            out.append(base)
        measured.append(wall)
    return np.array(out), measured


def offset_polygon(poly, offsets, mitre_limit=3.0):
    """Move every edge outwards by its own offset and intersect neighbours."""
    n = edge_normals(poly)
    m = len(poly)
    new = []
    for i in range(m):
        j = (i - 1) % m
        p1, d1 = poly[j] + n[j] * offsets[j], poly[i] - poly[j]
        p2, d2 = poly[i] + n[i] * offsets[i], poly[(i + 1) % m] - poly[i]
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-9 * np.linalg.norm(d1) * np.linalg.norm(d2):
            q = poly[i] + n[i] * max(offsets[i], offsets[j])
        else:
            t = ((p2 - p1)[0] * d2[1] - (p2 - p1)[1] * d2[0]) / den
            q = p1 + t * d1
            limit = mitre_limit * max(offsets[i], offsets[j], 0.3)
            if np.linalg.norm(q - poly[i]) > limit:   # very sharp corner: bevel
                q = poly[i] + (q - poly[i]) / np.linalg.norm(q - poly[i]) * limit
        new.append(q)
    return np.array(new)


def ear_clip(poly):
    """Triangulate a simple CCW polygon; returns index triples."""
    idx = list(range(len(poly)))
    tris = []
    def inside(p, a, b, c):
        def s(u, v, w):
            return (u[0] - w[0]) * (v[1] - w[1]) - (v[0] - w[0]) * (u[1] - w[1])
        d1, d2, d3 = s(p, a, b), s(p, b, c), s(p, c, a)
        return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= 1e-12:
                continue    # reflex vertex
            if any(inside(poly[o], a, b, c) for o in idx if o not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:
            break           # degenerate input: fall back to a fan below
    if len(idx) == 3:
        tris.append(tuple(idx))
    elif len(idx) > 3:
        tris += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    return np.array(tris)


def subdivide(tris, max_edge):
    """Split 3D triangles (k, 3, 3) at edge midpoints until every edge <= max_edge."""
    out, todo = [], list(tris)
    while todo:
        t = todo.pop()
        e = [np.linalg.norm(t[(k + 1) % 3] - t[k]) for k in range(3)]
        if max(e) <= max_edge:
            out.append(t)
            continue
        a, b, c = t
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        todo += [np.array(x) for x in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
    return np.array(out)


def build_shell(poly, z0, z1, patch):
    """Triangles (k, 3, 3) of the side walls, floor plate and ceiling plate, plus a role."""
    tris, roles = [], []
    m = len(poly)
    for i in range(m):
        a, b = poly[i], poly[(i + 1) % m]
        nu = max(1, int(np.ceil(np.linalg.norm(b - a) / patch)))
        nz = max(1, int(np.ceil((z1 - z0) / patch)))
        us, zs = np.linspace(0, 1, nu + 1), np.linspace(z0, z1, nz + 1)
        for u0, u1 in zip(us[:-1], us[1:]):
            p0, p1 = a + (b - a) * u0, a + (b - a) * u1
            for za, zb in zip(zs[:-1], zs[1:]):
                q = [np.array([*p0, za]), np.array([*p1, za]), np.array([*p1, zb]), np.array([*p0, zb])]
                tris += [np.array([q[0], q[1], q[2]]), np.array([q[0], q[2], q[3]])]
                roles += ['wall', 'wall']
    plate = ear_clip(poly)
    for z, role in ((z0, 'floor'), (z1, 'ceiling')):
        flat = np.array([[np.array([*poly[i], z]) for i in t] for t in plate])
        for t in subdivide(flat, patch * 1.5):
            tris.append(t)
            roles.append(role)
    return np.array(tris), roles


class FaceVote:
    """Largest-area semantic category among scanned faces near a shell patch."""

    def __init__(self, mesh, lo, hi):
        from scipy.spatial import cKDTree
        cent = mesh.mesh.triangles_center
        keep = ((cent >= lo) & (cent <= hi)).all(1)
        keep &= ~np.isin(mesh.face_category, list(SKIP_CATEGORIES))
        self.cent = cent[keep]
        self.area = mesh.mesh.area_faces[keep]
        self.cat = mesh.face_category_id[keep]
        self.names = mesh.category_names
        self.tree = cKDTree(self.cent)

    def vote(self, tri, radius, slab):
        c = tri.mean(0)
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        n /= np.linalg.norm(n) + 1e-12
        idx = np.array(self.tree.query_ball_point(c, radius + slab), dtype=int)
        if not len(idx):
            return None
        rel = self.cent[idx] - c
        along = np.abs(rel @ n)
        lateral = np.linalg.norm(rel - np.outer(rel @ n, n), axis=1)
        sel = (along <= slab) & (lateral <= radius)
        if not sel.any():
            return None
        area = np.bincount(self.cat[idx[sel]], weights=self.area[idx[sel]], minlength=len(self.names))
        return self.names[int(np.argmax(area))]


def representative_objects(objects, region_index, mesh):
    """One existing object id per category, preferring objects of this room."""
    present = set(np.unique(mesh.face_object))
    rep = {}
    for prefer_room in (True, False):
        for obj, (region, cat) in sorted(objects.items()):
            if obj in present and cat not in rep and (region == region_index) == prefer_room:
                rep[cat] = obj
    return rep


def link(src, dst):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(os.path.relpath(src, dst.parent), dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('room', help='SCENE:REGION, e.g. VFuaQ6m2Qom:13')
    ap.add_argument('--root', type=Path, default=WORKSPACE_ROOT / 'datasets/mp3d-habitat/mp3d')
    ap.add_argument('--offset', type=float, default=0.02,
                    help='How far the shell sits behind the scanned walls/floor/ceiling (m)')
    ap.add_argument('--max-wall-gap', type=float, default=1.0,
                    help='Largest distance the shell follows a wall beyond the annotated edge (m)')
    ap.add_argument('--patch', type=float, default=0.5, help='Shell patch size for materials (m)')
    ap.add_argument('--radius', type=float, default=1.0,
                    help='Vote neighbourhood along the shell surface (m)')
    ap.add_argument('--slab', type=float, default=0.6,
                    help='Vote only on faces within this distance of the shell plane (m)')
    ap.add_argument('--ear-height', type=float, default=1.5)
    args = ap.parse_args()
    scene, region_index = args.room.split(':')
    region_index = int(region_index)

    house, mesh_path = scene_files(args.root, scene)
    if mesh_path.suffix != '.ply':
        ap.error(f'{scene}_semantic.ply is required (download it with fetch_mp3d_habitat.py)')
    objects = read_objects(house)
    region = next(r for r in read_house(house) if r.index == region_index)
    if len(region.polygons) != 1:
        ap.error(f'Region has {len(region.polygons)} floor polygons; only one is supported')
    mesh = SceneMesh(mesh_path, objects)
    poly = ccw(clean(region.polygons[0]))

    offsets, measured = wall_offsets(mesh, poly, region, args.offset, args.max_wall_gap)
    shell_poly = offset_polygon(poly, offsets)

    # Vertical extent: just below the lowest floor and above the highest ceiling seen in the room.
    xs, ys = np.meshgrid(np.arange(poly[:, 0].min(), poly[:, 0].max(), 0.25),
                         np.arange(poly[:, 1].min(), poly[:, 1].max(), 0.25))
    pts = np.stack([xs.ravel(), ys.ravel()], 1)
    pts = pts[signed_clearance(pts, [poly]) > 0.2]
    z_ear = region.floor_z + args.ear_height
    origins = np.column_stack([pts, np.full(len(pts), z_ear)])
    up, _ = mesh.first_hit(origins, np.tile([0, 0, 1.0], (len(pts), 1)))
    down, _ = mesh.first_hit(origins, np.tile([0, 0, -1.0], (len(pts), 1)))
    ceil_z = z_ear + up[np.isfinite(up) & (up < region.height + 2)]
    floor_z = z_ear - down[np.isfinite(down) & (down < args.ear_height + 1)]
    # Scanned surfaces decide (the annotated height can be well above the real ceiling);
    # the annotation is only a fallback when nothing was hit.
    z1 = (np.percentile(ceil_z, 95) if len(ceil_z) >= 10 else region.floor_z + region.height) + args.offset
    z0 = (np.percentile(floor_z, 5) if len(floor_z) >= 10 else region.floor_z) - args.offset

    tris, roles = build_shell(shell_poly, z0, z1, args.patch)
    lo = np.array([*shell_poly.min(0), z0]) - args.radius - 0.5
    hi = np.array([*shell_poly.max(0), z1]) + args.radius + args.slab + 0.5
    voter = FaceVote(mesh, lo, hi)
    reps = representative_objects(objects, region.index, mesh)
    cats, fallback = [], 0
    for t, role in zip(tris, roles):
        cat = voter.vote(t, args.radius, args.offset + args.slab)
        if cat is None or cat not in reps:
            cat = role if role in reps else 'wall'
            fallback += 1
        cats.append(cat)
    object_ids = np.array([reps[c] for c in cats])
    colors = np.array([SHELL_COLORS.get(c, OTHER_COLOR) for c in cats], dtype=np.uint8)

    name = f'{scene}_sealed_r{region_index}'
    out = args.root / name
    out.mkdir(exist_ok=True)
    src_dir = args.root / scene
    for suffix in ('.glb', '.navmesh', '.house'):
        if (src_dir / f'{scene}{suffix}').exists():
            link(src_dir / f'{scene}{suffix}', out / f'{name}{suffix}')
    append_to_semantic_ply(mesh_path, out / f'{name}_semantic.ply',
                           tris.reshape(-1, 3), np.repeat(colors, 3, axis=0),
                           np.arange(len(tris) * 3).reshape(-1, 3), object_ids)

    area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) / 2
    by_cat = {}
    for c, a in zip(cats, area):
        by_cat[str(c)] = round(by_cat.get(str(c), 0.0) + float(a), 2)
    info = {'source_scene': scene, 'region': region_index, 'room_type': region.name,
            'offset_m': args.offset, 'patch_m': args.patch, 'vote_radius_m': args.radius,
            'shell_polygon_mp3d_xy': np.round(shell_poly, 4).tolist(),
            'annotated_polygon_mp3d_xy': np.round(poly, 4).tolist(),
            'edge_wall_distance_m': [None if not np.isfinite(m) else round(m, 3) for m in measured],
            'edge_shell_offset_m': np.round(offsets, 3).tolist(),
            'shell_z_m': [round(float(z0), 3), round(float(z1), 3)],
            'shell_area_by_category_m2': by_cat, 'patches_without_vote': fallback,
            'note': 'Shell only in the semantic mesh: render RIRs with enableMaterials=True.'}
    (out / f'{name}.seal.json').write_text(json.dumps(info, indent=1) + '\n')
    print(f'Wrote scene {name} in {out}')
    print(f'Shell: {len(tris)} triangles, {area.sum():.1f} m2, z {z0:.2f}..{z1:.2f} m; '
          f'materials by area: {by_cat}; patches without a vote: {fallback}')


if __name__ == '__main__':
    main()
