"""Shared Matterport3D (Habitat release) geometry helpers.

Coordinates: the .house annotations, the _semantic.ply mesh and the .glb mesh
(as loaded by trimesh) share the original Matterport frame (metres, +Z up).
The semantic mesh is preferred: it has real vertex colours and a per-face
object id that maps to an mpcat40 category (wall, window, mirror, ...) via the
.house file. The .glb textures are Basis-compressed and are not decoded here. Habitat-Sim uses +Y up;
`mp3d_to_habitat` converts with (x, y, z) -> (x, z, -y). Verify this once with
scripts/check_soundspaces_install.py before trusting rendered RIR positions.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from matplotlib.path import Path as PolyPath

REGION_LABELS = {
    'a': 'bathroom', 'b': 'bedroom', 'c': 'closet', 'd': 'dining room',
    'e': 'entryway/foyer/lobby', 'f': 'family room', 'g': 'garage', 'h': 'hallway',
    'i': 'library', 'j': 'laundry room/mudroom', 'k': 'kitchen', 'l': 'living room',
    'm': 'meeting/conference room', 'n': 'lounge', 'o': 'office',
    'p': 'porch/terrace/deck/driveway', 'r': 'rec/game room', 's': 'stairs',
    't': 'toilet', 'u': 'utility/tool room', 'v': 'tv room', 'w': 'workout/gym',
    'x': 'outdoor', 'y': 'balcony', 'z': 'other room', 'B': 'bar', 'C': 'classroom',
    'D': 'dining booth', 'S': 'spa/sauna', 'Z': 'junk', '-': 'no label',
}


def mp3d_to_habitat(p):
    """Matterport (+Z up) -> Habitat world (+Y up)."""
    p = np.asarray(p, dtype=float)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


@dataclass
class Region:
    index: int
    level: int
    label: str
    height: float
    bbox: np.ndarray            # xlo ylo zlo xhi yhi zhi
    floor_z: float = np.nan
    polygons: list = field(default_factory=list)   # list of (k, 2) arrays

    @property
    def name(self):
        return REGION_LABELS.get(self.label, 'unknown')


def read_house(path):
    """Parse regions with their floor polygons from a .house file."""
    regions, surface_region, surface_z, surface_vertices = {}, {}, {}, {}
    with open(path) as f:
        for line in f:
            c = line[:2]
            if c not in ('R ', 'S ', 'V '):
                continue
            t = line.split()
            if c == 'R ':
                regions[int(t[1])] = Region(index=int(t[1]), level=int(t[2]), label=t[5],
                                            height=float(t[15]),
                                            bbox=np.array(t[9:15], dtype=float))
            elif c == 'S ':
                surface_region[int(t[1])] = int(t[2])
                surface_z[int(t[1])] = float(t[7])
            else:
                surface_vertices.setdefault(int(t[2]), []).append([float(t[4]), float(t[5])])
    for s, r in surface_region.items():
        if r in regions and len(surface_vertices.get(s, [])) >= 3:
            regions[r].polygons.append(np.array(surface_vertices[s]))
            z = surface_z[s]
            regions[r].floor_z = z if np.isnan(regions[r].floor_z) else min(regions[r].floor_z, z)
    for r in regions.values():
        if np.isnan(r.floor_z):
            r.floor_z = float(r.bbox[2])
    return [regions[k] for k in sorted(regions)]


def read_objects(path):
    """Object id -> (region index, mpcat40 category name) from a .house file."""
    categories, objects = {}, {}
    with open(path) as f:
        for line in f:
            if line[:2] == 'C ':
                t = line.split()
                categories[int(t[1])] = t[5]
            elif line[:2] == 'O ':
                t = line.split()
                objects[int(t[1])] = (int(t[2]), int(t[3]))
    return {o: (r, categories.get(c, 'unknown')) for o, (r, c) in objects.items()}


def read_semantic_ply(path):
    """Vertices, vertex colours, triangles and per-face object ids (binary PLY)."""
    data = Path(path).read_bytes()
    end = data.index(b'end_header\n') + len(b'end_header\n')
    header = data[:end].decode('ascii').splitlines()
    counts, props, current = {}, {}, None
    for line in header:
        t = line.split()
        if t[0] == 'format' and t[1] != 'binary_little_endian':
            raise ValueError('Expected a binary little-endian PLY: ' + str(path))
        if t[0] == 'element':
            current = t[1]
            counts[current], props[current] = int(t[2]), []
        elif t[0] == 'property':
            props[current].append(t[1:])
    vtypes = {'float': '<f4', 'uchar': 'u1', 'int': '<i4', 'double': '<f8'}
    vdt = np.dtype([(p[-1], vtypes[p[0]]) for p in props['vertex']])
    v = np.frombuffer(data, dtype=vdt, count=counts['vertex'], offset=end)
    fprops = props['face']
    if fprops[0][:3] != ['list', 'uchar', 'int'] or fprops[1:] != [['int', 'object_id']]:
        raise ValueError('Unexpected face layout in ' + str(path))
    fdt = np.dtype([('n', 'u1'), ('i', '<i4', 3), ('object_id', '<i4')])
    f = np.frombuffer(data, dtype=fdt, count=counts['face'], offset=end + v.nbytes)
    if (f['n'] != 3).any():
        raise ValueError('Only triangle faces are supported: ' + str(path))
    xyz = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64)
    rgb = np.stack([v['red'], v['green'], v['blue']], 1) / 255.0 if 'red' in v.dtype.names else None
    return xyz, rgb, f['i'].astype(np.int64), f['object_id'].copy()


def append_to_semantic_ply(src, dst, xyz, rgb, faces, object_ids):
    """Write src's mesh plus extra triangles to dst, keeping src's exact binary layout.

    xyz (n, 3) in the source frame, rgb (n, 3) uint8, faces (m, 3) indexing the new
    vertices, object_ids (m,) existing object ids (they decide the semantic category).
    """
    data = Path(src).read_bytes()
    end = data.index(b'end_header\n') + len(b'end_header\n')
    header = data[:end].decode('ascii')
    lines = header.splitlines()
    counts = {l.split()[1]: int(l.split()[2]) for l in lines if l.startswith('element ')}
    vprops, current = [], None
    for l in lines:
        t = l.split()
        if t[0] == 'element':
            current = t[1]
        elif t[0] == 'property' and current == 'vertex':
            vprops.append(t[1:])
    vtypes = {'float': '<f4', 'uchar': 'u1', 'int': '<i4', 'double': '<f8'}
    vdt = np.dtype([(p[-1], vtypes[p[0]]) for p in vprops])
    if set(vdt.names) != {'x', 'y', 'z', 'red', 'green', 'blue'}:
        raise ValueError('Unexpected vertex layout in ' + str(src))
    fdt = np.dtype([('n', 'u1'), ('i', '<i4', 3), ('object_id', '<i4')])
    nv, nf = counts['vertex'], counts['face']
    vbytes = nv * vdt.itemsize
    new_v = np.zeros(len(xyz), dtype=vdt)
    for k, name in enumerate('xyz'):
        new_v[name] = xyz[:, k]
    for k, name in enumerate(('red', 'green', 'blue')):
        new_v[name] = rgb[:, k]
    new_f = np.zeros(len(faces), dtype=fdt)
    new_f['n'] = 3
    new_f['i'] = faces + nv
    new_f['object_id'] = object_ids
    header = header.replace(f'element vertex {nv}\n', f'element vertex {nv + len(xyz)}\n', 1)
    header = header.replace(f'element face {nf}\n', f'element face {nf + len(faces)}\n', 1)
    with open(dst, 'wb') as f:
        f.write(header.encode('ascii'))
        f.write(data[end:end + vbytes])
        f.write(new_v.tobytes())
        f.write(data[end + vbytes:end + vbytes + nf * fdt.itemsize])
        f.write(new_f.tobytes())


def _segments(polygons):
    segs = [np.stack([p, np.roll(p, -1, axis=0)], axis=1) for p in polygons]
    return np.concatenate(segs) if segs else np.zeros((0, 2, 2))


def signed_clearance(points, polygons):
    """Distance to the polygon boundary: positive inside, negative outside."""
    points = np.atleast_2d(points)
    segs = _segments(polygons)
    a, b = segs[:, 0], segs[:, 1]
    ab = b - a
    t = np.clip(((points[:, None] - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    d = np.linalg.norm(points[:, None] - (a + t[..., None] * ab), axis=-1).min(axis=1)
    inside = np.zeros(len(points), bool)
    for p in polygons:
        inside |= PolyPath(p).contains_points(points)
    return np.where(inside, d, -d)


class ClearanceGrid:
    """Raster of signed_clearance for fast lookups along many candidate lines."""

    def __init__(self, polygons, resolution=0.05, pad=1.0):
        allp = np.concatenate(polygons)
        self.lo = allp.min(0) - pad
        self.res = resolution
        n = np.ceil((allp.max(0) + pad - self.lo) / resolution).astype(int) + 1
        gx, gy = np.meshgrid(self.lo[0] + np.arange(n[0]) * resolution,
                             self.lo[1] + np.arange(n[1]) * resolution, indexing='ij')
        pts = np.stack([gx.ravel(), gy.ravel()], 1)
        vals = np.concatenate([signed_clearance(pts[i:i + 20000], polygons)
                               for i in range(0, len(pts), 20000)])
        self.values = vals.reshape(n)
        self.points = pts.reshape(n[0], n[1], 2)

    def lookup(self, xy):
        """Nearest-cell value; cells outside the raster count as far outside."""
        ij = np.rint((np.asarray(xy) - self.lo) / self.res).astype(int)
        ok = ((ij >= 0) & (ij < self.values.shape)).all(-1)
        out = np.full(ij.shape[:-1], -np.inf)
        out[ok] = self.values[ij[ok][:, 0], ij[ok][:, 1]]
        return out


def fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


class SceneMesh:
    """Whole-scene triangle mesh with ray casting, colours and face categories.

    Give a _semantic.ply (preferred) or a .glb. With `objects` from read_objects,
    `face_category` holds the mpcat40 name of every face.
    """

    def __init__(self, path, objects=None):
        path = Path(path)
        self.vertex_colors = self.face_object = None
        if path.suffix == '.ply':
            xyz, self.vertex_colors, faces, self.face_object = read_semantic_ply(path)
        else:
            scene = trimesh.load(str(path), force='scene')
            parts = [(trimesh.transform_points(scene.geometry[n].vertices, T), scene.geometry[n].faces)
                     for T, n in (scene.graph[node] for node in scene.graph.nodes_geometry)]
            offsets = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
            xyz = np.concatenate([v for v, _ in parts])
            faces = np.concatenate([f + o for (_, f), o in zip(parts, offsets)])
        self.mesh = trimesh.Trimesh(xyz, faces, process=False)
        self.face_category = None
        if objects is not None and self.face_object is not None:
            names = np.array(sorted({c for _, c in objects.values()} | {'unknown'}))
            lut = {o: int(np.searchsorted(names, c)) for o, (_, c) in objects.items()}
            ids = np.array([lut.get(o, int(np.searchsorted(names, 'unknown')))
                            for o in range(self.face_object.max() + 1)])
            self.category_names = names
            self.face_category_id = ids[np.maximum(self.face_object, 0)]
            self.face_category = names[self.face_category_id]

    def first_hit(self, origins, directions):
        """Distance to the first surface along each ray (inf if none) and triangle id."""
        origins = np.asarray(origins, float).reshape(-1, 3)
        directions = np.asarray(directions, float).reshape(-1, 3)
        directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
        dist = np.full(len(origins), np.inf)
        tri = np.full(len(origins), -1)
        if len(origins):
            idx_tri, idx_ray, loc = self.mesh.ray.intersects_id(
                origins, directions, multiple_hits=False, return_locations=True)
            dist[idx_ray] = np.linalg.norm(loc - origins[idx_ray], axis=1)
            tri[idx_ray] = idx_tri
        return dist, tri

    def colors(self, points, tri, directions=None):
        """RGB (0-1) at hit points: vertex colour if available, shaded by view angle."""
        rgb = np.ones((len(tri), 3))
        hit = tri >= 0
        if not hit.any():
            return rgb
        if self.vertex_colors is not None:
            faces = self.mesh.faces[tri[hit]]
            bary = trimesh.triangles.points_to_barycentric(self.mesh.vertices[faces], points[hit])
            col = (self.vertex_colors[faces] * np.clip(bary, 0, 1)[..., None]).sum(1)
        else:
            col = np.full((hit.sum(), 3), 0.8)
        if directions is not None:
            n = self.mesh.face_normals[tri[hit]]
            col *= (0.55 + 0.45 * np.abs((n * directions[hit]).sum(1)))[:, None]
        rgb[hit] = col
        return rgb


def scene_files(root, scene):
    """(.house, mesh) paths; the mesh is the _semantic.ply when present, else the .glb."""
    d = Path(root) / scene
    ply = d / f'{scene}_semantic.ply'
    return d / f'{scene}.house', ply if ply.exists() else d / f'{scene}.glb'
