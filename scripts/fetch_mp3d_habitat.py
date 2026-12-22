#!/usr/bin/env python3
"""Download the Matterport3D Habitat archive (mp3d_habitat.zip, about 16 GB).

Use only with an approved Matterport3D Terms of Use agreement; pass
--accept-tos to confirm. This replaces the official Python 2 download script,
which after the Habitat archive asks to continue with the full 1.3 TB release.

Modes:
  full (default)  resumable download of the whole zip, then extraction
  --remote        read only the requested members over HTTP range requests,
                  without downloading the archive (handy for a few test scenes)

Also downloads the Habitat scene-dataset config and the SoundSpaces 2.0
acoustic material config next to the scenes.
"""
import argparse
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = 'https://kaldir.vc.cit.tum.de/matterport/v1/tasks/mp3d_habitat.zip'
EXTRA = {
    'mp3d.scene_dataset_config.json':
        'http://dl.fbaipublicfiles.com/habitat/mp3d/config_v1/mp3d.scene_dataset_config.json',
    'mp3d_material_config.json':
        'https://raw.githubusercontent.com/facebookresearch/rlr-audio-propagation/main/'
        'RLRAudioPropagationPkg/data/mp3d_material_config.json',
}
SUFFIXES = ('.house', '_semantic.ply', '.glb', '.navmesh')
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file using HTTP range requests."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        head = urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60)
        self.size = int(head.headers['Content-Length'])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{self.pos + n - 1}'})
        data = urllib.request.urlopen(req, timeout=300).read()
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def download(url, target, expected=None):
    """Resumable download; an existing partial file is continued."""
    part = target.with_name(target.name + '.part')
    if target.exists() and (expected is None or target.stat().st_size == expected):
        print(f'Already downloaded: {target}')
        return
    done = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={'Range': f'bytes={done}-'} if done else {})
    with urllib.request.urlopen(req, timeout=300) as r, open(part, 'ab' if done else 'wb') as f:
        if done and r.status != 206:
            raise RuntimeError('Server ignored the resume request; delete ' + str(part))
        total = expected or done + int(r.headers.get('Content-Length', 0))
        last = -1
        while chunk := r.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
            pct = int(100 * done / total) if total else 0
            if pct != last:
                print(f'\r{target.name}: {done / 1e9:.2f}/{total / 1e9:.2f} GB ({pct}%)', end='', flush=True)
                last = pct
    print()
    if expected is not None and part.stat().st_size != expected:
        raise RuntimeError(f'Size mismatch for {part}; run again to resume')
    part.rename(target)


def wanted(name, scenes, suffixes):
    parts = name.split('/')
    if len(parts) != 3 or not parts[2]:
        return False
    return (scenes is None or parts[1] in scenes) and parts[2].endswith(tuple(suffixes))


def extract(zf, out, scenes, suffixes):
    members = [i for i in zf.infolist() if wanted(i.filename, scenes, suffixes)]
    if scenes:
        found = {i.filename.split('/')[1] for i in members}
        missing = sorted(set(scenes) - found)
        if missing:
            sys.exit('Scenes not in the archive: ' + ', '.join(missing))
    total = sum(i.file_size for i in members)
    print(f'Extracting {len(members)} files ({total / 1e9:.2f} GB) to {out}')
    for i in members:
        target = out / i.filename
        if target.exists() and target.stat().st_size == i.file_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + '.part')
        with zf.open(i) as src, open(tmp, 'wb') as dst:
            shutil.copyfileobj(src, dst, 1 << 22)
        tmp.rename(target)
        print(f'  {i.filename} ({i.file_size / 1e6:.0f} MB)', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=WORKSPACE_ROOT / 'datasets/mp3d-habitat',
                    help='Scenes end up in <out>/mp3d/<scene>/')
    ap.add_argument('--accept-tos', action='store_true',
                    help='Confirm that you have an approved Matterport3D Terms of Use agreement')
    ap.add_argument('--remote', action='store_true',
                    help='Fetch members by HTTP range requests instead of downloading the zip')
    ap.add_argument('--scenes', nargs='+', help='Scene ids to extract; default: all 90')
    ap.add_argument('--suffixes', nargs='+', default=list(SUFFIXES),
                    help='File types to extract (default: all four)')
    ap.add_argument('--keep-zip', action='store_true', help='Keep the zip after extracting')
    ap.add_argument('--list', action='store_true', help='Only list scene ids in the archive')
    args = ap.parse_args()
    if not args.accept_tos:
        ap.error('Pass --accept-tos to confirm your Matterport3D Terms of Use agreement '
                 '(http://kaldir.vc.cit.tum.de/matterport/MP_TOS.pdf).')
    args.out.mkdir(parents=True, exist_ok=True)
    for name, url in EXTRA.items():
        download(url, args.out / 'mp3d' / name if name.startswith('mp3d.') else args.out / name)

    if args.remote or args.list:
        zf = zipfile.ZipFile(io.BufferedReader(HttpRangeFile(URL), buffer_size=1 << 22))
    else:
        size = HttpRangeFile(URL).size
        zip_path = args.out / 'mp3d_habitat.zip'
        download(URL, zip_path, expected=size)
        zf = zipfile.ZipFile(zip_path)
    if args.list:
        print('\n'.join(sorted({i.filename.split('/')[1] for i in zf.infolist()
                                if i.filename.count('/') == 2 and i.filename.split('/')[1]})))
        return
    extract(zf, args.out, set(args.scenes) if args.scenes else None, args.suffixes)
    zf.close()
    if not (args.remote or args.keep_zip):
        (args.out / 'mp3d_habitat.zip').unlink()
        print('Removed the zip after extraction (use --keep-zip to keep it).')


if __name__ == '__main__':
    main()
