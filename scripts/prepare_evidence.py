#!/usr/bin/env python3
"""Extract the supplied cumulative campaign into local data/; starts no ROS nodes."""
from pathlib import Path, PurePosixPath
import hashlib
import io
import stat
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'archives/Group24_Team_Handoff_20261128.zip'
EXPECTED = 'a0a55b7373b76e1eb7b59c55b2b1f664651c94d9d3f7104f69e76229dfbdb9d7'
if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != EXPECTED:
    raise SystemExit('Original handoff checksum differs; nothing extracted.')
with zipfile.ZipFile(ARCHIVE) as outer:
    names = [n for n in outer.namelist() if n.endswith(
        '/02_formal_evidence/raw/formal_F30_C_selective_20261128_180653_535048.zip')]
    if len(names) != 1:
        raise SystemExit('Expected one cumulative formal export.')
    raw = outer.read(names[0])
target = ROOT / 'data'
with zipfile.ZipFile(io.BytesIO(raw)) as inner:
    files = [item for item in inner.infolist() if not item.is_dir()]
    pending = []
    for item in files:
        path = PurePosixPath(item.filename)
        if path.is_absolute() or '..' in path.parts or chr(92) in item.filename:
            raise SystemExit('Unsafe evidence archive path.')
        if stat.S_ISLNK(item.external_attr >> 16):
            raise SystemExit('Evidence archive symlinks are not supported.')
        dest = target.joinpath(*path.parts)
        if not dest.resolve().is_relative_to(target.resolve()):
            raise SystemExit('Evidence path escapes data directory.')
        content = inner.read(item)
        if dest.exists():
            if not dest.is_file() or dest.read_bytes() != content:
                raise SystemExit(f'Refusing to overwrite different local data: {dest}')
        else:
            pending.append((dest, content))
    for dest, content in pending:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
print('Evidence ready:', target / 'formal_v53_20261128_125652_173143')
print('Retained files:', len(files), '(30 completed trials plus startup-failure records)')
