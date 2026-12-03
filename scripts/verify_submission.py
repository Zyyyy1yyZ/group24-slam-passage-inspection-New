#!/usr/bin/env python3
"""Verify the packaged submission's immutable file inventory; no ROS required."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / 'files.sha256.json').read_text())
bad = []
for relative, expected in manifest['files'].items():
    path = ROOT / relative
    if not path.is_file():
        bad.append(relative + ': missing')
    elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        bad.append(relative + ': checksum differs')
if bad:
    raise SystemExit(chr(10).join(bad))
print('Verified', len(manifest['files']), 'packaged files.')
