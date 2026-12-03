#!/usr/bin/env python3
"""Unpack an unchanged peer kit into a fresh workspace, never the existing ws."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from datetime import datetime
import zipfile

HERE = Path(__file__).resolve().parent
source = HERE / 'peer_original.zip'
expected = json.loads((HERE / 'source.json').read_text())['sha256']
if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
    raise SystemExit('Source archive checksum failed; nothing installed.')
ap = argparse.ArgumentParser()
ap.add_argument('--destination-base', type=Path, default=Path.home() / 'group24_peer_trials')
args = ap.parse_args()
base = args.destination_base.expanduser().resolve()
base.mkdir(parents=True, exist_ok=True)
root = base / ('v53_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
kit = root / 'kit'
kit.mkdir(parents=True)
with zipfile.ZipFile(source) as z:
    if z.testzip() is not None:
        raise SystemExit('Bad archive')
    for item in z.infolist():
        dest = (kit / item.filename).resolve()
        if not dest.is_relative_to(kit.resolve()):
            raise SystemExit('Unsafe archive path')
        if (item.external_attr >> 16) & 0o170000 == 0o120000:
            raise SystemExit('Archive symlinks are not supported')
    z.extractall(kit)
if not (kit / 'full_test.py').is_file():
    raise SystemExit('Unexpected archive layout')
ws = root / 'ws'
(ws / 'src').mkdir(parents=True)
shutil.copytree(kit / 'group24_markov_loc', ws / 'src' / 'group24_markov_loc')
(root / 'logs').mkdir()
(root / 'provenance.json').write_text(json.dumps({
    'kind': 'development reproduction, not a formal repeated experiment',
    'peer_archive_sha256': expected,
    'peer_algorithms_and_nav2_configs_modified': False,
    'original_workspace_modified': False,
    'root': str(root),
    'kit_files_sha256': {str(p.relative_to(kit)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(kit.rglob('*')) if p.is_file()},
}, indent=2) + '\n')
print(root)
