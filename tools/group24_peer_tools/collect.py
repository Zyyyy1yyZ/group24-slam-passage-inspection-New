#!/usr/bin/env python3
import argparse
from datetime import datetime
from pathlib import Path
import zipfile

ap = argparse.ArgumentParser()
ap.add_argument('root', type=Path)
ap.add_argument('scene', choices=['A', 'B', 'C'])
a = ap.parse_args()
base = Path.home() / 'group24_peer_trials'
exports = base / 'exports'
exports.mkdir(parents=True, exist_ok=True)
out = exports / ('peer_v53_' + a.scene + '_reproduction_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.zip')
files = [a.root / 'provenance.json']
for folder in [a.root / 'logs', a.root / 'kit' / 'results', a.root / 'kit' / 'config']:
    if folder.exists():
        files.extend(p for p in sorted(folder.rglob('*')) if p.is_file())
with zipfile.ZipFile(out, 'x', zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, str(Path(a.root.name) / p.relative_to(a.root)))
print('RESULTS_ZIP:', out)
