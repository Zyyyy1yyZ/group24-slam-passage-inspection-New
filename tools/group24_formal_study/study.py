"""Pure filesystem bookkeeping for a prespecified, resumable 30-trial study."""
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile
from zoneinfo import ZoneInfo


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='microseconds')


def write(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def schedule():
    rows = []
    for scene in 'ABC':
        for repetition in range(1, 6):
            order = ('single', 'selective') if repetition % 2 else ('selective', 'single')
            for strategy in order:
                rows.append({'id': f'F{len(rows)+1:02d}', 'scene': scene,
                             'strategy': strategy, 'repetition': repetition})
    return rows


def initialize(peer_root, base):
    peer_root, base = Path(peer_root).resolve(), Path(base).resolve()
    base.mkdir(parents=True, exist_ok=True)
    pointer = base / 'active_campaign.txt'
    if pointer.exists():
        campaign = Path(pointer.read_text().strip())
        manifest = read(campaign / 'manifest.json')
        if manifest['peer_root'] != str(peer_root):
            raise RuntimeError('Active peer installation differs from the frozen campaign')
        verify(campaign)
        return campaign
    original = read(peer_root / 'provenance.json')
    hashes = original['kit_files_sha256']
    for rel, digest in hashes.items():
        if sha(peer_root / 'kit' / rel) != digest:
            raise RuntimeError('Peer source differs from installed archive: ' + rel)
    name = 'formal_v53_' + datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
    campaign = base / name
    (campaign / 'kit').mkdir(parents=True)
    (campaign / 'attempts').mkdir()
    for rel in hashes:
        dest = campaign / 'kit' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(peer_root / 'kit' / rel, dest)
    write(campaign / 'manifest.json', {
        'created': now(), 'peer_root': str(peer_root),
        'peer_archive_sha256': original['peer_archive_sha256'],
        'kit_files_sha256': hashes, 'schedule': schedule(),
        'baseline': 'One pose, median of three LiDAR scans, width >= 0.51m is SAFE; common extraction/localisation retained.',
        'baseline_timing_note': 'Original single code also computes a counterfactual selective verdict for logging; elapsed time includes that shared computation.',
        'selective': 'Unchanged peer selective map/LiDAR policy; up to three poses; flagged views excluded.',
        'fresh_scene_each_attempt': True, 'skip_explore': False,
        'prespecified_test_timeout_wall_s': 1800,
        'ground_truth': 'Peer Gazebo recorder; initial world-to-SLAM alignment; metrics limited to the test-process interval.',
        'order': 'Blocked by scene; alternating which strategy goes first in each repetition pair.',
        'noise_seed': 'No explicit Gazebo seed is set; do not claim independently randomized seeds.',
        'initial_checkpoints': 'One after readiness, one after GT recorder startup; no extra pretrial spin.',
        'known_offline_tests': '48 pass, 3 older Member3 0.56m fixture expectations disagree with v5.3. No assertions/models changed.',
        'failure_policy': 'Before test subprocess starts: retain as prestart failure, retry same slot. After it starts: retain failure/interruption and consume slot.',
        'development_data_included_as_formal_trials': False,
    })
    pointer.write_text(str(campaign) + '\n')
    return campaign


def verify(campaign):
    manifest = read(campaign / 'manifest.json')
    for rel, digest in manifest['kit_files_sha256'].items():
        if sha(campaign / 'kit' / rel) != digest:
            raise RuntimeError('Frozen study file changed: ' + rel)


def allocate(campaign):
    verify(campaign)
    manifest = read(campaign / 'manifest.json')
    consumed = set()
    for f in sorted((campaign / 'attempts').glob('*/attempt.json')):
        d = read(f)
        if d['state'] == 'RUNNING':
            # Caller holds the exclusive campaign lock. A previous live runner
            # cannot coexist here; unfinished work is retained after a restart.
            d['state'] = 'INTERRUPTED_AFTER_START' if d.get('test_started') else 'INTERRUPTED_BEFORE_START'
            d['finished'] = now()
            write(f, d)
        if d.get('test_started'):
            consumed.add(d['trial']['id'])
    trial = next((r for r in manifest['schedule'] if r['id'] not in consumed), None)
    if trial is None:
        return None
    number = sum(1 for f in (campaign / 'attempts').glob('*/attempt.json')
                 if read(f)['trial']['id'] == trial['id']) + 1
    attempt = campaign / 'attempts' / f"{trial['id']}_attempt_{number:02d}"
    attempt.mkdir()
    from startup import REVISION
    write(attempt / 'attempt.json', {'trial': trial, 'attempt': number,
          'created': now(), 'state': 'RUNNING', 'test_started': False,
          'runner_revision':REVISION,
          'runner_source_sha256':{p.name:sha(p) for p in Path(__file__).resolve().parent.glob('*.py')},
          'runner_pid':os.getpid(),
          'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip()
                    if Path('/proc/sys/kernel/random/boot_id').exists() else None})
    return attempt


def mark(attempt, **fields):
    data = read(attempt / 'attempt.json')
    data.update(fields)
    write(attempt / 'attempt.json', data)
    return data


def run_metrics(summary):
    target = [r for r in summary['rows'] if r['true_passage']]
    goals = summary['meta'].get('exploration', [])
    errors = [abs(float(r['width_error_m'])) for r in target if r.get('width_error_m') not in (None,'')]
    return {'target_found': len(target), 'target_missed': len(summary['missed']),
            'correct': sum(r['result'] == 'correct' for r in target),
            'false_safe': sum(r['result'] == 'WRONG' and r['decision'] == 'CONFIRMED_SAFE' for r in target),
            'false_unsafe': sum(r['result'] == 'WRONG' and r['decision'] == 'CONFIRMED_UNSAFE' for r in target),
            'unresolved_targets': sum(r['result'] == 'unresolved' for r in target),
            'extra_candidates': len(summary['rows'])-len(target),
            'target_observation_poses': sum(r['views'] for r in target),
            'target_extra_observation_poses': sum(max(0, r['views']-1) for r in target),
            'all_candidate_observation_poses':sum(r['views'] for r in summary['rows']),
            'all_candidate_extra_observation_poses':sum(max(0,r['views']-1) for r in summary['rows']),
            'all_candidate_inspection_wall_s':sum(float(r.get('seconds',0)) for r in summary['rows']),
            'lidar_target_width_mae_m':sum(errors)/len(errors) if errors else None,
            'goals_reached': sum(bool(g['ok']) for g in goals), 'goals_total': len(goals),
            'returned_home': summary['meta'].get('returned_home'),
            'program_wall_time_s': summary['meta'].get('wall_time_s')}


def export(campaign, attempt, exports, all_results=False):
    exports = Path(exports)
    exports.mkdir(parents=True, exist_ok=True)
    data = read(attempt / 'attempt.json')
    # Every attempt stays in the ledger, including prestart and in-trial failures.
    ledger = []
    for f in sorted((campaign / 'attempts').glob('*/attempt.json')):
        d = read(f)
        row = {**d['trial'], 'attempt': d['attempt'], 'state': d['state'],
               'test_started': d['test_started'], 'created': d['created']}
        row.update(d.get('metrics', {}))
        row.update(d.get('gt_metrics', {}))
        ledger.append(row)
    keys = list(dict.fromkeys(k for row in ledger for k in row))
    with (campaign / 'all_attempts.csv').open('w', newline='', encoding='utf-8-sig') as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader(); writer.writerows(ledger)
    name = f"formal_{data['trial']['id']}_{data['trial']['scene']}_{data['trial']['strategy']}_" + datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f') + '.zip'
    path = exports / name
    files = [campaign / 'manifest.json', campaign / 'all_attempts.csv']
    selected = {attempt}
    for f in (campaign / 'attempts').glob('*/attempt.json'):
        prior = read(f)
        if all_results or prior['state'] not in ('RUNNING','COMPLETED'):
            selected.add(f.parent)
    for trial_folder in selected:
        files += [p for p in trial_folder.rglob('*') if p.is_file()]
        for rel in read(trial_folder/'attempt.json').get('result_dirs', []):
            folder = (campaign / rel).resolve()
            if not folder.is_relative_to(campaign.resolve()):
                raise RuntimeError('Result directory outside campaign')
            files += [p for p in folder.rglob('*') if p.is_file()]
    for folder in ('config', 'worlds', 'waypoints'):
        files += [p for p in (campaign / 'kit' / folder).rglob('*') if p.is_file()]
    files += [campaign / 'kit' / n for n in ('full_test.py', 'inspect_core.py', 'gt_record.py')]
    files += list((campaign/'kit/member3').glob('*.py'))
    files += list((campaign/'kit/group24_markov_loc/markov_loc').glob('*.py'))
    for folder in ('config','launch'):
        files += [p for p in (campaign/'kit/group24_markov_loc'/folder).glob('*') if p.is_file()]
    with zipfile.ZipFile(path, 'x', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):
            z.write(p, Path(campaign.name) / p.relative_to(campaign))
        for p in Path(__file__).resolve().parent.iterdir():
            if p.is_file() and (p.suffix in ('.py', '.sh', '.txt', '.json') or p.name in ('legacy_runner_v1.zip','legacy_runner_v2.zip')):
                z.write(p, Path('formal_tool') / p.name)
    return path
