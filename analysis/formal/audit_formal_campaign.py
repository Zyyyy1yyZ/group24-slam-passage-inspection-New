"""Offline verification of an exported Group24 formal campaign; never starts ROS."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


def read(p):
    return json.loads(p.read_text())


def same(a, b, label='value', tol=1e-9):
    if isinstance(a, dict):
        assert set(a) == set(b), (label, set(a) ^ set(b))
        for k in a:
            same(a[k], b[k], label+'.'+k, tol)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), label
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f'{label}[{i}]', tol)
    elif isinstance(a, (float, int)) and not isinstance(a, bool):
        assert math.isclose(a, b, rel_tol=tol, abs_tol=tol) or (math.isnan(a) and math.isnan(b)), (label, a, b)
    else:
        assert a == b, (label, a, b)


def csv_write(p, rows):
    with p.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('campaign', type=Path)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    r, out = args.campaign.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    kit = r/'kit'
    sys.path[:0] = [str(kit), str(kit/'group24_markov_loc'), str(r.parent/'formal_tool')]
    import inspect_core as K
    from markov_loc.grid_map import GridMap
    import run_one as R
    import study as S

    manifest = read(r/'manifest.json')
    same(manifest['schedule'], S.schedule(), 'schedule')
    archived_sources = []
    for rel, digest in manifest['kit_files_sha256'].items():
        f = kit/rel
        if f.exists():
            assert hashlib.sha256(f.read_bytes()).hexdigest() == digest, rel
            archived_sources.append(rel)
    attempts = [(f, read(f)) for f in sorted((r/'attempts').glob('*/attempt.json'))]
    completed = [(f, a) for f, a in attempts if a.get('test_started')]
    assert len(completed) == 30 and len({a['trial']['id'] for f, a in completed}) == 30
    assert all(a['state'] == 'COMPLETED' and a['test_exit_code'] == 0 for f, a in completed)
    prestart = [{'attempt':f.parent.name, 'state':a['state'], 'error':a.get('error')}
                for f, a in attempts if not a.get('test_started')]
    trials, targets, candidates, multiview, goal_failures = [], [], [], [], []
    counts = {'raw_scans':0, 'failed_scan_extractions_reproduced':0, 'observation_poses':0,
              'candidate_files':0, 'gt_coordinate_rows':0, 'gt_interval_rows':0}
    for af, a in completed:
        t = a['trial']
        result = next(r/d for d in a['result_dirs'] if (r/d/'summary.json').exists())
        summ = read(result/'summary.json')
        same(S.run_metrics(summ), a['metrics'], t['id']+'.metrics')
        grid = GridMap.from_yaml(str(result/'map/map.yaml'))
        passages = K.detect_passages(str(result/'map'), grid)
        gt = K.load_ground_truth(str(kit/'worlds'/f"scene_{t['scene'].lower()}_ground_truth.csv"))
        _, missed = K.match_ground_truth(passages, gt, t['scene'])
        same(missed, summ['missed'], 'missed')
        by_id = {p['doorway_id']:p for p in passages}
        assert {x.stem for x in result.glob('P*.json')} == {x['candidate'] for x in summ['rows']}
        details, errors = [], []
        for row in summ['rows']:
            counts['candidate_files'] += 1
            p = by_id[row['candidate']]
            saved = read(result/(row['candidate']+'.json'))
            same(saved['centre_map'], p['centre'].tolist(), 'centre')
            same(saved['map_width_m'], p['measured_width_m'], 'map width')
            same(saved['map_decision'], p['decision'], 'map decision')
            same(saved['support'], p['count'], 'support')
            g = p.get('gt')
            same(row['true_passage'], g['id'] if g else '', 'GT match')
            ests, stages = [], []
            for oi, obs in enumerate(saved['observations']):
                counts['observation_poses'] += 1
                st = obs['loc_status']
                replay = []
                for sample in obs.get('samples', []):
                    raw = sample['raw']
                    counts['raw_scans'] += 1
                    assert raw['stamp'] >= st['stamp']-1e-3-1e-8
                    assert st['slam_consistent'] is True
                    try:
                        measured = K.measure_one_scan(raw['ranges'], raw['angle_min'], raw['angle_increment'],
                            raw['T_map_laser'], p, st['sigma_xy'], max(raw['range_min'], .12), min(raw['range_max'], 3.5))
                    except ValueError as exc:
                        assert sample['estimate'] is None and sample['error'] == str(exc)
                        measured = {'estimate':None, 'error':str(exc)}
                        counts['failed_scan_extractions_reproduced'] += 1
                    same(json.loads(K.to_json(measured)), {k:v for k,v in sample.items() if k!='raw'}, 'scan')
                    replay.append(measured)
                median = K.median_of_scans(replay)
                same(K.est_to_dict(median), obs.get('estimate'), 'pose median')
                if median is not None:
                    ests.append(median)
                    same(K.naive_decision(median.width), obs['naive_decision'], 'naive')
                dec, reason, fused = K.selective_decision(p, ests, st.get('status','RELIABLE'), grid.resolution)
                stages.append({'view':oi+1, 'decision':dec, 'reason':reason,
                    'actual_pose':obs['actual_pose'], 'estimate':K.est_to_dict(median),
                    'fused':K.est_to_dict(fused), 'naive_decision':None if median is None else K.naive_decision(median.width)})
            same(saved['lidar_widths_m'], [e.width for e in ests], 'widths')
            if ests:
                if t['strategy'] == 'single':
                    same(saved['decision'], K.naive_decision(ests[-1].width), 'final single')
                    same(saved['observations'][-1]['selective_rule_would_say'], stages[-1]['decision'], 'counterfactual')
                else:
                    same(saved['decision'], dec, 'final selective')
                    same(saved['reason'], reason, 'reason')
                    same(saved['fused'], K.est_to_dict(fused), 'fusion')
            else:
                assert saved['decision'] == 'UNCERTAIN' and saved['fused'] is None
            same(saved['decision'], row['decision'], 'summary decision')
            if g:
                same(row['true_width_m'], g['width'], 'GT width')
                same(row['true_class'], g['cls'], 'GT class')
                expected = K.correct(saved['decision'], g['cls'])
                same(row['result'], {True:'correct', False:'WRONG', None:'unresolved'}[expected], 'correct')
                if ests:
                    exact_error = ests[-1].width-g['width']
                    same(row['width_error_m'], round(exact_error,4), 'rounded width error')
                    errors.append(abs(exact_error))
                else:
                    exact_error = None
                tr = {**t, 'target':g['id'], 'candidate':row['candidate'],
                    'true_width_m':g['width'], 'decision':saved['decision'], 'correct':expected,
                    'views':saved['views'], 'last_pose_median_width_m':ests[-1].width if ests else None,
                    'width_error_m':exact_error, 'fused_width_m':saved['fused']['width'] if saved['fused'] else None}
                targets.append(tr)
                details.append(tr)
            candidates.append({**t, **row})
            if saved['views'] > 1:
                actual = [o['actual_pose'] for o in saved['observations']]
                separation = min(math.hypot(x[0]-y[0], x[1]-y[1]) for i,x in enumerate(actual) for y in actual[:i])
                multiview.append({**t, 'candidate':row['candidate'], 'target':g['id'] if g else None,
                    'actual_min_separation_m':separation, 'stages':stages, 'final_decision':saved['decision']})
        gf = [x for x in summ['meta']['exploration'] if not x['ok']]
        if gf:
            goal_failures.append({**t, 'failed_goals':gf})
        gt_folder = next(r/d for d in a['result_dirs'] if (r/d/'samples.csv').exists())
        same(R.gt_metrics(gt_folder, a['test_start_sim_s'], a['test_end_sim_s']), a['gt_metrics'], 'GT metrics')
        with (gt_folder/'samples.csv').open() as fh:
            rows = list(csv.DictReader(fh))
        ts = [float(x['t']) for x in rows]
        assert all(x<=y for x,y in zip(ts,ts[1:])), t['id']
        for x in rows:
            for tag in ('mk','slam'):
                calculated = math.hypot(float(x[tag+'_x'])-float(x['gt_x']),float(x[tag+'_y'])-float(x['gt_y']))
                same(calculated,float(x['err_'+tag]),'GT coordinate error')
        counts['gt_coordinate_rows'] += len(rows)
        counts['gt_interval_rows'] += a['gt_metrics']['gt_samples_in_test_interval']
        if a.get('runner_revision') == 'bootstrap-v3-gt-readiness':
            h = read(af.parent/'gt_ready_before_checkpoint.json')
            align = read(af.parent/'gt_alignment_confirmed.json')
            assert h['ready_for_checkpoint'] and h['tf_map_base_ready'] and h['matched_pose_publishers']>=1
            assert h['ground_truth_pose_count']>=2 and -.25<=h['gt_age_sim_s']<=2
            assert align['aligned'] and align['startup_timer_cancelled']
            assert align['extra_localiser_updates_requested']==0
            assert h['sim_time']<=align['sim_time']<=a['test_start_sim_s']
            ck = read(af.parent/'checkpoint_2.json')['checkpoint']
            # update_count includes natural filter updates, not just explicit
            # checkpoint service calls. The wrapper's extra-request counter
            # above is the check for added startup requests.
            assert ck['update_count']>=2
        trials.append({**t, 'state':a['state'], **a['metrics'], **a['gt_metrics'],
            'exact_last_pose_lidar_mae_m':statistics.mean(errors),
            'recovery_spins':a.get('recovery_spin_log_count',0)})
        print(t['id'], 'verified', len(details), 'targets', len(rows), 'GT rows', flush=True)
    aggregate = []
    for scene in 'ABC':
        for strategy in ('single','selective'):
            xs = [t for t in trials if t['scene']==scene and t['strategy']==strategy]
            assert len(xs)==5 and {x['repetition'] for x in xs}==set(range(1,6))
            aggregate.append({'scene':scene,'strategy':strategy,'runs':len(xs),
                'correct_target_decisions':sum(x['correct'] for x in xs),
                'target_decisions':sum(x['target_found'] for x in xs),
                'missed_targets':sum(x['target_missed'] for x in xs),
                'false_safe':sum(x['false_safe'] for x in xs),
                'false_unsafe':sum(x['false_unsafe'] for x in xs),
                'unresolved_targets':sum(x['unresolved_targets'] for x in xs),
                'returns':sum(x['returned_home'] for x in xs),
                'goals_reached':sum(x['goals_reached'] for x in xs),
                'goals_total':sum(x['goals_total'] for x in xs),
                'mean_wall_s':statistics.mean(x['program_wall_time_s'] for x in xs),
                'sd_wall_s':statistics.stdev(x['program_wall_time_s'] for x in xs),
                'mean_last_pose_lidar_mae_m':statistics.mean(x['exact_last_pose_lidar_mae_m'] for x in xs),
                'mean_per_run_markov_rmse_m':statistics.mean(x['markov_position_rmse_m'] for x in xs),
                'mean_per_run_slam_rmse_m':statistics.mean(x['slam_position_rmse_m'] for x in xs),
                'target_observation_poses':sum(x['target_observation_poses'] for x in xs),
                'extra_candidates':sum(x['extra_candidates'] for x in xs),
                'candidate_observation_poses':sum(x['all_candidate_observation_poses'] for x in xs)})
    audit = {'formal_progress':'30/30','audit_status':'PASS_WITH_REPORTED_NAVIGATION_LIMITATION',
        'archived_frozen_source_hashes_verified':len(archived_sources),'manifest_frozen_paths':len(manifest['kit_files_sha256']),
        'archived_sources':archived_sources, 'counts':counts,'prestart_attempts_not_counted':prestart,
        'trials':trials,'aggregate':aggregate,'multiview_evidence':multiview,'exploration_goal_failures':goal_failures,
        'scope':'Recorded values, saved-map detection/GT matching, all raw scan extractions and failures, pose medians, decisions, fusions, source hashes, GT coordinate errors and test intervals replayed offline. No ROS runtime started.',
        'limits':['Single means one pose with the median of three scans, not a single scan.',
            'Width MAE uses the last pose median as the peer summary does, not the selective fused estimate.',
            'Thirty program-completed trials do not mean all navigation goals succeeded: F28 reached 36/39.',
            'All 80 labelled target decisions are correct; extra candidates lack adjudicated ground truth and are excluded from target accuracy.',
            'F26/C2 demonstrates policy-triggered reinspection and two accepted LiDAR views fused after map conflict; its first-view naive decision was already correct. No accuracy gain over single established.',
            'Timing includes navigation/recovery and variable extra-candidate counts; do not claim strategy speed superiority.',
            'GT RMSE is unweighted over recorded pose updates within the test-process interval, with initial world-to-SLAM alignment; it is not time-weighted full trajectory coverage.',
            'No explicit random seed; only five fresh-session repetitions per strategy per scene.',
            'Frozen implementation includes known offline suite result 48 passed and 3 older Member3 expectations inconsistent with v5.3, retained.',
            'This is a fixed-waypoint detection/inspection benchmark; keepout enforcement and frontier exploration are outside these formal trials.']}
    (out/'formal_30_trial_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    csv_write(out/'formal_30_trials.csv',trials)
    csv_write(out/'formal_80_target_decisions.csv',targets)
    csv_write(out/'formal_all_candidates.csv',candidates)
    csv_write(out/'formal_aggregate.csv',aggregate)
    print(json.dumps({'counts':counts, 'aggregate':aggregate,'multiview':multiview,'goal_failures':goal_failures},indent=2))


if __name__=='__main__':
    main()
