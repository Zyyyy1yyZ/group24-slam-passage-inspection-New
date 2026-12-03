#!/usr/bin/env python3
"""Own one fresh simulation/localiser/GT/test attempt; preserve every outcome."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET

import study as S


def existing_simulators():
    found = []
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid!=os.getuid(): continue
            tokens = (proc/'cmdline').read_bytes().decode(errors='replace').strip('\0').split('\0')
            names = [Path(t).name for t in tokens]
            if ('gz' in names and 'sim' in tokens) or any(n.startswith('gz-sim') or n in ('gzserver','gzclient') for n in names):
                found.append({'pid':int(proc.name),'command':tokens})
        except (OSError,ValueError): pass
    return found


def launch(command, log, owned):
    handle = log.open('w')
    child = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
                             start_new_session=True, text=True)
    handle.close()
    owned.append((child, command, log))
    S.write(log.with_suffix('.process.json'),{'pid':child.pid,'process_group':child.pid,
                                            'command':command,'started':S.now()})
    return child


def stop(child, grace=12):
    if child is None or child.poll() is not None:
        return None if child is None else child.returncode
    for sig, wait in ((signal.SIGINT,grace),(signal.SIGTERM,5),(signal.SIGKILL,3)):
        if child.poll() is not None: break
        try: os.killpg(child.pid,sig)
        except ProcessLookupError: break
        try: child.wait(timeout=wait)
        except subprocess.TimeoutExpired: pass
    return child.poll()


def check_installed(campaign):
    import markov_loc.measurement as model
    from ament_index_python.packages import get_package_share_directory
    installed = Path(model.__file__).resolve().parent
    source = campaign / 'kit/group24_markov_loc'
    for f in (source / 'markov_loc').glob('*.py'):
        if S.sha(f) != S.sha(installed / f.name):
            raise RuntimeError('Installed localiser differs from frozen source: '+f.name)
    share = Path(get_package_share_directory('group24_markov_loc'))
    for rel in ('config/markov_loc.yaml','launch/markov_loc.launch.py'):
        if S.sha(share/rel) != S.sha(source/rel):
            raise RuntimeError('Installed localiser launch/config differs: '+rel)
    versions = {'python':sys.version,'platform':platform.platform(),'measurement_module':str(installed)}
    for package in ('rclpy','nav2_bringup','slam_toolbox','ros_gz_sim','gz_sim_vendor'):
        try:
            xml = Path(get_package_share_directory(package)) / 'package.xml'
            versions[package] = ET.parse(xml).getroot().findtext('version')
        except Exception as exc: versions[package] = 'not read: '+str(exc)
    return versions


def gt_metrics(folder, start, end):
    if folder is None or not (folder/'samples.csv').exists() or start is None or end is None:
        return {'gt_samples_in_test_interval':0,'gt_metrics_available':False}
    with (folder/'samples.csv').open() as fh:
        rows = [r for r in csv.DictReader(fh) if start<=float(r['t'])<=end]
    result = {'gt_samples_in_test_interval':len(rows),'gt_metrics_available':len(rows)>=3}
    if len(rows)>=3:
        result.update(markov_position_rmse_m=math.sqrt(sum(float(r['err_mk'])**2 for r in rows)/len(rows)),
                      slam_position_rmse_m=math.sqrt(sum(float(r['err_slam'])**2 for r in rows)/len(rows)))
    return result


def cancel_probe_actions(attempt):
    with (attempt/'cancellation.log').open('a') as log:
        for name in ('/navigate_to_pose/_action/cancel_goal','/spin/_action/cancel_goal'):
            try:
                subprocess.run(['ros2','service','call',name,'action_msgs/srv/CancelGoal','{}'],
                               stdout=log,stderr=subprocess.STDOUT,timeout=6)
            except Exception as exc: log.write(str(exc)+'\n')


def run(campaign, attempt, exports):
    from preflight import Ready
    data = S.read(attempt/'attempt.json')
    trial = data['trial']
    kit = campaign/'kit'
    name = f"formal_{trial['id']}_{trial['scene']}_{trial['strategy']}_attempt_{data['attempt']:02d}"
    result_dir = kit/'results'/name
    owned = []
    ready = gt = test = None
    start_clock = end_clock = None
    gt_before = set((kit/'results').glob('gt_*'))
    state, error = 'PRESTART_FAILURE', None
    interrupted = False
    signal_handlers = {}
    try:
        print(f"Starting {trial['id']}/30: scene {trial['scene']}, {trial['strategy']}, repetition {trial['repetition']}",flush=True)
        S.write(attempt/'software_versions.json',check_installed(campaign))
        ready = Ready()
        def terminate(signum, frame):
            raise KeyboardInterrupt('Runner received '+signal.Signals(signum).name)
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal_handlers[sig] = signal.signal(sig,terminate)
        scene = launch(['bash',str(kit/'run_scene.sh'),trial['scene']],attempt/'simulation.log',owned)
        print('Starting fresh Gazebo/SLAM/Nav2 ...',flush=True)
        ready.wait(lambda:ready.scan is not None and ready.odom is not None,45,(scene,))
        bootstrap = {}
        try:
            ready.ensure_slam_active(bootstrap,processes=(scene,))
        finally:
            S.write(attempt/'bootstrap_slam.json',bootstrap)
        print('SLAM active; waiting for its initial map ...',flush=True)
        ready.wait(lambda:ready.map is not None and ready.scan is not None and ready.odom is not None,75,(scene,))
        loc = launch(['ros2','launch','group24_markov_loc','markov_loc.launch.py','use_sim_time:=true'],attempt/'localiser.log',owned)
        ready.wait(lambda:ready.status is not None,45,(scene,loc))
        preflight = ready.inspect()
        S.write(attempt/'preflight.json',preflight)
        gt_health = attempt/'gt_startup_health.json'
        gt = launch([sys.executable,'-u',str(Path(__file__).parent/'gt_wrapper.py'),
                     '--kit',str(kit),'--health',str(gt_health),trial['scene']],attempt/'ground_truth.log',owned)
        # The stationary localiser only publishes pose on updates. Wait for the
        # recorder to confirm real GZ pose data before the second fixed update.
        print('Waiting for GT history, recorder TF and matched pose subscription ...',flush=True)
        last_health_report = [0.0]
        def truth_available():
            if not gt_health.exists(): return False
            health = S.read(gt_health)
            if time.monotonic()-last_health_report[0]>5:
                print('GT startup:',{k:health.get(k) for k in ('ground_truth_pose_count','tf_map_base_ready','matched_pose_publishers','aligned')},flush=True)
                last_health_report[0] = time.monotonic()
            return bool(health.get('pid')==gt.pid and health.get('ready_for_checkpoint') and
                        time.time()-health.get('wall_time',0)<5)
        ready.wait(truth_available,35,(scene,loc,gt))
        S.write(attempt/'gt_ready_before_checkpoint.json',S.read(gt_health))
        print('GT inputs ready; requesting the second fixed checkpoint ...',flush=True)
        second = ready.checkpoint()
        S.write(attempt/'checkpoint_2.json',second)
        ready.wait(lambda:gt_health.exists() and S.read(gt_health).get('pid')==gt.pid and
                         S.read(gt_health).get('aligned') is True,25,(scene,loc,gt))
        S.write(attempt/'gt_alignment_confirmed.json',S.read(gt_health))
        gt_dirs = set((kit/'results').glob('gt_*'))-gt_before
        if len(gt_dirs)!=1: raise RuntimeError('Ground-truth output directory is not uniquely identified')
        gt_folder = next(iter(gt_dirs))
        S.mark(attempt,result_dirs=[str(result_dir.relative_to(campaign)),str(gt_folder.relative_to(campaign))],gt_ready=True)
        # No further pretrial motion or adaptive warmup. The two checkpoint
        # calls and GT alignment procedure are the same for both strategies.
        S.verify(campaign)
        start_clock = ready.clock()
        S.mark(attempt,test_started=True,test_started_at=S.now(),test_start_sim_s=start_clock)
        print('Preflight and Gazebo truth recorder ready. Starting scheduled test.',flush=True)
        test = launch([sys.executable,'-u',str(kit/'full_test.py'),trial['scene'],
                       '--strategy',trial['strategy'],'--run-name',name],attempt/'test.log',owned)
        deadline = time.monotonic()+1800
        with (attempt/'test.log').open() as log:
            while test.poll() is None:
                chunk = log.read()
                if chunk: print(chunk,end='',flush=True)
                if scene.poll() is not None or loc.poll() is not None:
                    raise RuntimeError('Simulation or localiser exited during trial')
                if time.monotonic()>deadline:
                    raise TimeoutError('Prespecified 1800-second trial cap reached')
                time.sleep(0.2)
            print(log.read(),end='',flush=True)
        ready.spin_for(0.3)
        end_clock = ready.clock()
        S.mark(attempt,test_exit_code=test.returncode,test_end_sim_s=end_clock)
        if test.returncode!=0 or not (result_dir/'summary.json').exists():
            raise RuntimeError('Test process failed or did not write its summary')
        summary = S.read(result_dir/'summary.json')
        S.mark(attempt,metrics=S.run_metrics(summary))
        state = 'COMPLETED'
    except (Exception,KeyboardInterrupt) as exc:
        interrupted = isinstance(exc,KeyboardInterrupt)
        error = str(exc) or type(exc).__name__
        traceback.print_exc()
        with (attempt/'runner_error.log').open('w') as fh: traceback.print_exc(file=fh)
        started = S.read(attempt/'attempt.json')['test_started']
        state = ('INTERRUPTED_AFTER_START' if interrupted else
                 'TIMED_OUT_AFTER_START' if isinstance(exc,TimeoutError) else 'FAILED_AFTER_START') if started else 'PRESTART_FAILURE'
        if started: cancel_probe_actions(attempt)
        stop(test,8)
        if ready is not None:
            try:
                ready.spin_for(0.2);end_clock=ready.clock()
            except Exception: pass
    finally:
        # Stop only process groups created by this invocation, never old user
        # terminals or unrelated Gazebo/ROS processes.
        if gt is not None: stop(gt,30)
        if ready is not None:
            try: ready.close()
            except Exception as exc:
                (attempt/'preflight_cleanup_warning.txt').write_text(str(exc)+'\n')
        for child,cmd,log in reversed(owned): stop(child)
        result_dirs = []
        if result_dir.exists(): result_dirs.append(str(result_dir.relative_to(campaign)))
        gt_dirs = set((kit/'results').glob('gt_*'))-gt_before
        result_dirs += [str(p.relative_to(campaign)) for p in sorted(gt_dirs)]
        folder = next(iter(gt_dirs)) if len(gt_dirs)==1 else None
        simlog = (attempt/'simulation.log').read_text(errors='replace') if (attempt/'simulation.log').exists() else ''
        S.mark(attempt,state=state,finished=S.now(),error=error,result_dirs=result_dirs,
               test_start_sim_s=start_clock,test_end_sim_s=end_clock,
               process_exit_codes=[{'command':cmd,'pid':p.pid,'exit':p.poll()} for p,cmd,log in owned],
               controller_progress_failure_log_count=simlog.count('Failed to make progress'),
               navigation_goal_success_log_count=simlog.count('Goal succeeded'),
               recovery_spin_log_count=simlog.count('Running spin'),
               gt_metrics=gt_metrics(folder,start_clock,end_clock))
        archive = S.export(campaign,attempt,exports)
        print('\nFORMAL_TRIAL_STATE:',state,flush=True)
        print('RESULTS_ZIP:',archive,flush=True)
        if state=='PRESTART_FAILURE':
            print('No test motion was started. This startup failure is retained; the next invocation retries the same scheduled slot.',flush=True)
        elif state!='COMPLETED':
            print('This in-trial failure stays in the study and consumes its scheduled slot. Do not replace it with a successful rerun.',flush=True)
        print('This invocation has finished. Review this archive before starting another round.',flush=True)
        for sig,handler in signal_handlers.items(): signal.signal(sig,handler)
    return 0 if state=='COMPLETED' else 2


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--peer-root',required=True,type=Path)
    ap.add_argument('--base',type=Path,default=Path.home()/'group24_peer_trials/formal_campaigns')
    ap.add_argument('--status',action='store_true')
    ap.add_argument('--export-all',action='store_true')
    args=ap.parse_args()
    args.base.mkdir(parents=True,exist_ok=True)
    with (args.base/'campaign.lock').open('a+') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit('Another formal-trial runner is active. Do not launch a second one.')
        campaign=S.initialize(args.peer_root,args.base)
        if args.status:
            print('Campaign:',campaign)
            print('Scheduled slots:',len(S.read(campaign/'manifest.json')['schedule']))
            for p in sorted((campaign/'attempts').glob('*/attempt.json')):
                d=S.read(p);state=d['state'] if d['state']!='RUNNING' else 'UNFINISHED; retained as interrupted on next run'
                print(p.parent.name,d['trial']['scene'],d['trial']['strategy'],state)
            return 0
        if args.export_all:
            attempts=sorted((campaign/'attempts').glob('*/attempt.json'))
            if not attempts: raise SystemExit('No attempts to export yet.')
            print('RESULTS_ZIP:',S.export(campaign,attempts[-1].parent,args.peer_root.parent/'exports',all_results=True))
            return 0
        nodes=subprocess.run(['ros2','node','list','--no-daemon'],capture_output=True,text=True,timeout=15,check=True).stdout.splitlines()
        if any(n.strip() in ('/slam_toolbox','/bt_navigator','/markov_localiser','/group24_full_test','/group24_gt_recorder') for n in nodes):
            raise SystemExit('Existing simulation/localiser/test detected. Stop the old localiser, then the old simulation with Ctrl+C, and retry.')
        if existing_simulators():
            raise SystemExit('An existing Gazebo simulator is still running. Close the old simulation before starting a fresh trial; no unrelated process was stopped.')
        attempt=S.allocate(campaign)
        if attempt is None:
            print('All 30 scheduled slots have been consumed. Inspect all_attempts.csv, including any failed trials.')
            return 0
        return run(campaign,attempt,args.peer_root.parent/'exports')


if __name__=='__main__':
    raise SystemExit(main())
