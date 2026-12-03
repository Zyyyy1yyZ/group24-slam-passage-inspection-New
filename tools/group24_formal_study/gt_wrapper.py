#!/usr/bin/env python3
"""Reuse the frozen peer recorder, adding pretrial readiness/initial-pose buffering."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from gt_startup import InitialPoseBuffer, ready_for_checkpoint


def recorder_class(G, health_path):
    original = G.Recorder

    class StartupRecorder(original):
        def __init__(self, robot):
            self.initial_poses = InitialPoseBuffer()
            super().__init__(robot)
            self.startup_timer = self.create_timer(0.2,self.startup_tick)

        def can_use(self, stamp):
            return self.gt_at(stamp) is not None and self.slam_at(stamp) is not None

        def drain_initial(self):
            self.initial_poses.drain(self.can_use,
                lambda message: super(StartupRecorder,self).on_pose(message),
                lambda:self.T is not None)

        def on_pose(self, message):
            if self.T is None:
                self.initial_poses.offer(G.stamp(message.header),message)
                self.drain_initial()
            else:
                # After initial alignment the peer's sampling and error math
                # are used directly. No buffering or extra work during trial.
                super().on_pose(message)

        def startup_tick(self):
            self.drain_initial()
            now = self.get_clock().now().nanoseconds*1e-9
            with self.lock:
                count = len(self.gt_t)
                last_gt = self.gt_t[-1] if self.gt_t else None
            age = now-last_gt if last_gt is not None else float('inf')
            tf_ready = self.slam_at(now) is not None
            matched = max((s.get_publisher_count() for s in self.subscriptions
                           if s.topic_name=='/markov_loc/pose'),default=0)
            ready = ready_for_checkpoint(count,age,tf_ready,matched)
            data = {'pid':os.getpid(),'wall_time':time.time(),'sim_time':now,
                    'ground_truth_pose_count':count,'last_gt_stamp':last_gt,
                    'gt_age_sim_s':age if last_gt is not None else None,
                    'tf_map_base_ready':tf_ready,'matched_pose_publishers':matched,
                    'ready_for_checkpoint':ready,'aligned':self.T is not None,
                    'rows':len(self.rows),'initial_pose_messages_seen':self.initial_poses.received,
                    'buffered_initial_poses':len(self.initial_poses.messages),
                    'replayed_initial_stamp':self.initial_poses.replayed_stamp,
                    'extra_localiser_updates_requested':0,
                    'scope':'Readiness/real-message buffering before trial; peer recorder math unchanged.'}
            if ready and self.T is not None:
                # Cancel before publishing the alignment-ready marker consumed
                # by the parent, so startup work ends before trial motion.
                self.startup_timer.cancel()
                data['startup_timer_cancelled'] = True
            else:
                data['startup_timer_cancelled'] = False
            temporary = health_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(data,indent=2)+'\n')
            temporary.replace(health_path)

    return StartupRecorder


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--kit', required=True, type=Path)
    parser.add_argument('--health', required=True, type=Path)
    args, remaining = parser.parse_known_args()
    sys.path.insert(0,str(args.kit.resolve()))
    import gt_record as G
    G.Recorder = recorder_class(G,args.health)
    sys.argv = [str(args.kit/'gt_record.py'),*remaining]
    G.main()


if __name__=='__main__':main()
