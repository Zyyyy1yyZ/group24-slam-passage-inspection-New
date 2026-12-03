#!/usr/bin/env python3
"""Terminal 4: drive the robot through Member 1's successful exploration goals with Nav2.

Usage: python3 ~/group24_gt/tour.py B      (or C;  --max N to stop after N goals)
Goals are in the SLAM map frame and are valid because run_scene.sh uses the same spawn pose.
A goal that fails or takes longer than --timeout seconds is skipped.
"""
import argparse
import math
import os
import time

import rclpy
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", choices=["B", "C", "b", "c"])
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=150.0)
    a = ap.parse_args()
    wp_file = os.path.join(HERE, "waypoints", f"scene_{a.scene.lower()}.txt")
    goals = [tuple(map(float, l.split())) for l in open(wp_file) if l.strip()]
    if a.max:
        goals = goals[: a.max] + [(0.0, 0.0)]

    rclpy.init()
    node = Node("group24_tour", parameter_overrides=[Parameter("use_sim_time", value=True)])
    client = ActionClient(node, NavigateToPose, "navigate_to_pose")
    print("Waiting for Nav2 (navigate_to_pose) ...", flush=True)
    while not client.wait_for_server(timeout_sec=2.0):
        print("  still waiting - is run_scene.sh running and RViz showing the map?", flush=True)

    ok = 0
    for i, (x, y) in enumerate(goals, 1):
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.pose.position.x, goal.pose.pose.position.y = x, y
        goal.pose.pose.orientation.w = 1.0
        print(f"[{i}/{len(goals)}] goal x={x:.2f} y={y:.2f}", flush=True)
        fut = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, fut)
        handle = fut.result()
        if not handle or not handle.accepted:
            print("   rejected, skipping", flush=True)
            continue
        res = handle.get_result_async()
        t0 = time.time()
        while rclpy.ok() and not res.done():
            rclpy.spin_once(node, timeout_sec=0.2)
            if time.time() - t0 > a.timeout:
                handle.cancel_goal_async()
                print("   timeout, cancelled", flush=True)
                break
        if res.done() and res.result().status == 4:  # SUCCEEDED
            ok += 1
            print(f"   reached in {time.time() - t0:.0f} s", flush=True)
        elif res.done():
            print(f"   failed (status {res.result().status}), skipping", flush=True)
        time.sleep(1.0)
    print(f"TOUR DONE: {ok}/{len(goals)} goals reached. Now press Ctrl+C in the gt_record terminal.", flush=True)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
