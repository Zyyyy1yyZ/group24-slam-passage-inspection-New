#!/usr/bin/env python3
"""Localisation confidence check for Group 24's shell scripts (Member 2).

Reads /markov_loc/status (std_msgs/String, JSON) and prints one line:

    LOC OK status=RELIABLE sigma_xy=0.041 slam_consistent=True | continue / measure

Exit codes (for bash):  0 OK   1 CAUTION   2 RELOCALISE   3 NO_DATA

Usage
    python3 ~/group24_ws/scripts/loc_confidence.py                 # latest status, wait <= 5 s
    python3 ~/group24_ws/scripts/loc_confidence.py --wait-ok 15    # keep reading until OK (<= 15 s)
    python3 ~/group24_ws/scripts/loc_confidence.py --json          # also print the full status JSON

In Python (e.g. Member 3's classifier):
    import sys, os; sys.path.insert(0, os.path.expanduser("~/group24_ws/scripts"))
    from loc_confidence import read_status
    status, verdict = read_status(timeout=5.0)     # status: dict, verdict: dict from interpret()
"""
import argparse
import json
import os
import sys
import time

try:
    from markov_loc.confidence import interpret
except ImportError:                      # not sourced: use the package source in the workspace
    sys.path.insert(0, os.path.expanduser("~/group24_ws/src/group24_markov_loc"))
    from markov_loc.confidence import interpret


def read_status(timeout=5.0, wait_ok=None, topic="/markov_loc/status"):
    """Return (status_dict_or_None, verdict).  With wait_ok, keep reading until the
    verdict is OK or wait_ok seconds have passed (useful after a rescan spin)."""
    import rclpy
    from std_msgs.msg import String
    own_init = not rclpy.ok()
    if own_init:
        rclpy.init()
    node = rclpy.create_node("loc_confidence_check")
    latest = {"msg": None}
    # v5.3: TRANSIENT_LOCAL -> receive the node's latest status immediately
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(String, topic, lambda m: latest.__setitem__("msg", m.data), qos)
    deadline = time.time() + (wait_ok if wait_ok else timeout)
    status, verdict = None, interpret(None)
    try:
        while time.time() < deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
            if latest["msg"] is not None:
                status = json.loads(latest["msg"])
                verdict = interpret(status)
                latest["msg"] = None
                if not wait_ok or verdict["level"] == "OK":
                    break
    finally:
        node.destroy_node()
        if own_init:
            rclpy.try_shutdown()
    return status, verdict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeout", type=float, default=5.0, help="seconds to wait for a status message")
    ap.add_argument("--wait-ok", type=float, default=None, help="keep reading until OK, up to this many seconds")
    ap.add_argument("--json", action="store_true", help="also print the full status JSON")
    ap.add_argument("--topic", default="/markov_loc/status")
    a = ap.parse_args()
    status, v = read_status(a.timeout, a.wait_ok, a.topic)
    sig = "n/a" if v["sigma_xy"] is None else f"{v['sigma_xy']:.3f}"
    print(f"LOC {v['level']} status={v['status']} sigma_xy={sig} slam_consistent={v['slam_consistent']} "
          f"| {v['reason']} -> {v['action']}")
    if a.json and status is not None:
        print(json.dumps(status))
    sys.exit(v["exit_code"])


if __name__ == "__main__":
    main()
