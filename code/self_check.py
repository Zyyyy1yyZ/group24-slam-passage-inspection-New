#!/usr/bin/env python3
"""Offline check after install (no Gazebo needed): versions, imports, Member 3's detector on a saved Scene A map."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ok = True
try:
    import markov_loc.measurement as M
    src = open(os.path.join(os.path.dirname(M.__file__), "ros_node.py")).read()
    print("localiser:", os.path.dirname(M.__file__))
    for what, cond in (("v5.3 width model (sigma_model, scan_points, door_axis)",
                        hasattr(M, "SIGMA_MODEL") and hasattr(M, "end_face_hits") and "door_axis" in open(M.__file__).read()),
                       ("observe_now service", "observe_now" in src), ("latched status", "STATUS_QOS" in src)):
        print(("OK      " if cond else "MISSING ") + what); ok &= bool(cond)
except Exception as e:
    print("MISSING localiser v5.3 in ~/group24_ws (did install_full.sh build it?):", e); ok = False
try:
    import inspect_core as K
    from markov_loc.grid_map import GridMap
    g = GridMap.from_yaml(os.path.join(HERE, "selfcheck", "map.yaml"))
    ps = K.detect_passages(os.path.join(HERE, "selfcheck"), g)
    used, missed = K.match_ground_truth(ps, K.load_ground_truth(os.path.join(HERE, "worlds", "scene_a_ground_truth.csv")), "A")
    good = "A1" in used
    print(("OK      " if good else "PROBLEM ") + f"Member 3 detector on a saved Scene A map: {len(ps)} candidate(s), A1 found: {good}")
    ok &= good
except Exception as e:
    print("PROBLEM running Member 3's detector:", repr(e)); ok = False
print("\nAll good." if ok else "\nSomething is missing - send this output to Claude.")
sys.exit(0 if ok else 1)
