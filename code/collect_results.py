#!/usr/bin/env python3
"""Combine every ~/group24_full/results/<scene>_<strategy>_*/summary.json into one table.

    python3 ~/group24_full/collect_results.py            -> results/ALL_RUNS.csv and a printed table
"""
import glob, json, os, collections
HERE = os.path.dirname(os.path.abspath(__file__))
runs = []
for f in sorted(glob.glob(os.path.join(HERE, "results", "*", "summary.json"))):
    d = json.load(open(f)); m = d["meta"]
    rows = [r for r in d["rows"] if r["true_passage"]]
    runs.append({"run": os.path.basename(os.path.dirname(f)), "scene": m["scene"], "strategy": m["strategy"],
                 "passages": len(rows), "missed": len(d["missed"]),
                 "correct": sum(r["result"] == "correct" for r in rows),
                 "false_safe": sum(r["result"] == "WRONG" and r["decision"] == "CONFIRMED_SAFE" for r in rows),
                 "false_unsafe": sum(r["result"] == "WRONG" and r["decision"] == "CONFIRMED_UNSAFE" for r in rows),
                 "unresolved": sum(r["result"] == "unresolved" for r in rows),
                 "views": sum(r["views"] for r in rows), "wall_time_s": m.get("wall_time_s"),
                 "returned_home": m.get("returned_home")})
keys = list(runs[0]) if runs else []
with open(os.path.join(HERE, "results", "ALL_RUNS.csv"), "w") as fh:
    fh.write(",".join(keys) + "\n")
    for r in runs:
        fh.write(",".join(str(r[k]) for k in keys) + "\n")
print(f"{len(runs)} runs -> results/ALL_RUNS.csv\n")
g = collections.defaultdict(list)
for r in runs:
    g[(r["scene"], r["strategy"])].append(r)
print(f"{'scene':5s} {'strategy':10s} {'runs':>4s} {'decisions':>9s} {'correct':>7s} {'falseSAFE':>9s} {'falseUNSAFE':>11s} {'unresolved':>10s} {'views':>5s} {'min':>6s}")
for (s, st), rs in sorted(g.items()):
    n = sum(r["passages"] for r in rs)
    print(f"{s:5s} {st:10s} {len(rs):4d} {n:9d} {sum(r['correct'] for r in rs):7d} {sum(r['false_safe'] for r in rs):9d} "
          f"{sum(r['false_unsafe'] for r in rs):11d} {sum(r['unresolved'] for r in rs):10d} {sum(r['views'] for r in rs):5d} "
          f"{sum((r['wall_time_s'] or 0) for r in rs) / 60 / len(rs):6.1f}")
