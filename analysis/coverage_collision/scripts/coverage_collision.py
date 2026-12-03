#!/usr/bin/env python3
"""Map coverage and collision (geometric contact) metrics for the Group 24 formal campaign.

    python3 coverage_collision.py CAMPAIGN_DIR OUT_DIR

CAMPAIGN_DIR: the unpacked formal raw campaign folder (contains attempts/ and kit/).
For every formal trial F01-F30 (the attempt whose state is COMPLETED and test_started):

Coverage (on the SLAM map saved by full_test.py at the end of exploration, i.e. before inspection)
  * Ground-truth free floor = all cells inside the scene that are not inside a static obstacle box
    from the world .sdf.xacro and are connected to the spawn point (flood fill, 2.5 cm raster).
  * Reference region = free floor at least BAND (0.10 m) away from any obstacle, so that the
    one-cell-thick walls SLAM draws do not count as missing floor.
  * World -> map transform = the alignment gt_record.py wrote in gt_world.csv's header.
  * coverage = share of reference cells that the SLAM map marks FREE; the rest is split into
    unknown and occupied.  Also reported: coverage of the area the robot centre can reach
    (>= 0.22 m from obstacles, Nav2 robot_radius), and SLAM free area that lies inside obstacles.

Collisions (geometric, from Gazebo ground-truth poses; no contact sensor was recorded)
  * Footprint: TurtleBot3 Waffle 0.281 m x 0.306 m rectangle, centred 0.064 m behind base_footprint
    (the model origin that Gazebo reports).  Perimeter sampled every 1 cm.
  * For each ground-truth pose inside the test interval: clearance = smallest signed distance from
    the footprint perimeter to any obstacle box (1 cm signed-distance field; negative = overlap).
  * contact event: consecutive samples with clearance <= 0; near miss: <= NEAR (0.02 m) without
    contact.  Samples further apart than 0.5 s start a new event.
"""
import csv, glob, json, math, os, sys
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from world_geom import load_boxes, rasterize   # noqa: E402

BAND = 0.10
ROBOT_R = 0.22
NEAR = 0.02
FOOT_L, FOOT_W, FOOT_X = 0.281, 0.306, -0.064
SPAWN = {"A": (-2.0, 0.0), "B": (-2.0, 0.0), "C": (-4.0, -3.0)}
WORLD = {"A": "scene_a_two_rooms.sdf.xacro", "B": "scene_b_threshold_doors.sdf.xacro",
         "C": "scene_c_multiroom_obstacles.sdf.xacro"}


def read_map(folder):
    import yaml
    from PIL import Image
    y = yaml.safe_load(open(os.path.join(folder, "map.yaml")))
    img = np.array(Image.open(os.path.join(folder, y["image"])))[::-1].astype(int)   # row 0 = bottom
    occ_t, free_t = y.get("occupied_thresh", 0.65), y.get("free_thresh", 0.25)
    p = (255 - img) / 255.0 if not y.get("negate", 0) else img / 255.0
    state = np.full(img.shape, -1, int)            # -1 unknown, 0 free, 1 occupied
    state[p > occ_t] = 1
    state[p < free_t] = 0
    state[img == 205] = -1
    return state, (y["origin"][0], y["origin"][1]), y["resolution"]


def world_model(scene, kit):
    boxes, other = load_boxes(os.path.join(kit, "worlds", WORLD[scene]))
    assert not other, other
    occ, (x0, y0), res = rasterize(boxes, res=0.01)
    d_out = ndimage.distance_transform_edt(~occ) * res     # distance to nearest obstacle (outside)
    d_in = ndimage.distance_transform_edt(occ) * res       # depth inside obstacles
    sdf = np.where(occ, -d_in, d_out)
    sx, sy = SPAWN[scene]
    seed = (int((sy - y0) / res), int((sx - x0) / res))
    lab, _ = ndimage.label(~occ)
    floor = lab == lab[seed]
    reach_lab, _ = ndimage.label(floor & (d_out >= ROBOT_R))
    reach = reach_lab == reach_lab[seed]
    return dict(boxes=boxes, occ=occ, sdf=sdf, floor=floor, ref=floor & (d_out >= BAND), reach=reach,
                x0=x0, y0=y0, res=res)


def coverage(W, map_folder, T):
    state, (mx0, my0), mres = read_map(map_folder)
    dx, dy, dth = T
    c, s = math.cos(dth), math.sin(dth)
    out = {}
    jj, ii = np.nonzero(np.ones_like(W["floor"]))
    X = W["x0"] + (ii + 0.5) * W["res"]; Y = W["y0"] + (jj + 0.5) * W["res"]
    MX = c * X - s * Y + dx; MY = s * X + c * Y + dy
    ci = np.floor((MX - mx0) / mres).astype(int); cj = np.floor((MY - my0) / mres).astype(int)
    inside = (ci >= 0) & (cj >= 0) & (ci < state.shape[1]) & (cj < state.shape[0])
    st = np.full(X.shape, -1)
    st[inside] = state[cj[inside], ci[inside]]
    st = st.reshape(W["floor"].shape)
    cell_area = W["res"] ** 2
    for name in ("ref", "reach"):
        m = W[name]
        n = m.sum()
        out[f"{name}_area_m2"] = n * cell_area
        out[f"{name}_free"] = float((st[m] == 0).sum() / n)
        out[f"{name}_unknown"] = float((st[m] == -1).sum() / n)
        out[f"{name}_occupied"] = float((st[m] == 1).sum() / n)
    deep = W["occ"] & (W["sdf"] <= -BAND)          # deep inside obstacles (> 0.10 m from their surface)
    out["free_inside_obstacles_m2"] = float((st[deep] == 0).sum() * cell_area)
    out["free_outside_scene_m2"] = float(((st == 0) & ~W["floor"] & ~W["occ"]).sum() * cell_area)
    return out, st


def footprint_points(step=0.01):
    xs = np.arange(-FOOT_L / 2, FOOT_L / 2 + 1e-9, step) + FOOT_X
    ys = np.arange(-FOOT_W / 2, FOOT_W / 2 + 1e-9, step)
    pts = [(x, -FOOT_W / 2) for x in xs] + [(x, FOOT_W / 2) for x in xs] + \
          [(FOOT_X - FOOT_L / 2, y) for y in ys] + [(FOOT_X + FOOT_L / 2, y) for y in ys]
    return np.array(pts)


def clearance_track(W, gt_rows):
    P = footprint_points()
    res, x0, y0, sdf = W["res"], W["x0"], W["y0"], W["sdf"]
    out = []
    for t, x, y, yaw in gt_rows:
        c, s = math.cos(yaw), math.sin(yaw)
        wx = x + c * P[:, 0] - s * P[:, 1]; wy = y + s * P[:, 0] + c * P[:, 1]
        i = np.clip(((wx - x0) / res).astype(int), 0, sdf.shape[1] - 1)
        j = np.clip(((wy - y0) / res).astype(int), 0, sdf.shape[0] - 1)
        k = int(np.argmin(sdf[j, i]))
        out.append((t, x, y, float(sdf[j[k], i[k]])))
    return out


def events(track, thr, gap=0.5):
    ev, cur = [], None
    for t, x, y, d in track:
        if d <= thr:
            if cur and t - cur["t1"] <= gap:
                cur["t1"] = t; cur["min"] = min(cur["min"], d)
            else:
                cur = dict(t0=t, t1=t, min=d, x=x, y=y); ev.append(cur)
    return ev


def main(camp, out):
    os.makedirs(out, exist_ok=True)
    kit = os.path.join(camp, "kit")
    worlds = {s: world_model(s, kit) for s in "ABC"}
    rows, tracks, states = [], {}, {}
    for a in sorted(glob.glob(os.path.join(camp, "attempts", "F*_attempt_*", "attempt.json"))):
        d = json.load(open(a))
        if not d.get("test_started") or d.get("state") != "COMPLETED":
            continue
        tid, scene, strat = d["trial"]["id"], d["trial"]["scene"], d["trial"]["strategy"]
        rdirs = [os.path.join(camp, p) for p in d["result_dirs"]]
        run_dir = next(p for p in rdirs if os.path.basename(p).startswith("formal_"))
        gt_dir = next(p for p in rdirs if os.path.basename(p).startswith("gt_"))
        gtf = os.path.join(gt_dir, "gt_world.csv")
        head = open(gtf).readline()
        T = tuple(float(v) for v in head.split("=")[1].strip(" ()\n").split(","))
        gt = [tuple(map(float, r)) for r in csv.reader(l for l in open(gtf) if not l.startswith("#"))
              if r and r[0] != "t"]
        t0, t1 = d["test_start_sim_s"], d["test_end_sim_s"]
        gt_in = [g for g in gt if t0 <= g[0] <= t1]
        W = worlds[scene]
        cov, st = coverage(W, os.path.join(run_dir, "map"), T)
        tr = clearance_track(W, gt_in)
        contacts, near = events(tr, 0.0), events(tr, NEAR)
        near = [e for e in near if e["min"] > 0.0]
        mind = min(tr, key=lambda r: r[3])
        dt = np.diff([g[0] for g in gt_in])
        path = sum(math.hypot(gt_in[k + 1][1] - gt_in[k][1], gt_in[k + 1][2] - gt_in[k][2]) for k in range(len(gt_in) - 1))
        rows.append(dict(id=tid, scene=scene, strategy=strat, **{k: round(v, 4) for k, v in cov.items()},
                         gt_samples=len(gt_in), gt_dt_median_s=round(float(np.median(dt)), 3),
                         gt_dt_max_s=round(float(dt.max()), 3), path_m=round(path, 1),
                         min_clearance_m=round(mind[3], 4), min_clearance_at=f"({mind[1]:.2f},{mind[2]:.2f}) t={mind[0]:.1f}",
                         contact_events=len(contacts), near_miss_events=len(near),
                         contact_detail=";".join(f"t={e['t0']:.1f}-{e['t1']:.1f} min={e['min']:.3f}" for e in contacts)))
        tracks[tid] = tr; states[tid] = st
        print(f"{tid} {scene} {strat:9s} coverage {cov['ref_free']*100:5.1f}%  reach {cov['reach_free']*100:5.1f}%  "
              f"min clearance {mind[3]*100:5.1f} cm  contacts {len(contacts)}  near {len(near)}", flush=True)
    keys = list(rows[0])
    with open(os.path.join(out, "coverage_collision_per_run.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    np.save(os.path.join(out, "_tracks.npy"), np.array([tracks, states, {s: {k: v for k, v in W.items() if k != 'boxes'} for s, W in worlds.items()}], dtype=object), allow_pickle=True)
    return rows


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
