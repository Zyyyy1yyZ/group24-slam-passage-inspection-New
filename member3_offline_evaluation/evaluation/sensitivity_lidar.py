import csv
import json
import math
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

from markov_loc.grid_map import GridMap
from passage_pipeline import assess_detected_passages
from reinspection import reassess_from_scan
from viewpoint_selection import passage_boundaries


EVALUATION = Path(__file__).resolve().parent
DATA = EVALUATION.parent / "data"

BAG = DATA / "bags" / "scene_B_210234"

MAP_FOLDER = DATA / "scene_b"
TRUE_WIDTH = 0.56
EXPECTED_CLASS = "CONFIRMED_SAFE"

LIDAR_OFFSET_X = -0.064
MAX_OBSERVATION_DISTANCE = 2.0

CONFIGURATIONS = [
    ("R1", 0.10, 15.0),
    ("Default", 0.15, 15.0),
    ("R3", 0.20, 15.0),
    ("A1", 0.15, 10.0),
    ("A3", 0.15, 25.0)
]


def stamp(header):
    return (
        header.stamp.sec
        + header.stamp.nanosec * 1e-9
    )


# Load occupancy map and initial passage assessment

grid = GridMap.from_yaml(MAP_FOLDER / "map.yaml")

passages = assess_detected_passages(
    map_folder=MAP_FOLDER,
    loc_status="RELIABLE"
)

# B2 corresponds to P1 under the default detector settings

passage = next(
    p for p in passages
    if p["doorway_id"] == "P1"
)

jamb_a, jamb_b = passage_boundaries(passage, grid)
centre = (jamb_a + jamb_b) / 2


# Load recorded scans and localisation statuses

scans = {}
statuses = {}

with AnyReader([BAG]) as reader:

    connections = [
        c for c in reader.connections
        if c.topic in [
            "/scan",
            "/markov_loc/status"
        ]
    ]

    for connection, timestamp, rawdata in reader.messages(
        connections=connections
    ):

        msg = reader.deserialize(
            rawdata,
            connection.msgtype
        )

        if connection.topic == "/scan":

            key = round(stamp(msg.header), 6)
            scans[key] = msg

        elif connection.topic == "/markov_loc/status":

            status = json.loads(msg.data)
            key = round(status["stamp"], 6)
            statuses[key] = status


# Select eligible observations independently
# of boundary extraction success

observations = []

for timestamp, status in sorted(statuses.items()):

    if status["status"] != "RELIABLE":
        continue

    if status.get("slam_consistent") is not True:
        continue

    if timestamp not in scans:
        continue

    theta = status["theta"]

    lidar_x = (
        status["x"]
        + LIDAR_OFFSET_X * math.cos(theta)
    )

    lidar_y = (
        status["y"]
        + LIDAR_OFFSET_X * math.sin(theta)
    )

    distance = math.hypot(
        lidar_x - centre[0],
        lidar_y - centre[1]
    )

    if distance > MAX_OBSERVATION_DISTANCE:
        continue

    observations.append({
        "timestamp": timestamp,
        "status": status,
        "scan": scans[timestamp],
        "lidar_pose": (lidar_x, lidar_y, theta),
        "distance_m": distance
    })


print("Eligible recorded observations:", len(observations))

if not observations:
    raise RuntimeError("No eligible observations found.")


# Run all configurations on the same observations

results = []

for name, radius, angle in CONFIGURATIONS:

    print(f"\nCONFIGURATION: {name}")
    print("=" * 45)
    print("Search radius:", radius)
    print("Association angle:", angle)

    for observation in observations:

        status = observation["status"]
        scan = observation["scan"]

        result = reassess_from_scan(
            passage=passage,
            grid=grid,
            ranges=np.asarray(scan.ranges),
            angle_min=scan.angle_min,
            angle_increment=scan.angle_increment,
            lidar_pose=observation["lidar_pose"],
            loc_status=status["status"],
            range_min=scan.range_min,
            range_max=scan.range_max,
            pose_sigma_xy=status["sigma_xy"],
            slam_consistent=status["slam_consistent"],
            search_radius=radius,
            max_angle_deg=angle
        )

        success = "lidar_width_m" in result

        lidar_width = result.get("lidar_width_m")
        fused_width = result.get("estimated_width_m")

        results.append({
            "configuration": name,
            "search_radius_m": radius,
            "max_angle_deg": angle,
            "timestamp": observation["timestamp"],
            "observation_distance_m": observation["distance_m"],
            "extraction_success": success,
            "true_width_m": TRUE_WIDTH,
            "lidar_width_m": lidar_width,
            "fused_width_m": fused_width,
            "lidar_sigma_m": result.get("lidar_sigma_m"),
            "fused_sigma_m": result.get("sigma_m"),
            "lidar_error_m": (
                abs(lidar_width - TRUE_WIDTH)
                if success else None
            ),
            "fused_error_m": (
                abs(fused_width - TRUE_WIDTH)
                if success else None
            ),
            "decision": result["decision"],
            "reason": result["reason"]
        })


# Calculate summary metrics

summary = []

for name, radius, angle in CONFIGURATIONS:

    rows = [
        row for row in results
        if row["configuration"] == name
    ]

    successful = [
        row for row in rows
        if row["extraction_success"]
    ]

    total = len(rows)
    n_success = len(successful)

    correct = sum(
        row["decision"] == EXPECTED_CLASS
        for row in rows
    )

    false_unsafe = sum(
    row["decision"] == "CONFIRMED_UNSAFE"
    for row in rows
    )   

    uncertain = sum(
        row["decision"] == "UNCERTAIN"
        for row in rows
    )
    if correct + false_unsafe + uncertain != total:
        raise ValueError(
            f"Unaccounted classifications in {name}"
        )

    metrics = {
        "configuration": name,
        "search_radius_m": radius,
        "max_angle_deg": angle,
        "observations": total,
        "successful_extractions": n_success,
        "failed_extractions": total - n_success,
        "extraction_success_pct": 100 * n_success / total,
        "lidar_MAE_mm": (
            1000 * np.mean([
                row["lidar_error_m"]
                for row in successful
            ])
            if successful else None
        ),
        "fused_MAE_mm": (
            1000 * np.mean([
                row["fused_error_m"]
                for row in successful
            ])
            if successful else None
        ),
        "mean_fused_sigma_mm": (
            1000 * np.mean([
                row["fused_sigma_m"]
                for row in successful
            ])
            if successful else None
        ),
        "correct_SAFE": correct,
        "false_UNSAFE": false_unsafe,
        "uncertain": uncertain,
        "correct_pct": 100 * correct / total
    }

    summary.append(metrics)

    print(f"\nRESULTS: {name}")
    print("-" * 45)

    for key, value in metrics.items():

        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")


# Save individual observations

with open(
    EVALUATION / "sensitivity_lidar_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)


# Save aggregated metrics

with open(
    EVALUATION / "sensitivity_lidar_metrics.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)


print("\nLiDAR sensitivity analysis completed.")
