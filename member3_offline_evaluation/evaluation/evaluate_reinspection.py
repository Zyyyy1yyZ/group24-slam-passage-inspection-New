import json
from pathlib import Path
from collections import Counter
from rosbags.highlevel import AnyReader

EVALUATION = Path(__file__).resolve().parent
DATA = EVALUATION.parent / "data"

BAG = DATA / "bags" / "scene_B_210234"

scans = []
statuses = []
poses = []
maps = []


def stamp(header):
    return (
        header.stamp.sec
        + header.stamp.nanosec * 1e-9
    )


with AnyReader([BAG]) as reader:

    connections = [
        c for c in reader.connections
        if c.topic in [
            "/scan",
            "/markov_loc/status",
            "/markov_loc/pose",
            "/map"
        ]
    ]

    for connection, timestamp, rawdata in reader.messages(
        connections=connections
    ):

        msg = reader.deserialize(
            rawdata, connection.msgtype
        )

        if connection.topic == "/scan":
            scans.append(stamp(msg.header))

        elif connection.topic == "/markov_loc/status":
            statuses.append(json.loads(msg.data))

        elif connection.topic == "/markov_loc/pose":
            poses.append(stamp(msg.header))

        elif connection.topic == "/map":
            maps.append(msg)


status_times = [s["stamp"] for s in statuses]

print("\nTIMESTAMP RANGES")
print("-" * 50)

print("Scans:", min(scans), "to", max(scans))
print("Statuses:", min(status_times), "to", max(status_times))
print("Poses:", min(poses), "to", max(poses))

print("\nLOCALISATION STATUS COUNTS")
print("-" * 50)

for status, count in Counter(
    s["status"] for s in statuses
).items():
    print(status, count)

print("\nSLAM CONSISTENCY COUNTS")
print("-" * 50)

print(Counter(
    s.get("slam_consistent") for s in statuses
))

print("\nFINAL RECORDED MAP")
print("-" * 50)

info = maps[-1].info

print("Width:", info.width)
print("Height:", info.height)
print("Resolution:", info.resolution)
print("Origin X:", info.origin.position.x)
print("Origin Y:", info.origin.position.y)

from bisect import bisect_left
import numpy as np

scan_times = sorted(scans)
time_differences = []

for status in statuses:

    if status["status"] != "RELIABLE":
        continue

    if status.get("slam_consistent") is not True:
        continue

    t = status["stamp"]

    if not min(scan_times) <= t <= max(scan_times):
        continue

    index = bisect_left(scan_times, t)

    candidates = scan_times[
        max(0, index - 1):index + 1
    ]

    nearest_scan = min(
        candidates,
        key=lambda s: abs(s - t)
    )

    difference = abs(nearest_scan - t)

    time_differences.append(difference)


print("\nTIMESTAMP SYNCHRONISATION")
print("-" * 50)

print("Eligible statuses:", len(time_differences))

if time_differences:
    print("Mean difference:", np.mean(time_differences))
    print("Maximum difference:", max(time_differences))

    print(
        "Matches within 0.05 s:",
        sum(d <= 0.05 for d in time_differences)
    )

    print(
        "Matches within 0.10 s:",
        sum(d <= 0.10 for d in time_differences)
    )

import matplotlib.pyplot as plt
from PIL import Image
import yaml

MAP_FOLDER = DATA / "scene_b"

with open(MAP_FOLDER / "map.yaml") as file:
    metadata = yaml.safe_load(file)

existing_map = np.array(
    Image.open(MAP_FOLDER / "map.pgm").convert("L")
)

resolution = metadata["resolution"]
ox, oy, _ = metadata["origin"]
height, width = existing_map.shape

recorded_map = np.array(maps[-1].data).reshape(
    info.height, info.width
)

recorded_display = np.where(
    recorded_map < 0,
    205,
    255 * (1 - recorded_map / 100)
)

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(
    existing_map,
    cmap="gray",
    vmin=0,
    vmax=255,
    origin="upper",
    extent=[
        ox,
        ox + width * resolution,
        oy,
        oy + height * resolution
    ]
)

axes[0].set_title("Existing Scene B Map")

rx = info.origin.position.x
ry = info.origin.position.y

axes[1].imshow(
    recorded_display,
    cmap="gray",
    vmin=0,
    vmax=255,
    origin="lower",
    extent=[
        rx,
        rx + info.width * info.resolution,
        ry,
        ry + info.height * info.resolution
    ]
)

axes[1].set_title("Final Recorded Scene B Map")

for ax in axes:
    ax.scatter(
        2.037, 1.282,
        color="red",
        marker="x",
        s=80,
        label="Doorway B2"
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_xlim(-2.5, 6.5)
    ax.set_ylim(-3, 3)
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    Path(__file__).parent / "map_alignment.png",
    dpi=200
)

plt.show()

reliable_statuses = [
    s for s in statuses
    if s["status"] == "RELIABLE"
    and s.get("slam_consistent") is True
    and s["stamp"] in scan_times
]

robot_x = [s["x"] for s in reliable_statuses]
robot_y = [s["y"] for s in reliable_statuses]

fig, ax = plt.subplots(figsize=(10, 6))

ax.imshow(
    existing_map,
    cmap="gray",
    vmin=0,
    vmax=255,
    origin="upper",
    extent=[
        ox,
        ox + width * resolution,
        oy,
        oy + height * resolution
    ]
)

ax.scatter(
    robot_x,
    robot_y,
    s=12,
    color="blue",
    alpha=0.6,
    label="Reliable localisation estimates"
)

ax.scatter(
    2.037, 1.282,
    color="red",
    marker="x",
    s=100,
    label="Doorway B2"
)

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_title("Recorded Observation Positions — Scene B")
ax.set_aspect("equal")
ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    Path(__file__).parent / "recorded_observations.png",
    dpi=200
)

plt.show()

import math

target_x = 0.637
target_y = 1.282

best_observation = min(
    reliable_statuses,
    key=lambda s: math.hypot(
        s["x"] - target_x,
        s["y"] - target_y
    )
)

distance = math.hypot(
    best_observation["x"] - target_x,
    best_observation["y"] - target_y
)

print("\nSELECTED RECORDED OBSERVATION")
print("-" * 50)

print("Target viewpoint:", (target_x, target_y))

print("Recorded robot position:", (
    best_observation["x"],
    best_observation["y"]
))

print("Distance from target:", distance)
print("Timestamp:", best_observation["stamp"])
print("Orientation:", best_observation["theta"])
print("Localisation status:", best_observation["status"])
print("Pose uncertainty:", best_observation["sigma_xy"])
print("SLAM consistent:", best_observation["slam_consistent"])

selected_scan = None

with AnyReader([BAG]) as reader:

    connections = [
        c for c in reader.connections
        if c.topic == "/scan"
    ]

    for connection, timestamp, rawdata in reader.messages(
        connections=connections
    ):

        msg = reader.deserialize(
            rawdata, connection.msgtype
        )

        if abs(
            stamp(msg.header) - best_observation["stamp"]
        ) < 1e-6:

            selected_scan = msg
            break


if selected_scan is None:
    raise RuntimeError("Matching LiDAR scan not found")


ranges = np.array(selected_scan.ranges)

valid = (
    np.isfinite(ranges)
    & (ranges >= selected_scan.range_min)
    & (ranges <= selected_scan.range_max)
)

print("\nSELECTED LIDAR SCAN")
print("-" * 50)

print("Timestamp:", stamp(selected_scan.header))
print("Sensor frame:", selected_scan.header.frame_id)
print("Total measurements:", len(ranges))
print("Valid measurements:", np.sum(valid))
print("Angle increment:", selected_scan.angle_increment)

if np.any(valid):
    print("Minimum valid range:", np.min(ranges[valid]))
    print("Maximum valid range:", np.max(ranges[valid]))

# Robot pose in map coordinates
robot_x = best_observation["x"]
robot_y = best_observation["y"]
theta = best_observation["theta"]

# LiDAR mounting offset relative to base_link
lidar_offset_x = -0.064

# LiDAR pose in map coordinates
lidar_x = robot_x + lidar_offset_x * math.cos(theta)
lidar_y = robot_y + lidar_offset_x * math.sin(theta)
lidar_pose = (lidar_x, lidar_y, theta)

# Convert LiDAR ranges into Cartesian coordinates
angles = (
    selected_scan.angle_min
    + np.arange(len(ranges)) * selected_scan.angle_increment
)

scan_x = ranges[valid] * np.cos(angles[valid])
scan_y = ranges[valid] * np.sin(angles[valid])

# Transform LiDAR points into map coordinates
map_x = (
    lidar_x
    + np.cos(theta) * scan_x
    - np.sin(theta) * scan_y
)

map_y = (
    lidar_y
    + np.sin(theta) * scan_x
    + np.cos(theta) * scan_y
)

print("\nLIDAR POSE")
print("-" * 50)
print("Robot pose:", (robot_x, robot_y, theta))
print("LiDAR pose:", lidar_pose)

# Visualise LiDAR points over the occupancy map
fig, ax = plt.subplots(figsize=(10, 7))

ax.imshow(
    existing_map,
    cmap="gray",
    vmin=0,
    vmax=255,
    origin="upper",
    extent=[
        ox,
        ox + width * resolution,
        oy,
        oy + height * resolution
    ]
)

ax.scatter(
    map_x, map_y,
    s=10,
    color="blue",
    alpha=0.7,
    label="Recorded LiDAR points"
)

ax.scatter(
    robot_x, robot_y,
    color="green",
    s=80,
    label="Robot position"
)

ax.scatter(
    [2.037, 2.037],
    [1.032, 1.532],
    color="orange",
    s=80,
    marker="x",
    label="Expected doorway boundaries"
)

ax.scatter(
    2.037, 1.282,
    color="red",
    marker="x",
    s=80,
    label="Doorway B2"
)

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_title("Recorded LiDAR Measurements — Doorway B2")
ax.set_aspect("equal")
ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    Path(__file__).parent / "recorded_lidar_alignment.png",
    dpi=200
)

plt.show()

from markov_loc.grid_map import GridMap
from passage_pipeline import assess_detected_passages
from reinspection import reassess_from_scan

# Load the existing Scene B occupancy map
grid = GridMap.from_yaml(MAP_FOLDER / "map.yaml")

# Retrieve the initial passage assessments
passages = assess_detected_passages(
    map_folder=MAP_FOLDER,
    loc_status="RELIABLE"
)

# Select doorway B2 (detected as P1)
passage = next(
    p for p in passages
    if p["doorway_id"] == "P1"
)

print("\nINITIAL MAP ASSESSMENT")
print("-" * 50)

for key, value in passage.items():
    print(f"{key}: {value}")

# Reassess using the recorded LiDAR scan
result = reassess_from_scan(
    passage=passage,
    grid=grid,
    ranges=ranges,
    angle_min=selected_scan.angle_min,
    angle_increment=selected_scan.angle_increment,
    lidar_pose=lidar_pose,
    loc_status=best_observation["status"],
    range_min=selected_scan.range_min,
    range_max=selected_scan.range_max,
    pose_sigma_xy=best_observation["sigma_xy"],
    slam_consistent=best_observation["slam_consistent"]
)

print("\nRECORDED LIDAR REASSESSMENT")
print("-" * 50)

for key, value in result.items():
    print(f"{key}: {value}")

import csv

output = {
    "scene": "B",
    "passage_id": "B2",
    "timestamp": best_observation["stamp"],
    "true_width_m": 0.56,
    "initial_width_m": passage["estimated_width_m"],
    "initial_sigma_m": passage["sigma_m"],
    "initial_decision": passage["decision"],
    "lidar_width_m": result["lidar_width_m"],
    "fused_width_m": result["estimated_width_m"],
    "fused_sigma_m": result["sigma_m"],
    "final_decision": result["decision"],
    "viewpoint_distance_m": distance,
    "loc_status": best_observation["status"],
    "slam_consistent": best_observation["slam_consistent"]
}

with open(
    Path(__file__).parent / "reinspection_results.csv",
    "w",
    newline=""
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(output.keys())
    )
    writer.writeheader()
    writer.writerow(output)

print("\nReinspection results successfully saved.")