import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

EVALUATION = Path(__file__).resolve().parent

with open(EVALUATION / "sensitivity_lidar_metrics.csv") as file:
    rows = list(csv.DictReader(file))

labels = [
    f'{float(row["search_radius_m"]):.2f} m\n'
    f'{float(row["max_angle_deg"]):.0f}°'
    for row in rows
]

x = np.arange(len(rows))


# --------------------------------------------------
# 1. Boundary extraction success
# --------------------------------------------------

success = [
    float(row["extraction_success_pct"])
    for row in rows
]

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(x, success)

ax.bar_label(bars, fmt="%.1f%%", padding=3)

ax.set_xticks(x, labels)
ax.set_xlabel("Search radius and association angle")
ax.set_ylabel("Successful extractions (%)")
ax.set_title("LiDAR Boundary Extraction Sensitivity")
ax.set_ylim(0, 110)
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    EVALUATION / "lidar_sensitivity_extraction.png",
    dpi=300
)

plt.close(fig)


# --------------------------------------------------
# 2. Width estimation errors
# --------------------------------------------------

lidar_mae = [
    float(row["lidar_MAE_mm"])
    for row in rows
]

fused_mae = [
    float(row["fused_MAE_mm"])
    for row in rows
]

width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    x - width / 2,
    lidar_mae,
    width,
    label="LiDAR only"
)

ax.bar(
    x + width / 2,
    fused_mae,
    width,
    label="Map-LiDAR fusion"
)

ax.set_xticks(x, labels)
ax.set_xlabel("Search radius and association angle")
ax.set_ylabel("MAE (mm)")
ax.set_title("Width Estimation Sensitivity")
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    EVALUATION / "lidar_sensitivity_errors.png",
    dpi=300
)

plt.close(fig)


# --------------------------------------------------
# 3. Classification outcomes
# --------------------------------------------------

correct = np.array([
    int(row["correct_SAFE"])
    for row in rows
])

incorrect = np.array([
    int(row["false_UNSAFE"])
    for row in rows
])

uncertain = np.array([
    int(row["uncertain"])
    for row in rows
])

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    x,
    correct,
    label="Correct SAFE",
    color="seagreen"
)

ax.bar(
    x,
    incorrect,
    bottom=correct,
    label="False UNSAFE",
    color="firebrick"
)

ax.bar(
    x,
    uncertain,
    bottom=correct + incorrect,
    label="Uncertain",
    color="orange"
)

ax.set_xticks(x, labels)
ax.set_xlabel("Search radius and association angle")
ax.set_ylabel("Number of observations")
ax.set_title("Classification Sensitivity")
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    EVALUATION / "lidar_sensitivity_classification.png",
    dpi=300
)

plt.close(fig)

print("All LiDAR sensitivity graphs saved successfully.")