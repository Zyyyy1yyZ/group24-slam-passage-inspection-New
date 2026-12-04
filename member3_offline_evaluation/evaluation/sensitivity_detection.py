import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from doorway_detector import load_map
from passage_pipeline import assess_detected_passages

EVALUATION = Path(__file__).resolve().parent
DATA = EVALUATION.parent / "data"

MATCH_TOLERANCE = 0.20

SCENE_FOLDERS = {
    "A": DATA / "scene_a",
    "B": DATA / "scene_b",
    "C": DATA / "scene_c"
}

# Provisional world-to-map translations
TRANSLATIONS = {
    "A": (2.025, 0.020),
    "B": (2.037, 0.032),
    "C": (4.000, 3.000)
}

SUPPORT_VALUES = [1, 2, 3]

with open(EVALUATION / "ground_truth_positions.csv") as file:
    ground_truth = list(csv.DictReader(file))

print("Ground-truth entries loaded:", len(ground_truth))

if len(ground_truth) != 8:
    raise ValueError("Expected exactly 8 ground-truth passages.")

for scene, expected_count in {"A": 1, "B": 2, "C": 5}.items():
    count = sum(row["scene"] == scene for row in ground_truth)

    if count != expected_count:
        raise ValueError(f"Incorrect ground-truth count for Scene {scene}")

def calculate_metrics(tp, fp, fn):

    precision = tp / (tp + fp) if tp + fp else 0

    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }


results = []
matching_details = []

for support in SUPPORT_VALUES:

    print(f"\nMINIMUM SUPPORT = {support}")
    print("=" * 45)

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for scene, folder in SCENE_FOLDERS.items():

        grid, resolution, origin = load_map(folder)

        passages = assess_detected_passages(
            map_folder=folder,
            loc_status="RELIABLE",
            min_support=support
        )

        tx, ty = TRANSLATIONS[scene]

        references = [
            {
                "id": row["passage_id"],
                "x": float(row["world_x_m"]) + tx,
                "y": float(row["world_y_m"]) + ty
            }
            for row in ground_truth
            if row["scene"] == scene
        ]

        detections = []

        # Convert image coordinates to map coordinates
        for passage in passages:

            x = origin[0] + (
                passage["col"] + 0.5
            ) * resolution

            y = origin[1] + (
                grid.shape[0] - passage["row"] - 0.5
            ) * resolution

            detections.append({
                "id": passage["doorway_id"],
                "x": x,
                "y": y
            })

        # Find possible spatial matches
        possible_matches = []

        for i, detection in enumerate(detections):

            for j, reference in enumerate(references):

                distance = np.hypot(
                    detection["x"] - reference["x"],
                    detection["y"] - reference["y"]
                )

                if distance <= MATCH_TOLERANCE:

                    possible_matches.append(
                        (distance, i, j)
                    )

        # Match closest candidates first
        possible_matches.sort()

        matched_detections = set()
        matched_references = set()

        for distance, i, j in possible_matches:

            if i in matched_detections:
                continue

            if j in matched_references:
                continue

            matched_detections.add(i)
            matched_references.add(j)

            matching_details.append({
                "min_support": support,
                "scene": scene,
                "detected_id": detections[i]["id"],
                "ground_truth_id": references[j]["id"],
                "distance_m": distance
            })

        tp = len(matched_detections)
        fp = len(detections) - tp
        fn = len(references) - tp

        total_tp += tp
        total_fp += fp
        total_fn += fn

        metrics = calculate_metrics(tp, fp, fn)

        results.append({
            "min_support": support,
            "scene": scene,
            **metrics
        })

        print(f"\nScene {scene}")

        for name, value in metrics.items():

            if isinstance(value, float):
                print(f"{name}: {value:.4f}")
            else:
                print(f"{name}: {value}")

    # Aggregate across all three scenes
    overall = calculate_metrics(
        total_tp,
        total_fp,
        total_fn
    )

    results.append({
        "min_support": support,
        "scene": "Overall",
        **overall
    })

    print("\nOVERALL")

    for name, value in overall.items():

        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")


# Save sensitivity metrics
with open(
    EVALUATION / "sensitivity_detection.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)


# Save spatial matching evidence
with open(
    EVALUATION / "sensitivity_detection_matches.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "min_support",
            "scene",
            "detected_id",
            "ground_truth_id",
            "distance_m"
        ]
    )

    writer.writeheader()
    writer.writerows(matching_details)


# Plot overall sensitivity results
overall_rows = [
    row for row in results
    if row["scene"] == "Overall"
]

fig, ax = plt.subplots(figsize=(7, 4.5))

for metric in ["Precision", "Recall", "F1"]:

    ax.plot(
        SUPPORT_VALUES,
        [row[metric] for row in overall_rows],
        marker="o",
        linewidth=2,
        label=metric
    )

ax.set_xlabel("Minimum detection support")
ax.set_ylabel("Score")
ax.set_title("Passage Detection Sensitivity")
ax.set_xticks(SUPPORT_VALUES)
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    EVALUATION / "sensitivity_detection.png",
    dpi=300
)

plt.close(fig)

print("\nDetection sensitivity analysis completed.")