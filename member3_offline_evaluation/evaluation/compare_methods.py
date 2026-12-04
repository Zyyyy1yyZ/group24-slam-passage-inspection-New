import csv
import math
from pathlib import Path
from passage_pipeline import assess_detected_passages

EVALUATION = Path(__file__).resolve().parent
DATA = EVALUATION.parent / "data"

THRESHOLD = 0.51

SCENE_FOLDERS = {
    "A": DATA / "scene_a",
    "B": DATA / "scene_b",
    "C": DATA / "scene_c"
}

# Load ground truth
with open(EVALUATION / "ground_truth.csv") as file:
    ground_truth = {
        (row["scene"], row["passage_id"]): row
        for row in csv.DictReader(file)
    }

# Load passage correspondence
with open(EVALUATION / "passage_matching.csv") as file:
    matching = {
        (row["scene"], row["detected_id"]): row["ground_truth_id"]
        for row in csv.DictReader(file)
    }


def fixed_threshold(width):
    return "SAFE" if width >= THRESHOLD else "UNSAFE"


def calculate_metrics(results):
    errors = [
        row["estimated_width"] - row["true_width"]
        for row in results
    ]

    mae = sum(abs(e) for e in errors) / len(errors)

    rmse = math.sqrt(
        sum(e ** 2 for e in errors) / len(errors)
    )

    false_safe = sum(
        row["decision"] == "SAFE"
        and row["expected_class"] == "UNSAFE"
        for row in results
    )

    false_unsafe = sum(
        row["decision"] == "UNSAFE"
        and row["expected_class"] == "SAFE"
        for row in results
    )

    uncertain = sum(
        row["decision"] == "UNCERTAIN"
        for row in results
    )

    correct = sum(
        row["decision"] == row["expected_class"]
        for row in results
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "False SAFE": false_safe,
        "False UNSAFE": false_unsafe,
        "Uncertain": uncertain,
        "Correct": correct,
        "Total": len(results)
    }


methods = {
    "M1": [],
    "M2": [],
    "M3": []
}

matched_passages = set()

for scene, folder in SCENE_FOLDERS.items():

    passages = assess_detected_passages(
        map_folder=folder,
        loc_status="RELIABLE"
    )

    for passage in passages:

        detected_id = passage["doorway_id"]
        true_id = matching[(scene, detected_id)]
        truth_key = (scene, true_id)

        if truth_key in matched_passages:
            raise ValueError(f"Duplicate match: {truth_key}")

        matched_passages.add(truth_key)

        truth = ground_truth[truth_key]

        true_width = float(truth["true_width_m"])
        expected = truth["expected_class"]

        raw = passage["measured_width_m"]
        corrected = passage["estimated_width_m"]

        uncertainty_decision = {
            "CONFIRMED_SAFE": "SAFE",
            "CONFIRMED_UNSAFE": "UNSAFE",
            "UNCERTAIN": "UNCERTAIN"
        }[passage["decision"]]

        comparisons = {
            "M1": (raw, fixed_threshold(raw)),
            "M2": (corrected, fixed_threshold(corrected)),
            "M3": (corrected, uncertainty_decision)
        }

        for method, (width, decision) in comparisons.items():

            methods[method].append({
                "scene": scene,
                "passage_id": true_id,
                "true_width": true_width,
                "estimated_width": width,
                "expected_class": expected,
                "decision": decision
            })


# Check that every ground truth passage was matched
if matched_passages != set(ground_truth):
    raise ValueError("Some ground truth passages were not matched.")

# M4: Uncertainty-aware assessment with recorded LiDAR reassessment

with open(EVALUATION / "reinspection_results.csv") as file:
    reinspection_results = {
        (row["scene"], row["passage_id"]): row
        for row in csv.DictReader(file)
    }

methods["M4"] = []

for row in methods["M3"]:
    updated_row = row.copy()
    key = (row["scene"], row["passage_id"])

    if row["decision"] == "UNCERTAIN" and key in reinspection_results:
        reassessment = reinspection_results[key]

        updated_row["estimated_width"] = float(
            reassessment["fused_width_m"]
        )

        updated_row["decision"] = {
            "CONFIRMED_SAFE": "SAFE",
            "CONFIRMED_UNSAFE": "UNSAFE",
            "UNCERTAIN": "UNCERTAIN"
        }[reassessment["final_decision"]]

    methods["M4"].append(updated_row)
# Display comparison results
for method, results in methods.items():

    metrics = calculate_metrics(results)

    print(f"\n{method}")
    print("-" * 40)

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f} m")
        else:
            print(f"{name}: {value}")

# Export individual passage results
with open(
    EVALUATION / "comparison_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "method",
            "scene",
            "passage_id",
            "true_width",
            "estimated_width",
            "expected_class",
            "decision"
        ]
    )

    writer.writeheader()

    for method, results in methods.items():
        for result in results:
            writer.writerow({
                "method": method,
                **result
            })


# Export overall performance metrics
with open(
    EVALUATION / "comparison_metrics.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "method",
            "MAE",
            "RMSE",
            "False SAFE",
            "False UNSAFE",
            "Uncertain",
            "Correct",
            "Total"
        ]
    )

    writer.writeheader()

    for method, results in methods.items():
        writer.writerow({
            "method": method,
            **calculate_metrics(results)
        })

print("\nComparison results successfully saved.")