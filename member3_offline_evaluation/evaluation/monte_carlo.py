import csv
from pathlib import Path
import numpy as np

from markov_loc.measurement import (
    WidthEstimate,
    width_from_map,
    width_from_scan_points,
    fuse,
    DecisionPolicy,
    decide
)

EVALUATION = Path(__file__).resolve().parent

# Experimental configuration
THRESHOLD = 0.51
RESOLUTION = 0.05
TRIALS = 300
TRUE_WIDTHS = np.arange(47, 56) / 100
SIGMA_RANGE = 0.01
BEAM_STEP = np.deg2rad(1.0)

rng = np.random.default_rng(42)

policy = DecisionPolicy(threshold=THRESHOLD)

conditions = {
    "Nominal": 0.0,
    "Map overestimation": 0.02,
    "Map underestimation": -0.02
}

results = []


def fixed_threshold(width):
    return "SAFE" if width >= THRESHOLD else "UNSAFE"


def uncertainty_decision(estimate):
    decision, reason = decide(
        estimate,
        policy,
        loc_status="RELIABLE"
    )

    return {
        "CONFIRMED_SAFE": "SAFE",
        "CONFIRMED_UNSAFE": "UNSAFE",
        "UNCERTAIN": "UNCERTAIN"
    }[decision]


def simulate_map(true_width, residual_bias):
    # Independent quantisation errors at both boundaries
    edge_errors = rng.uniform(
        -RESOLUTION / 2,
        RESOLUTION / 2,
        size=2
    )

    quantisation_error = edge_errors[1] - edge_errors[0]

    # Include systematic map inflation
    raw_width = (
        true_width
        - RESOLUTION
        + quantisation_error
        + residual_bias
    )

    return raw_width


def simulate_lidar(true_width):
    # Hypothetical observation geometry
    distance = rng.uniform(0.6, 1.4)

    lateral_offset = rng.uniform(-0.5, 0.5)

    p_left = np.array([
        distance,
        -true_width / 2 - lateral_offset
    ])

    p_right = np.array([
        distance,
        true_width / 2 - lateral_offset
    ])

    # Obtain uncertainty from the existing sensor model
    geometry = width_from_scan_points(
        p_left,
        p_right,
        sigma_range=SIGMA_RANGE,
        beam_step=BEAM_STEP
    )

    # Symmetric range measurement error
    sensor_error = rng.normal(
        0,
        geometry.sigma
    )

    # One-sided edge sampling error
    edge_error = rng.uniform(
        0,
        geometry.overestimate_max
    )

    measured_width = (
        true_width + sensor_error + edge_error
    )

    return WidthEstimate(
        width=measured_width,
        sigma=geometry.sigma,
        budget=geometry.budget.copy(),
        overestimate_max=geometry.overestimate_max
    )


# Run Monte Carlo trials
for condition, residual_bias in conditions.items():

    print(f"Running: {condition}")

    for true_width in TRUE_WIDTHS:

        expected = fixed_threshold(true_width)

        for trial in range(TRIALS):

            raw_width = simulate_map(
                true_width,
                residual_bias
            )

            map_estimate = width_from_map(
                raw_width,
                RESOLUTION
            )

            # M1: Raw map measurement
            m1_width = raw_width
            m1_decision = fixed_threshold(m1_width)

            # M2: Corrected map measurement
            m2_width = map_estimate.width
            m2_decision = fixed_threshold(m2_width)

            # M3: Uncertainty-aware assessment
            m3_width = map_estimate.width
            m3_decision = uncertainty_decision(
                map_estimate
            )

            # Generate potential LiDAR observation
            lidar_estimate = simulate_lidar(true_width)

            # M4: Reinspect only when uncertain
            m4_estimate = map_estimate
            m4_decision = m3_decision
            reinspected = False

            if m3_decision == "UNCERTAIN":

                reinspected = True

                m4_estimate = fuse([
                    map_estimate,
                    lidar_estimate
                ])

                m4_decision = uncertainty_decision(
                    m4_estimate
                )

            comparisons = {
                "M1": (m1_width, m1_decision, False),
                "M2": (m2_width, m2_decision, False),
                "M3": (m3_width, m3_decision, False),
                "M4": (
                    m4_estimate.width,
                    m4_decision,
                    reinspected
                )
            }

            for method, values in comparisons.items():

                width, decision, reinspection = values

                results.append({
                    "condition": condition,
                    "true_width_m": true_width,
                    "trial": trial + 1,
                    "method": method,
                    "estimated_width_m": width,
                    "expected_class": expected,
                    "decision": decision,
                    "reinspected": reinspection
                })


# Calculate evaluation metrics
def calculate_metrics(rows):

    total = len(rows)

    errors = np.array([
        row["estimated_width_m"] - row["true_width_m"]
        for row in rows
    ])

    unsafe_total = sum(
        row["expected_class"] == "UNSAFE"
        for row in rows
    )

    safe_total = sum(
        row["expected_class"] == "SAFE"
        for row in rows
    )

    false_safe = sum(
        row["decision"] == "SAFE"
        and row["expected_class"] == "UNSAFE"
        for row in rows
    )

    false_unsafe = sum(
        row["decision"] == "UNSAFE"
        and row["expected_class"] == "SAFE"
        for row in rows
    )

    uncertain = sum(
        row["decision"] == "UNCERTAIN"
        for row in rows
    )

    correct = sum(
        row["decision"] == row["expected_class"]
        for row in rows
    )

    reinspections = sum(
        row["reinspected"]
        for row in rows
    )

    return {
        "Total": total,
        "MAE_mm": np.mean(np.abs(errors)) * 1000,
        "RMSE_mm": np.sqrt(np.mean(errors**2)) * 1000,
        "False_SAFE": false_safe,
        "False_UNSAFE": false_unsafe,
        "False_SAFE_rate_pct": 100 * false_safe / unsafe_total,
        "False_UNSAFE_rate_pct": 100 * false_unsafe / safe_total,
        "Uncertain": uncertain,
        "Correct": correct,
        "Accuracy_pct": 100 * correct / total,
        "Coverage_pct": 100 * (total - uncertain) / total,
        "Reinspections": reinspections,
        "Reinspection_rate_pct": 100 * reinspections / total
    }


# Summarise results by condition and method
summary = []

for condition in conditions:

    print(f"\n{condition}")
    print("=" * 45)

    for method in ["M1", "M2", "M3", "M4"]:

        rows = [
            row for row in results
            if row["condition"] == condition
            and row["method"] == method
        ]

        metrics = calculate_metrics(rows)

        summary.append({
            "condition": condition,
            "method": method,
            **metrics
        })

        print(f"\n{method}")

        for name, value in metrics.items():
            if isinstance(value, (float, np.floating)):
                print(f"{name}: {value:.2f}")
            else:
                print(f"{name}: {value}")


# Save individual trial results
with open(
    EVALUATION / "monte_carlo_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)


# Save summary metrics
with open(
    EVALUATION / "monte_carlo_metrics.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)

print("\nMonte Carlo experiment successfully completed.")