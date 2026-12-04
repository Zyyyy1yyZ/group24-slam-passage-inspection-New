
from markov_loc.measurement import width_from_map, DecisionPolicy, decide
import numpy as np

resolution = 0.05
threshold = 0.51

# Preliminary candidate measurements from Scene C
doorways = {
    "C1": (0.40, 0.46),
    "C2": (1.15, 1.20),
    "C3": (0.85, 0.90),
    "C4": (0.65, 0.70),
    "C5": (0.50, 0.56)
}

policy = DecisionPolicy(threshold=threshold)
errors = []

for name, (measured, actual) in doorways.items():
    estimate = width_from_map(measured, resolution)
    decision, reason = decide(
        estimate, policy, loc_status="RELIABLE"
    )

    if decision == "UNCERTAIN":
        action = "REINSPECT"
    elif decision == "UNVERIFIED_LOCALISATION":
        action = "RELOCALISE"
    else:
        action = "NO_REINSPECTION"

    error = abs(estimate.width - actual)
    errors.append(error)

    print(f"\n{name}:")
    print(f"Measured width: {measured:.3f} m")
    print(f"Corrected width: {estimate.width:.3f} m")
    print(f"Ground truth: {actual:.3f} m")
    print(f"Decision: {decision}")
    print(f"Action: {action}")
    print(f"Absolute error: {error:.3f} m")

print(f"\nCandidate width MAE: {np.mean(errors):.3f} m")
