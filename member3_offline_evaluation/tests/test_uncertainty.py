
from markov_loc.measurement import width_from_map, DecisionPolicy, decide

# Scene B measurements from Stage 1
resolution = 0.05
threshold = 0.51

doorways = {
    "Upper": 0.50,
    "Lower": 0.40
}

policy = DecisionPolicy(threshold=threshold)

for name, width in doorways.items():
    estimate = width_from_map(width, resolution)
    status, reason = decide(estimate, policy, loc_status="AMBIGUOUS")
    
    print(f"\n{name} doorway:")
    print(f"Corrected width: {estimate.width:.3f} m")
    print(f"Uncertainty: {estimate.sigma:.3f} m")
    print(f"Decision: {status}")
    print(f"Reason: {reason}")
    if status == "UNCERTAIN":
        action = "REINSPECT"
    elif status == "UNVERIFIED_LOCALISATION":
        action = "RELOCALISE"
    else:
        action = "NO_REINSPECTION"

    print(f"Next action: {action}")
