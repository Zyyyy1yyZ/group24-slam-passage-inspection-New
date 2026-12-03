
from markov_loc.measurement import (
    width_from_map,
    DecisionPolicy,
    decide
)

def assess_passage(doorway_id, measured_width, resolution,
                   loc_status="RELIABLE", threshold=0.51):

    estimate = width_from_map(measured_width, resolution)
    policy = DecisionPolicy(threshold=threshold)

    # Reject unreliable or unrecognised localisation
    if loc_status not in ("RELIABLE", "DEGRADED"):
        decision = "UNVERIFIED_LOCALISATION"
        reason = "Unreliable or unrecognised localisation status"

    else:
        decision, reason = decide(
            estimate,
            policy,
            loc_status=loc_status
        )

    # Conservative policy for degraded localisation
    if loc_status == "DEGRADED":
        if abs(estimate.width - threshold) <= 0.10:
            decision = "UNCERTAIN"
            reason = (
                "Degraded localisation near clearance threshold; "
                "additional inspection required"
            )

    if decision == "UNCERTAIN":
        action = "REINSPECT"
    elif decision == "UNVERIFIED_LOCALISATION":
        action = "RELOCALISE"
    else:
        action = "NO_REINSPECTION"

    return {
        "doorway_id": doorway_id,
        "measured_width_m": measured_width,
        "estimated_width_m": estimate.width,
        "sigma_m": estimate.sigma,
        "decision": decision,
        "action": action,
        "reason": reason
    }


if __name__ == "__main__":
    result = assess_passage(
        doorway_id="B2",
        measured_width=0.50,
        resolution=0.05
    )

    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    test_passages = {
        "B2": 0.50,
        "C1": 0.40,
        "C2": 1.15,
        "C3": 0.85,
        "C4": 0.65,
        "C5": 0.50
    }

    for doorway_id, measured_width in test_passages.items():
        result = assess_passage(
            doorway_id=doorway_id,
            measured_width=measured_width,
            resolution=0.05,
            loc_status="RELIABLE"
        )

        print(
            f"{result['doorway_id']}: "
            f"{result['decision']} -> {result['action']}"
        )

