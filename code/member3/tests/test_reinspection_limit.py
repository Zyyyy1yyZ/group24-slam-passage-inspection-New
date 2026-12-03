from reinspection import apply_reinspection_limit


def test_reinspection_limit():

    uncertain = {
        "doorway_id": "P1",
        "decision": "UNCERTAIN",
        "action": "REINSPECT"
    }

    # Below maximum attempts
    result = apply_reinspection_limit(uncertain, 2)

    assert result["action"] == "REINSPECT"

    print("PASS: Reinspection continues below limit")

    # Maximum attempts reached
    result = apply_reinspection_limit(uncertain, 3)

    assert result["action"] == "STOP_REINSPECTION"
    assert result["decision"] == "UNCERTAIN"

    print("PASS: Reinspection stops at maximum attempts")

    # Confirmed decisions remain unchanged
    for decision in ("CONFIRMED_SAFE", "CONFIRMED_UNSAFE"):

        confirmed = {
            "doorway_id": "P1",
            "decision": decision,
            "action": "NO_REINSPECTION"
        }

        result = apply_reinspection_limit(confirmed, 3)

        assert result["action"] == "NO_REINSPECTION"
        assert result["decision"] == decision

    print("PASS: Confirmed decisions remain unchanged")

    # Unreliable localisation
    unverified = {
        "doorway_id": "P1",
        "decision": "UNVERIFIED_LOCALISATION",
        "action": "RELOCALISE"
    }

    result = apply_reinspection_limit(unverified, 3)

    assert result["action"] == "RELOCALISE"

    print("PASS: Relocalisation remains available")

def apply_reinspection_limit(
    result,
    attempts,
    max_attempts=3
    ):
    result = result.copy()

    result["reinspection_attempts"] = attempts
    result["max_reinspection_attempts"] = max_attempts

    if (
        result["action"] == "REINSPECT"
        and attempts >= max_attempts
    ):
        result["action"] = "STOP_REINSPECTION"
        result["reason"] = (
            "Maximum reinspection attempts reached; "
            "passage remains uncertain"
        )

    return result

if __name__ == "__main__":
    test_reinspection_limit()