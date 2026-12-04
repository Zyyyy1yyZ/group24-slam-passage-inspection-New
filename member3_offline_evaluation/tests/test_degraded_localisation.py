from reinspection import reassess_passage


def test_degraded_localisation():

    cases = [
        (0.56, "DEGRADED", "UNCERTAIN", "REINSPECT"),
        (0.48, "DEGRADED", "UNCERTAIN", "REINSPECT"),
        (0.90, "DEGRADED", "CONFIRMED_SAFE", "NO_REINSPECTION"),
        (0.35, "DEGRADED", "CONFIRMED_UNSAFE", "NO_REINSPECTION"),
        (0.56, "RELIABLE", "CONFIRMED_SAFE", "NO_REINSPECTION")
    ]

    for width, status, decision, action in cases:

        result = reassess_passage(
            doorway_id="P1",
            p_left=(1.0, -width / 2),
            p_right=(1.0, width / 2),
            loc_status=status
        )

        assert result["decision"] == decision
        assert result["action"] == action

        print(f"PASS: {width} m, {status} -> {decision}")


if __name__ == "__main__":
    test_degraded_localisation()