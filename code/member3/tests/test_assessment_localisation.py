from passage_interface import assess_passage
from reinspection import reassess_passage


def test_assessment_localisation():

    cases = [
        ("RELIABLE", "CONFIRMED_SAFE", "NO_REINSPECTION"),
        ("DEGRADED", "UNCERTAIN", "REINSPECT"),
        ("AMBIGUOUS", "UNVERIFIED_LOCALISATION", "RELOCALISE"),
        ("LOST", "UNVERIFIED_LOCALISATION", "RELOCALISE"),
        ("UNKNOWN", "UNVERIFIED_LOCALISATION", "RELOCALISE"),
        (None, "UNVERIFIED_LOCALISATION", "RELOCALISE")
    ]

    for status, decision, action in cases:

        map_result = assess_passage(
            doorway_id="P1",
            measured_width=0.51,
            resolution=0.05,
            loc_status=status
        )

        lidar_result = reassess_passage(
            doorway_id="P1",
            p_left=(1.0, -0.28),
            p_right=(1.0, 0.28),
            loc_status=status
        )

        for source, result in (
            ("Map", map_result),
            ("LiDAR", lidar_result)
        ):
            print(f"\nSource: {source}")
            print(f"Localisation: {status}")
            print(f"Expected decision: {decision}")
            print(f"Actual decision: {result['decision']}")
            print(f"Actual action: {result['action']}")
            print(f"Reason: {result['reason']}")

            assert result["decision"] == decision, (
                f"{source}: incorrect decision for {status}"
            )

            assert result["action"] == action, (
                f"{source}: incorrect action for {status}"
            )

        print(f"PASS: Consistent assessment policy ({status})")


if __name__ == "__main__":
    test_assessment_localisation()