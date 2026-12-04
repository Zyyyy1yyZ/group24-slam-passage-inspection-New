from reinspection import reassess_from_scan


def test_localisation_gate():

    passage = {"doorway_id": "P1"}

    cases = [
    ("RELIABLE", False),
    ("AMBIGUOUS", True),
    ("LOST", True),
    ("UNKNOWN", True),
    (None, True)
    ]

    for loc_status, slam_consistent in cases:

        result = reassess_from_scan(
            passage=passage,
            grid=None,
            ranges=[],
            angle_min=0.0,
            angle_increment=0.01,
            lidar_pose=(0.0, 0.0, 0.0),
            loc_status=loc_status,
            slam_consistent=slam_consistent
        )

        assert result["decision"] == "UNVERIFIED_LOCALISATION"
        assert result["action"] == "RELOCALISE"

        print(
            f"PASS: {loc_status}, "
            f"SLAM consistent = {slam_consistent}"
        )


if __name__ == "__main__":
    test_localisation_gate()