from reinspection import reassess_passage


def test_reinspection():
    test_cases = [
        ("Safe passage", 0.56, "RELIABLE",
         "CONFIRMED_SAFE", "NO_REINSPECTION"),

        ("Unsafe passage", 0.45, "RELIABLE",
         "CONFIRMED_UNSAFE", "NO_REINSPECTION"),

        ("Borderline passage", 0.51, "RELIABLE",
         "UNCERTAIN", "REINSPECT"),

        ("Ambiguous localisation", 0.56, "AMBIGUOUS",
         "UNVERIFIED_LOCALISATION", "RELOCALISE"),

        ("Lost localisation", 0.56, "LOST",
         "UNVERIFIED_LOCALISATION", "RELOCALISE")
    ]

    for name, width, status, expected_decision, expected_action in test_cases:

        result = reassess_passage(
            doorway_id="P1",
            p_left=(1.0, -width / 2),
            p_right=(1.0, width / 2),
            loc_status=status
        )

        if result["decision"] != "UNVERIFIED_LOCALISATION":
            assert abs(result["estimated_width_m"] - width) < 1e-9, name
        else:
            assert "estimated_width_m" not in result, name
            assert "sigma_m" not in result, name
        assert result["decision"] == expected_decision, name
        assert result["action"] == expected_action, name

        print(f"PASS: {name}")

    print("\nAll 5 reinspection tests passed.")


if __name__ == "__main__":
    test_reinspection()