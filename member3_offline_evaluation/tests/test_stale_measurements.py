import numpy as np

from markov_loc.grid_map import GridMap
from reinspection_workflow import complete_reinspection


def test_stale_measurements():

    occupied = np.zeros((100, 100), dtype=bool)
    grid = GridMap(
        occupied, ~occupied, 0.05, (0.0, 0.0, 0.0)
    )

    passage = {
        "doorway_id": "P1",
        "row": 50,
        "col": 50,
        "orientation": "vertical",
        "measured_width_m": 0.50,
        "estimated_width_m": 0.55,
        "sigma_m": 0.02,
        "measurement_source": "map_lidar_fusion",
        "decision": "UNCERTAIN",
        "action": "REINSPECT"
    }

    cases = [
        ("AMBIGUOUS", "UNVERIFIED_LOCALISATION", "RELOCALISE"),
        ("RELIABLE", "UNCERTAIN", "REINSPECT")
    ]

    for status, decision, action in cases:

        result = complete_reinspection(
            passage=passage,
            grid=grid,
            ranges=np.full(360, np.inf),
            angle_min=-np.pi,
            angle_increment=np.deg2rad(1.0),
            lidar_pose=(1.5, 2.475, 0.0),
            loc_status=status,
            slam_consistent=True,
            attempts=0
        )

        # Verify outdated measurements are removed
        assert "estimated_width_m" not in result
        assert "sigma_m" not in result
        assert "measurement_source" not in result

        # Verify original geometry is preserved
        assert result["measured_width_m"] == 0.50
        assert result["doorway_id"] == "P1"
        assert result["row"] == 50
        assert result["col"] == 50

        # Verify current decision and action
        assert result["decision"] == decision
        assert result["action"] == action

        print(f"PASS: Stale measurements removed ({status})")


if __name__ == "__main__":
    test_stale_measurements()