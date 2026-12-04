import numpy as np

from markov_loc.grid_map import GridMap
from markov_loc.localiser import MarkovLocaliser
from reinspection_workflow import plan_reinspection


def test_unavailable_viewpoints():

    # Create a map with only a small accessible area
    occupied = np.ones((100, 100), dtype=bool)
    occupied[10:30, 10:30] = False

    grid = GridMap(
        occupied, ~occupied, 0.05, (0.0, 0.0, 0.0)
    )

    loc = MarkovLocaliser(grid)

    passage = {
        "doorway_id": "P1",
        "row": 50,
        "col": 50,
        "orientation": "vertical",
        "measured_width_m": 0.50,
        "decision": "UNCERTAIN",
        "action": "REINSPECT"
    }

    result = plan_reinspection(
        loc=loc,
        passage=passage,
        robot_position=(1.0, 1.0),
        attempts=0
    )

    assert result["action"] == "STOP_REINSPECTION"
    assert result["decision"] == "UNCERTAIN"
    assert "target_viewpoint" not in result

    print("PASS: No accessible viewpoint; reinspection stopped")
    print("PASS: Passage remains uncertain")


if __name__ == "__main__":
    test_unavailable_viewpoints()