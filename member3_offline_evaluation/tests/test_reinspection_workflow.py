import numpy as np

from markov_loc.grid_map import GridMap
from markov_loc.localiser import MarkovLocaliser

from viewpoint_selection import passage_boundaries

from reinspection_workflow import (
    plan_reinspection,
    complete_reinspection
)


def test_workflow():

    # Create a synthetic map
    occupied = np.zeros((100, 100), dtype=bool)
    free = ~occupied

    grid = GridMap(
        occupied, free, 0.05, (0.0, 0.0, 0.0)
    )

    loc = MarkovLocaliser(grid)

    # Initial uncertain passage
    passage = {
        "doorway_id": "P1",
        "row": 50,
        "col": 50,
        "orientation": "vertical",
        "measured_width_m": 0.50,
        "decision": "UNCERTAIN",
        "action": "REINSPECT"
    }

    jamb_a, jamb_b = passage_boundaries(passage, grid)
    centre = (jamb_a + jamb_b) / 2

    robot_position = (
        centre[0] - 1.0,
        centre[1]
    )

    # Test viewpoint planning
    plan = plan_reinspection(
        loc=loc,
        passage=passage,
        robot_position=robot_position,
        attempts=0
    )

    assert plan["action"] == "NAVIGATE_TO_VIEWPOINT"
    assert "target_viewpoint" in plan

    print("PASS: Reinspection viewpoint selected")
    print("Target:", plan["target_viewpoint"])

    # Create a synthetic LiDAR scan
    angle_min = -np.pi
    angle_increment = np.deg2rad(1.0)
    ranges = np.full(360, np.inf)

    lidar_pose = (
        centre[0] - 1.0,
        centre[1],
        0.0
    )

    for point in [(1.0, -0.28), (1.0, 0.28)]:

        angle = np.arctan2(point[1], point[0])
        distance = np.linalg.norm(point)

        index = int(round(
            (angle - angle_min) / angle_increment
        ))

        ranges[index] = distance

    # Test successful scan reassessment
    result = complete_reinspection(
        passage=passage,
        grid=grid,
        ranges=ranges,
        angle_min=angle_min,
        angle_increment=angle_increment,
        lidar_pose=lidar_pose,
        loc_status="RELIABLE",
        slam_consistent=True,
        attempts=0
    )

    assert result["decision"] == "CONFIRMED_SAFE"
    assert result["action"] == "NO_REINSPECTION"
    assert result["reinspection_attempts"] == 1
    assert result["measurement_source"] == "map_lidar_fusion"

    print("PASS: Successful reinspection and fusion")

    # Test unsuccessful final inspection
    result = complete_reinspection(
        passage=passage,
        grid=grid,
        ranges=np.full(360, np.inf),
        angle_min=angle_min,
        angle_increment=angle_increment,
        lidar_pose=lidar_pose,
        loc_status="RELIABLE",
        slam_consistent=True,
        attempts=2
    )

    assert result["decision"] == "UNCERTAIN"
    assert result["action"] == "STOP_REINSPECTION"
    assert result["reinspection_attempts"] == 3

    print("PASS: Unsuccessful reinspection stops at limit")

    # Test planning after maximum attempts
    result = plan_reinspection(
        loc=loc,
        passage=passage,
        robot_position=robot_position,
        attempts=3
    )

    assert result["action"] == "STOP_REINSPECTION"

    print("PASS: No further viewpoint planned after limit")


if __name__ == "__main__":
    test_workflow()