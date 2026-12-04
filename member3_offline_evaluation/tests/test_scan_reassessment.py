import numpy as np

from markov_loc.grid_map import GridMap
from reinspection import reassess_from_scan
from viewpoint_selection import passage_boundaries


def test_scan_reassessment():

    # Create a synthetic occupancy grid
    occupied = np.zeros((100, 100), dtype=bool)
    free = ~occupied

    grid = GridMap(
        occupied,
        free,
        0.05,
        (0.0, 0.0, 0.0)
    )

    # Initial uncertain passage
    passage = {
        "doorway_id": "P1",
        "row": 50,
        "col": 50,
        "orientation": "vertical",
        "measured_width_m": 0.50
    }

    jamb_a, jamb_b = passage_boundaries(passage, grid)
    centre = (jamb_a + jamb_b) / 2

    # Simulated LiDAR position
    lidar_pose = (
        centre[0] - 1.0,
        centre[1],
        0.0
    )

    # Generate synthetic scan of a 0.56 m passage
    angle_min = -np.pi
    angle_increment = np.deg2rad(1.0)

    ranges = np.full(360, np.inf)

    for point in [(1.0, -0.28), (1.0, 0.28)]:

        angle = np.arctan2(point[1], point[0])
        distance = np.linalg.norm(point)

        index = int(round(
            (angle - angle_min) / angle_increment
        ))

        ranges[index] = distance

    result = reassess_from_scan(
        passage,
        grid,
        ranges,
        angle_min,
        angle_increment,
        lidar_pose,
        loc_status="RELIABLE"
    )

    for key, value in result.items():
        print(f"{key}: {value}")

    assert result["decision"] == "CONFIRMED_SAFE"
    assert result["action"] == "NO_REINSPECTION"

    print("PASS: Integrated scan reassessment")


if __name__ == "__main__":
    test_scan_reassessment()