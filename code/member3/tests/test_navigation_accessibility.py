import numpy as np
from markov_loc.grid_map import GridMap
from navigation_accessibility import reachable_cells


def test_blocked_route():

    occupied = np.zeros((40, 40), dtype=bool)

    # Create a wall separating two regions
    occupied[:, 20] = True

    free = ~occupied

    grid = GridMap(
        occupied=occupied,
        free=free,
        resolution=0.05,
        origin=(0.0, 0.0)
    )

    robot_position = (0.5, 1.0)

    passage = {"orientation": "horizontal"}

    jamb_a = np.array([0.5, 1.8])
    jamb_b = np.array([1.0, 1.8])

    reachable = reachable_cells(
        grid,
        robot_position,
        passage,
        jamb_a,
        jamb_b
    )

    # Accessible position
    row, col = grid.world_to_cell(0.7, 1.0)
    assert reachable[row, col]

    print("PASS: Accessible position accepted")

    # Inaccessible position behind the wall
    row, col = grid.world_to_cell(1.5, 1.0)
    assert not reachable[row, col]

    print("PASS: Blocked position rejected")


if __name__ == "__main__":
    test_blocked_route()