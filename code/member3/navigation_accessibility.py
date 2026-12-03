import numpy as np
from collections import deque
from scipy.ndimage import distance_transform_edt

def reachable_cells(
    grid,
    robot_position,
    passage,
    jamb_a,
    jamb_b,
    min_clearance=0.25
):
    # Calculate distance from occupied and unknown cells
    clearance = distance_transform_edt(
        grid.free
    ) * grid.resolution

    # Retain cells with sufficient clearance
    traversable = grid.free & (clearance >= min_clearance)

    # Calculate passage centre
    centre = (jamb_a + jamb_b) / 2

    # Restrict navigation to the robot's side
    rows, cols = np.indices(grid.free.shape)
    x, y = grid.cell_to_world(rows, cols)

    if passage["orientation"] == "vertical":
        robot_side = robot_position[0] - centre[0]
        cell_side = x - centre[0]
    else:
        robot_side = robot_position[1] - centre[1]
        cell_side = y - centre[1]

    traversable &= (
        (robot_side * cell_side > 0)
        & (np.abs(cell_side) > 1e-6)
    )

    # Convert robot position into grid coordinates
    row, col = grid.world_to_cell(*robot_position)
    row, col = int(row), int(col)

    visited = np.zeros(grid.free.shape, dtype=bool)

    if not grid.in_bounds(row, col):
        return visited

    if not traversable[row, col]:
        return visited

    # Breadth-first search
    queue = deque([(row, col)])
    visited[row, col] = True

    directions = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1)
    ]

    while queue:
        r, c = queue.popleft()

        for dr, dc in directions:
            nr = r + dr
            nc = c + dc

            if not grid.in_bounds(nr, nc):
                continue

            if traversable[nr, nc] and not visited[nr, nc]:
                visited[nr, nc] = True
                queue.append((nr, nc))

    return visited