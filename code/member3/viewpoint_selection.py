import numpy as np
from markov_loc.grid_map import GridMap
from markov_loc.localiser import MarkovLocaliser
from markov_loc.localisability import score_viewpoints
from navigation_accessibility import reachable_cells


def passage_boundaries(passage, grid):

    # Convert PGM row to ROS row
    row = grid.height - 1 - passage["row"]
    col = passage["col"]

    # Convert pixel coordinates to map coordinates
    x, y = grid.cell_to_world(row, col)

    centre = np.array([x, y], dtype=float)

    half_width = passage["measured_width_m"] / 2

    # Estimate the two passage boundaries
    if passage["orientation"] == "horizontal":
        offset = np.array([half_width, 0.0])

    elif passage["orientation"] == "vertical":
        offset = np.array([0.0, half_width])

    else:
        raise ValueError("Invalid passage orientation")

    jamb_a = centre - offset
    jamb_b = centre + offset

    return jamb_a, jamb_b

def generate_candidate_viewpoints(
    jamb_a,
    jamb_b,
    distances=(0.6, 1.0, 1.4),
    angle_step=45
):
    centre = (jamb_a + jamb_b) / 2

    candidates = []

    for distance in distances:

        for angle in np.arange(0, 360, angle_step):

            theta = np.deg2rad(angle)

            x = centre[0] + distance * np.cos(theta)
            y = centre[1] + distance * np.sin(theta)

            candidates.append((float(x), float(y)))

    return candidates

def select_reinspection_viewpoint(
    loc,
    passage,
    previous_viewpoint=None,
    check_localisation=True,
    robot_position=None
):
    jamb_a, jamb_b = passage_boundaries(passage, loc.grid)

    candidates = generate_candidate_viewpoints(jamb_a, jamb_b)

    if robot_position is not None:

        candidates = filter_same_side(
            candidates,
            passage,
            jamb_a,
            jamb_b,
            robot_position
        )

        reachable = reachable_cells(
            loc.grid,
            robot_position,
            passage,
            jamb_a,
            jamb_b
        )

        accessible_candidates = []

        for x, y in candidates:

            row, col = loc.grid.world_to_cell(x, y)
            row, col = int(row), int(col)

            if loc.grid.in_bounds(row, col):
                if reachable[row, col]:
                    accessible_candidates.append((x, y))

        candidates = accessible_candidates

    scores = score_viewpoints(
        loc,
        jamb_a,
        jamb_b,
        candidates,
        previous_viewpoint=previous_viewpoint,
        check_localisation=check_localisation
    )

    feasible = [v for v in scores if v.feasible]

    best = min(feasible, key=lambda v: v.cost) if feasible else None

    return best, scores

def filter_same_side(
    candidates,
    passage,
    jamb_a,
    jamb_b,
    robot_position
):
    centre = (jamb_a + jamb_b) / 2

    if passage["orientation"] == "vertical":
        axis = 0

    elif passage["orientation"] == "horizontal":
        axis = 1

    else:
        raise ValueError("Invalid passage orientation")

    robot_side = robot_position[axis] - centre[axis]

    if abs(robot_side) < 1e-6:
        return []

    filtered = []

    for candidate in candidates:

        candidate_side = candidate[axis] - centre[axis]

        if abs(candidate_side) > 1e-6 and robot_side * candidate_side > 0:
            filtered.append(candidate)

    return filtered

