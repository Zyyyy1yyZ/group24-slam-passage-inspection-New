import numpy as np
from markov_loc.measurement import (
    association_check,
    door_search_band
)
def scan_to_points(
    ranges,
    angle_min,
    angle_increment,
    range_min=0.12,
    range_max=3.5
):
    ranges = np.asarray(ranges, dtype=float)

    angles = angle_min + np.arange(len(ranges)) * angle_increment

    # Remove invalid LiDAR readings
    valid = (
        np.isfinite(ranges)
        & (ranges >= range_min)
        & (ranges <= range_max)
    )

    ranges = ranges[valid]
    angles = angles[valid]

    # Convert polar coordinates to Cartesian coordinates
    x = ranges * np.cos(angles)
    y = ranges * np.sin(angles)

    return np.column_stack((x, y))

def points_to_map(points, lidar_pose):

    x, y, theta = lidar_pose

    rotation = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta),  np.cos(theta)]
    ])

    translation = np.array([x, y])

    return points @ rotation.T + translation

def extract_boundary_points(
    points,
    lidar_pose,
    jamb_a,
    jamb_b,
    search_radius=0.15,
    pose_sigma_xy=None,
    wall_half_thickness=0.075,
    max_angle_deg=15.0
):
    if len(points) < 2:
        return None

    map_points = points_to_map(points, lidar_pose)
        # Apply localisation-dependent search band
    if pose_sigma_xy is not None:

        door_axis = jamb_b - jamb_a
        axis_norm = np.linalg.norm(door_axis)

        if axis_norm < 1e-6:
            return None

        door_axis = door_axis / axis_norm

        # Direction perpendicular to the doorway
        normal = np.array([
            -door_axis[1],
            door_axis[0]
        ])

        centre = (jamb_a + jamb_b) / 2

        band = door_search_band(
            wall_half_thickness,
            pose_sigma_xy
        )

        # Perpendicular distance from the doorway line
        distances = np.abs(
            (map_points - centre) @ normal
        )

        valid = distances <= band

        map_points = map_points[valid]
        points = points[valid]

        if len(points) < 2:
            return None

    # Calculate distances to expected boundaries
    distances_a = np.linalg.norm(
        map_points - jamb_a, axis=1
    )

    distances_b = np.linalg.norm(
        map_points - jamb_b, axis=1
    )

    # Identify the closest point to each boundary
    index_a = np.argmin(distances_a)
    index_b = np.argmin(distances_b)

    # Reject points outside the search radius
    if distances_a[index_a] > search_radius:
        return None

    if distances_b[index_b] > search_radius:
        return None

    # Ensure two distinct points are selected
    if index_a == index_b:
        return None

    door_axis = jamb_b - jamb_a

    # Reject degenerate boundary pairs
    if np.linalg.norm(door_axis) < 1e-6:
        return None

    if np.linalg.norm(
        map_points[index_b] - map_points[index_a]
    ) < 1e-6:
        return None

    # Validate boundary association
    failures = association_check(
    map_points[index_a],
    map_points[index_b],
    door_axis,
    max_angle_deg=max_angle_deg
    )

    if failures:
        return None

    return points[index_a], points[index_b]