import numpy as np

from lidar_boundary_extraction import (
    scan_to_points,
    points_to_map,
    extract_boundary_points
)


def test_boundary_extraction():

    # Simulated passage width
    width = 0.56

    # Actual boundary points relative to LiDAR
    expected_a = np.array([1.0, -width / 2])
    expected_b = np.array([1.0, width / 2])

    # Generate synthetic LiDAR scan
    angle_min = -np.pi
    angle_increment = np.deg2rad(1)

    ranges = np.full(360, np.inf)

    for point in [expected_a, expected_b]:

        angle = np.arctan2(point[1], point[0])
        distance = np.linalg.norm(point)

        index = int(round(
            (angle - angle_min) / angle_increment
        ))

        ranges[index] = distance

    # Convert scan into Cartesian points
    points = scan_to_points(
        ranges,
        angle_min,
        angle_increment
    )

    assert len(points) == 2

    print("PASS: LiDAR coordinate conversion")

    # Simulated LiDAR pose in map coordinates
    lidar_pose = (0.5, 1.0, np.pi / 2)

    # Expected boundaries in map coordinates
    jamb_a = np.array([0.78, 2.0])
    jamb_b = np.array([0.22, 2.0])

    # Automatically extract boundary points
    result = extract_boundary_points(
        points,
        lidar_pose,
        jamb_a,
        jamb_b
    )

    assert result is not None

    p_a, p_b = result

    measured_width = np.linalg.norm(p_b - p_a)

    print("Extracted boundary A:", p_a)
    print("Extracted boundary B:", p_b)
    print("Actual width:", width)
    print("Measured width:", measured_width)

    assert abs(measured_width - width) < 0.02

    print("PASS: Automatic boundary extraction")

def test_boundary_with_clutter():

    points = np.array([
        [1.0, -0.28],
        [1.0, 0.28],
        [1.0, -0.60],
        [1.0, 0.60],
        [1.0, -0.90],
        [1.0, 0.90],
        [2.0, 0.0],
        [0.3, 0.5]
    ])

    lidar_pose = (0.0, 0.0, 0.0)

    jamb_a = np.array([1.0, -0.25])
    jamb_b = np.array([1.0, 0.25])

    result = extract_boundary_points(
        points,
        lidar_pose,
        jamb_a,
        jamb_b
    )

    assert result is not None

    p_a, p_b = result

    assert np.allclose(p_a, [1.0, -0.28])
    assert np.allclose(p_b, [1.0, 0.28])

    print("PASS: Correct boundaries selected with clutter")

    # Remove one boundary
    incomplete_points = np.delete(points, 1, axis=0)

    result = extract_boundary_points(
        incomplete_points,
        lidar_pose,
        jamb_a,
        jamb_b
    )

    assert result is None

    print("PASS: Missing boundary rejected")

def test_orientation_rejection():

    lidar_pose = (0.0, 0.0, 0.0)

    jamb_a = np.array([1.0, -0.25])
    jamb_b = np.array([1.0, 0.25])

    # Correctly aligned boundary points
    valid_points = np.array([
        [1.0, -0.28],
        [1.0, 0.28]
    ])

    result = extract_boundary_points(
        valid_points,
        lidar_pose,
        jamb_a,
        jamb_b
    )

    assert result is not None

    print("PASS: Correct orientation accepted")

    # Incorrectly aligned boundary points
    invalid_points = np.array([
        [0.88, -0.25],
        [1.12, 0.25]
    ])

    result = extract_boundary_points(
        invalid_points,
        lidar_pose,
        jamb_a,
        jamb_b
    )

    assert result is None

    print("PASS: Incorrect orientation rejected")

def test_adaptive_search_band():

    jamb_a = np.array([1.0, -0.25])
    jamb_b = np.array([1.0, 0.25])

    lidar_pose = (0.0, 0.0, 0.0)

    # Boundary points displaced by 14 cm
    points = np.array([
        [1.14, -0.25],
        [1.14, 0.25]
    ])

    # Low localisation uncertainty
    result = extract_boundary_points(
        points,
        lidar_pose,
        jamb_a,
        jamb_b,
        pose_sigma_xy=0.01
    )

    assert result is None

    print("PASS: Narrow search band rejects displaced points")

    # Higher localisation uncertainty
    result = extract_boundary_points(
        points,
        lidar_pose,
        jamb_a,
        jamb_b,
        pose_sigma_xy=0.05
    )

    assert result is not None

    print("PASS: Adaptive search band accepts displaced points")

if __name__ == "__main__":
    test_boundary_extraction()
    test_boundary_with_clutter()
    test_orientation_rejection()
    test_adaptive_search_band()