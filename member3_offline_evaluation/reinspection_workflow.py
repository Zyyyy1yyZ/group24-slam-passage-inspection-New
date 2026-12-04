from viewpoint_selection import select_reinspection_viewpoint

from reinspection import (
    reassess_from_scan,
    apply_reinspection_limit
)


def plan_reinspection(
    loc,
    passage,
    robot_position,
    attempts=0,
    previous_viewpoint=None,
    max_attempts=3
):
    result = apply_reinspection_limit(
        passage,
        attempts,
        max_attempts
    )

    # Only plan a viewpoint if reinspection is required
    if result["action"] != "REINSPECT":
        return result

    # Select an accessible new viewpoint
    best, scores = select_reinspection_viewpoint(
        loc=loc,
        passage=passage,
        previous_viewpoint=previous_viewpoint,
        robot_position=robot_position
    )

    # Handle unavailable viewpoints
    if best is None:
        result["action"] = "STOP_REINSPECTION"
        result["reason"] = "No accessible reinspection viewpoint"
        return result

    result["target_viewpoint"] = (
        float(best.x),
        float(best.y)
    )

    result["viewpoint_cost"] = float(best.cost)
    result["action"] = "NAVIGATE_TO_VIEWPOINT"

    return result
def complete_reinspection(
    passage,
    grid,
    ranges,
    angle_min,
    angle_increment,
    lidar_pose,
    loc_status,
    slam_consistent,
    attempts=0,
    max_attempts=3,
    pose_sigma_xy=None
    ):
    # Count the completed inspection attempt
    attempts += 1

    # Reassess using the new LiDAR scan
    assessment = reassess_from_scan(
        passage=passage,
        grid=grid,
        ranges=ranges,
        angle_min=angle_min,
        angle_increment=angle_increment,
        lidar_pose=lidar_pose,
        loc_status=loc_status,
        slam_consistent=slam_consistent,
        pose_sigma_xy=pose_sigma_xy
    )

    # Preserve the original passage geometry
    # Preserve passage geometry without stale measurement results
    geometry_keys = (
        "doorway_id",
        "passage_type",
        "orientation",
        "row",
        "col",
        "count",
        "measured_width_m"
    )

    result = {
        key: passage[key]
        for key in geometry_keys
        if key in passage
    }

    # Add only the current assessment results
    result.update(assessment)
    # Apply the maximum reinspection limit
    result = apply_reinspection_limit(
        result,
        attempts,
        max_attempts
    )

    return result