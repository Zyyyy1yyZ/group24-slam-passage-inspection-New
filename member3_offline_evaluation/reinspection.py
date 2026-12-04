from markov_loc.measurement import (
    width_from_scan_points,
    width_from_map,
    fuse,
    DecisionPolicy,
    decide
)
from lidar_boundary_extraction import (
    scan_to_points,
    extract_boundary_points
)

from viewpoint_selection import passage_boundaries


def reassess_passage(
    doorway_id,
    p_left,
    p_right,
    loc_status,
    threshold=0.51,
    beam_step=0.017453292519943295,
    map_estimate=None
):
    # Reject unreliable or unrecognised localisation
    if loc_status not in ("RELIABLE", "DEGRADED"):
        return {
            "doorway_id": doorway_id,
            "loc_status": loc_status,
            "decision": "UNVERIFIED_LOCALISATION",
            "action": "RELOCALISE",
            "reason": "Unreliable or unrecognised localisation status"
        }

    # Calculate LiDAR-based width estimate
    lidar_estimate = width_from_scan_points(
        p_left,
        p_right,
        beam_step=beam_step
    )

    # Combine map and LiDAR estimates if available
    if map_estimate is not None:
        estimate = fuse([map_estimate, lidar_estimate])
        measurement_source = "map_lidar_fusion"
    else:
        estimate = lidar_estimate
        measurement_source = "lidar"

    # Apply uncertainty-aware decision policy
    policy = DecisionPolicy(threshold=threshold)

    decision, reason = decide(
        estimate,
        policy,
        loc_status=loc_status
    )

    # Conservative policy for degraded localisation
    if loc_status == "DEGRADED":
        if abs(estimate.width - threshold) <= 0.10:
            decision = "UNCERTAIN"
            reason = (
                "Degraded localisation near clearance threshold; "
                "additional inspection required"
            )

    # Determine the next action
    if decision == "UNCERTAIN":
        action = "REINSPECT"
    elif decision == "UNVERIFIED_LOCALISATION":
        action = "RELOCALISE"
    else:
        action = "NO_REINSPECTION"

    return {
        "doorway_id": doorway_id,
        "measurement_source": measurement_source,
        "lidar_width_m": lidar_estimate.width,
        "lidar_sigma_m": lidar_estimate.sigma,
        "estimated_width_m": estimate.width,
        "sigma_m": estimate.sigma,
        "overestimate_max_m": estimate.overestimate_max,
        "loc_status": loc_status,
        "decision": decision,
        "action": action,
        "reason": reason,
        "flags": estimate.flags
    }

def reassess_from_scan(
    passage,
    grid,
    ranges,
    angle_min,
    angle_increment,
    lidar_pose,
    loc_status,
    range_min=0.12,
    range_max=3.5,
    pose_sigma_xy=None,
    wall_half_thickness=0.075,
    slam_consistent=True,
    search_radius=0.15,
    max_angle_deg=15.0
    ):
    # Reject unreliable localisation
    if (
    loc_status not in ("RELIABLE", "DEGRADED")
    or not slam_consistent
    ):
        return {
            "doorway_id": passage["doorway_id"],
            "loc_status": loc_status,
            "slam_consistent": slam_consistent,
            "decision": "UNVERIFIED_LOCALISATION",
            "action": "RELOCALISE",
            "reason": "Unreliable localisation or SLAM inconsistency"
        }

    # Calculate expected passage boundaries
    jamb_a, jamb_b = passage_boundaries(passage, grid)

    # Convert LiDAR scan into Cartesian points
    points = scan_to_points(
        ranges,
        angle_min,
        angle_increment,
        range_min,
        range_max
    )

    # Extract the passage boundaries
    boundaries = extract_boundary_points(
    points,
    lidar_pose,
    jamb_a,
    jamb_b,
    search_radius=search_radius,
    pose_sigma_xy=pose_sigma_xy,
    wall_half_thickness=wall_half_thickness,
    max_angle_deg=max_angle_deg
    )
    # Handle unsuccessful boundary extraction
    if boundaries is None:
        return {
            "doorway_id": passage["doorway_id"],
            "decision": "UNCERTAIN",
            "action": "REINSPECT",
            "reason": "Boundary extraction failed"
        }

    p_a, p_b = boundaries

    # Reconstruct the initial map-based width estimate
    map_estimate = width_from_map(
        passage["measured_width_m"],
        grid.resolution
    )

    # Fuse map and LiDAR measurements and reassess
    return reassess_passage(
        doorway_id=passage["doorway_id"],
        p_left=p_a,
        p_right=p_b,
        loc_status=loc_status,
        beam_step=abs(angle_increment),
        map_estimate=map_estimate
    )

def apply_reinspection_limit(
    result,
    attempts,
    max_attempts=3
):
    result = result.copy()

    result["reinspection_attempts"] = attempts
    result["max_reinspection_attempts"] = max_attempts

    if (
        result["action"] == "REINSPECT"
        and attempts >= max_attempts
    ):
        result["action"] = "STOP_REINSPECTION"
        result["reason"] = (
            "Maximum reinspection attempts reached; "
            "passage remains uncertain"
        )

    return result