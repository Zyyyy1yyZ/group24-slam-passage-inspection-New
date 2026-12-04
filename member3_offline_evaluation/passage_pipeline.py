
import argparse
from pathlib import Path

from doorway_detector import (
    load_map,
    detect_wall_openings,
    detect_restricted_clearances,
    merge_candidates
)

from passage_interface import assess_passage


def assess_detected_passages(map_folder, loc_status, min_support=2):
    grid, resolution, origin = load_map(map_folder)

    # Detect standard wall openings
    wall_candidates = merge_candidates(
        detect_wall_openings(
            grid,
            resolution,
            min_wall_length=6
        )
    )

    # Detect obstacle-restricted clearances
    restricted_candidates = merge_candidates(
        detect_restricted_clearances(grid, resolution)
    )

    # Combine both types of passage candidates
    all_candidates = (
        [("wall_opening", c) for c in wall_candidates]
        + [("restricted_clearance", c)
           for c in restricted_candidates]
    )

    # Filter candidates by minimum detection support
    all_candidates = [
        (passage_type, candidate)
        for passage_type, candidate in all_candidates
        if candidate["count"] >= min_support
    ]

    results = []

    for index, (passage_type, candidate) in enumerate(
        all_candidates, start=1
    ):

        assessment = assess_passage(
            doorway_id=f"P{index}",
            measured_width=candidate["width_m"],
            resolution=resolution,
            loc_status=loc_status,
            threshold=0.51
        )

        results.append({
            "passage_type": passage_type,
            "orientation": candidate["orientation"],
            "row": candidate["row"],
            "col": candidate["col"],
            "count": candidate["count"],
            "loc_status": loc_status,
            **assessment
        })

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Automatic passage clearance assessment"
    )

    parser.add_argument(
        "map_folder",
        type=Path,
        help="Folder containing map.yaml and map.pgm"
    )

    parser.add_argument(
        "--loc-status",
        required=True,
        choices=["RELIABLE", "DEGRADED", "AMBIGUOUS", "LOST"]
    )

    args = parser.parse_args()

    results = assess_detected_passages(
        args.map_folder,
        args.loc_status
    )

    print("\nAUTOMATIC PASSAGE ASSESSMENT")
    print("Map folder:", args.map_folder)
    print("Total candidates:", len(results))

    for result in results:

        print("\n----------------------------")

        for key, value in result.items():

            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")
