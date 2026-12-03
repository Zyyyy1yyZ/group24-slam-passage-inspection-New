
from pathlib import Path

import numpy as np
import yaml
from PIL import Image


# --------------------------------------------------
# 1. Load SLAM occupancy map
# --------------------------------------------------

def load_map(folder):
    folder = Path(folder)

    with open(folder / "map.yaml", "r") as file:
        config = yaml.safe_load(file)

    if config.get("mode", "trinary") != "trinary":
        raise ValueError("Only trinary occupancy maps are supported")
    pixels = np.array(Image.open(folder / config["image"]).convert("L"))
    probability = pixels.astype(float) / 255.0
    if not int(config.get("negate", 0)):
        probability = 1.0 - probability
    occupied_threshold = float(config.get("occupied_thresh", .65))
    free_threshold = float(config.get("free_thresh", .196))
    if not 0 <= free_threshold < occupied_threshold <= 1:
        raise ValueError("Invalid occupancy thresholds")
    if len(config["origin"]) != 3 or abs(float(config["origin"][2])) > 1e-9:
        raise ValueError("Only zero-yaw map origins are supported")
    # Preserve YAML occupancy semantics, with an explicit unknown class.
    grid = np.full(pixels.shape, 205, dtype=np.uint8)
    grid[probability > occupied_threshold] = 0
    grid[probability < free_threshold] = 254
    return grid, float(config["resolution"]), config["origin"]


# --------------------------------------------------
# 2. Detect gaps between continuous wall segments
# --------------------------------------------------

def detect_wall_openings(
    grid,
    resolution,
    min_width=0.30,
    max_width=1.50,
    min_wall_length=6
):
    openings = []

    min_cells = int(np.ceil(min_width / resolution))
    max_cells = int(np.floor(max_width / resolution))

    for orientation in ("horizontal", "vertical"):

        lines = grid if orientation == "horizontal" else grid.T

        for line_index, line in enumerate(lines):

            occupied = line < 100

            changes = np.diff(
                np.r_[False, occupied, False].astype(int)
            )

            starts = np.where(changes == 1)[0]
            ends = np.where(changes == -1)[0]

            for i in range(len(starts) - 1):

                left_end = ends[i]
                right_start = starts[i + 1]

                gap_cells = right_start - left_end

                left_length = ends[i] - starts[i]
                right_length = ends[i + 1] - starts[i + 1]

                if not min_cells <= gap_cells <= max_cells:
                    continue

                if (
                    left_length < min_wall_length
                    or right_length < min_wall_length
                ):
                    continue

                # Reject gaps containing unknown or occupied cells
                if not np.all(line[left_end:right_start] > 250):
                    continue

                centre = (left_end + right_start - 1) / 2

                if orientation == "horizontal":
                    row, col = line_index, centre
                else:
                    row, col = centre, line_index

                openings.append({
                    "orientation": orientation,
                    "row": float(row),
                    "col": float(col),
                    "width_m": float(gap_cells * resolution)
                })

    return openings


def bridge_small_wall_gaps(grid, max_gap=2):
    """
    Fill short interruptions within occupied wall segments.
    Returns a separate binary wall mask without modifying
    the original occupancy map.
    """
    occupied = grid < 100
    repaired = occupied.copy()

    for axis in (0, 1):
        lines = repaired if axis == 0 else repaired.T

        for line in lines:
            changes = np.diff(
                np.r_[False, line, False].astype(int)
            )

            starts = np.where(changes == 1)[0]
            ends = np.where(changes == -1)[0]

            for i in range(len(starts) - 1):
                gap_start = ends[i]
                gap_end = starts[i + 1]

                if gap_end - gap_start <= max_gap:
                    line[gap_start:gap_end] = True

    return repaired


# --------------------------------------------------
# 3. Merge nearby repeated detections
# --------------------------------------------------

def merge_candidates(candidates, max_distance=3.0):
    merged = []

    for candidate in candidates:

        match = None

        for group in merged:

            if group["orientation"] != candidate["orientation"]:
                continue

            distance = np.hypot(
                group["row"] - candidate["row"],
                group["col"] - candidate["col"]
            )

            if distance <= max_distance:
                match = group
                break

        if match is None:
            merged.append({
                **candidate,
                "count": 1
            })

        else:
            n = match["count"]

            match["row"] = (
                match["row"] * n + candidate["row"]
            ) / (n + 1)

            match["col"] = (
                match["col"] * n + candidate["col"]
            ) / (n + 1)

            match["width_m"] = (
                match["width_m"] * n + candidate["width_m"]
            ) / (n + 1)

            match["count"] += 1

    return merged


# --------------------------------------------------
# 4. Inspect the map geometry around C1
# --------------------------------------------------

def diagnose_c1(grid):
    print("\nC1 DIAGNOSTIC")
    print("Region: rows 135-175, columns 77-83")
    print("# = occupied, . = free, ? = unknown")
    print()

    print("     ", end="")

    for col in range(77, 84):
        print(f"{col:3}", end="")

    print()

    for row in range(135, 176):

        print(f"{row:3}: ", end="")

        for col in range(77, 84):

            value = grid[row, col]

            if value < 100:
                symbol = "#"
            elif value > 250:
                symbol = "."
            else:
                symbol = "?"

            print(f"{symbol:>3}", end="")

        print()


# --------------------------------------------------
# 5. Plot detected passage candidates
# --------------------------------------------------

def plot_openings(grid, candidates, output_path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 10))

    ax.imshow(grid, cmap="gray", origin="upper")

    for candidate in candidates:

        color = (
            "red"
            if candidate["orientation"] == "horizontal"
            else "blue"
        )

        ax.scatter(
            candidate["col"],
            candidate["row"],
            color=color,
            edgecolors="yellow",
            linewidths=1,
            s=85,
            zorder=10
        )

    ax.set_title("Scene C - Wall-Based Passage Candidates")
    ax.set_xlabel("Column (pixels)")
    ax.set_ylabel("Row (pixels)")

    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_path, dpi=200)

    # Close the figure so the terminal does not hang
    plt.close(fig)


def detect_restricted_clearances(
    grid,
    resolution,
    min_width=0.30,
    max_width=0.60,
    min_wall_length=6,
    min_support_cells=1,
    max_support_cells=3
):
    """
    Detect narrow free-space gaps between a long occupied
    segment and a short occupied segment.

    This supplements the continuous-wall detector.
    It does not use ground-truth passage coordinates.
    """
    candidates = []

    min_cells = int(np.ceil(min_width / resolution))
    max_cells = int(np.floor(max_width / resolution))

    for orientation in ("horizontal", "vertical"):

        lines = grid if orientation == "horizontal" else grid.T

        for line_index, line in enumerate(lines):

            occupied = line < 100

            changes = np.diff(
                np.r_[False, occupied, False].astype(int)
            )

            starts = np.where(changes == 1)[0]
            ends = np.where(changes == -1)[0]

            for i in range(len(starts) - 1):

                gap_start = ends[i]
                gap_end = starts[i + 1]

                gap_cells = gap_end - gap_start

                if not min_cells <= gap_cells <= max_cells:
                    continue

                if not np.all(line[gap_start:gap_end] > 250):
                    continue

                left_length = ends[i] - starts[i]
                right_length = ends[i + 1] - starts[i + 1]

                # Require a long wall on one side and
                # a short occupied segment on the other.
                wall_obstacle_pair = (
                    left_length >= min_wall_length
                    and min_support_cells <= right_length <= max_support_cells
                ) or (
                    right_length >= min_wall_length
                    and min_support_cells <= left_length <= max_support_cells
                )

                if not wall_obstacle_pair:
                    continue

                centre = (gap_start + gap_end - 1) / 2

                if orientation == "horizontal":
                    row, col = line_index, centre
                else:
                    row, col = centre, line_index

                candidates.append({
                    "orientation": orientation,
                    "row": float(row),
                    "col": float(col),
                    "width_m": float(gap_cells * resolution),
                    "type": "restricted_clearance"
                })

    return candidates


# --------------------------------------------------
# 6. Test using Scene C
# --------------------------------------------------


if __name__ == "__main__":

    scene_c = Path.home() / (
        "Downloads/Group24_Member1_Scenes_B_C/"
        "scene_c_autonomous_20261123_01"
    )

    grid, resolution, origin = load_map(scene_c)

    print("Map loaded successfully")
    print("Dimensions:", grid.shape)
    print("Resolution:", resolution)
    print("Origin:", origin)

    # Standard wall-to-wall openings
    wall_openings = detect_wall_openings(
        grid,
        resolution,
        min_wall_length=6
    )

    grouped_walls = merge_candidates(wall_openings)

    print("\nWALL OPENINGS")
    print("Raw:", len(wall_openings))
    print("Grouped:", len(grouped_walls))

    for candidate in grouped_walls:
        print(candidate)

    # Obstacle-restricted clearances
    restricted = detect_restricted_clearances(
        grid,
        resolution
    )

    grouped_restricted = merge_candidates(restricted)

    print("\nRESTRICTED CLEARANCES")
    print("Raw:", len(restricted))
    print("Grouped:", len(grouped_restricted))

    for candidate in grouped_restricted:
        print(candidate)

    # Save a separate plot for restricted candidates
    project_folder = Path(__file__).resolve().parent
    evidence_folder = project_folder / "evidence"

    plot_openings(
        grid,
        grouped_walls,
        evidence_folder / "scene_c_wall_openings.png"
    )

    plot_openings(
        grid,
        grouped_restricted,
        evidence_folder / "scene_c_restricted_candidates.png"
    )

    print("\nPlots saved in:", evidence_folder)
