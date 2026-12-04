
from pathlib import Path
import matplotlib.pyplot as plt
import yaml
from PIL import Image
import numpy as np

# Folder containing this Python file
folder = Path(__file__).resolve().parent

# Load the map configuration
with open(folder / "map.yaml", "r") as file:
    config = yaml.safe_load(file)

resolution = config["resolution"]
origin = config["origin"]

# Load the saved SLAM map
map_path = folder / config["image"]
grid = np.array(Image.open(map_path).convert("L"))

print("Map dimensions:", grid.shape)
print("Resolution:", resolution, "m/cell")
print("Map origin:", origin)


# Examine the central wall
column = 81
doorway_column = 79

for row in range(grid.shape[0]):
    pixel = grid[row, column]

    if pixel < 100:
        print(f"Row {row}: Wall")
    elif pixel > 200:
        print(f"Row {row}: Free")
    else:
        print(f"Row {row}: Unknown")

# Automatically identify free-cell regions
free_cells = grid[:, column] > 200

changes = np.diff(np.concatenate(([False], free_cells, [False])).astype(int))

starts = np.where(changes == 1)[0]
ends = np.where(changes == -1)[0]

# Ignore free regions shorter than 3 cells
gap_lengths = ends - starts
valid_gaps = gap_lengths >= 3

starts = starts[valid_gaps]
ends = ends[valid_gaps]

doorway_widths = (ends - starts) * resolution

# Calculate doorway centres in pixel coordinates
doorway_centres = (starts + ends - 1) / 2

# Convert doorway centres to map coordinates
for i, centre in enumerate(doorway_centres, start=1):
    x = origin[0] + (doorway_column + 0.5) * resolution
    y = origin[1] + (grid.shape[0] - 1 - centre + 0.5) * resolution

    print(f"Doorway {i} map position: x={x:.3f} m, y={y:.3f} m")
print("Number of detected doorways:", len(doorway_widths))

for i, (start, end, width) in enumerate(
    zip(starts, ends, doorway_widths), start=1
):
    print(f"Doorway {i}: rows {start}-{end-1}, width {width:.2f} m")

upper_width = doorway_widths[0]
lower_width = doorway_widths[1]

print(f"Upper doorway estimated width: {upper_width:.2f} m")
print(f"Lower doorway estimated width: {lower_width:.2f} m")

# Preliminary passage safety classification
safety_threshold = 0.51

upper_status = "SAFE" if upper_width >= safety_threshold else "UNSAFE"
lower_status = "SAFE" if lower_width >= safety_threshold else "UNSAFE"

print(f"Upper doorway classification: {upper_status}")
print(f"Lower doorway classification: {lower_status}")

# Preliminary fixed-margin reinspection rule
reinspection_margin = 0.05

upper_reinspect = abs(upper_width - safety_threshold) <= reinspection_margin
lower_reinspect = abs(lower_width - safety_threshold) <= reinspection_margin

print(f"Upper doorway requires reinspection: {upper_reinspect}")
print(f"Lower doorway requires reinspection: {lower_reinspect}")

width_uncertainty = resolution

# Uncertainty-aware passage assessment
for name, width in [("Upper", upper_width), ("Lower", lower_width)]:

    lower_bound = width - width_uncertainty
    upper_bound = width + width_uncertainty

    # Determine safety classification
    if lower_bound >= safety_threshold:
        status = "SAFE"
    elif upper_bound < safety_threshold:
        status = "UNSAFE"
    else:
        status = "UNCERTAIN"

    # Determine whether reinspection is needed
    requires_reinspection = (status == "UNCERTAIN")

    print(f"{name} doorway:")
    print(f"  Estimated width: {width:.2f} m")
    print(f"  Uncertainty interval: {lower_bound:.2f}–{upper_bound:.2f} m")
    print(f"  Classification: {status}")
    print(f"  Requires reinspection: {requires_reinspection}")

    free_cells = grid[:, column] > 200

# Display the occupancy-grid map
plt.figure(figsize=(8, 7))
plt.imshow(grid, cmap="gray", origin="upper")
plt.title("Scene B - SLAM Occupancy Grid")
plt.xlabel("Column (pixels)")
plt.ylabel("Row (pixels)")
plt.tight_layout()
# Mark detected doorway centres on the map
for i, centre in enumerate(doorway_centres, start=1):
    # Approximate horizontal centre of the central wall
    plt.scatter(doorway_column, centre, color="red", s=70)
    plt.text(doorway_column + 3, centre, f"Doorway {i}", color="red")

plt.savefig("scene_b_map.png")
plt.close()

# Ground-truth widths for Scene B
upper_true_width = 0.56
lower_true_width = 0.46

# Calculate absolute measurement errors
upper_error = abs(upper_width - upper_true_width)
lower_error = abs(lower_width - lower_true_width)

print(f"Upper doorway absolute error: {upper_error:.2f} m")
print(f"Lower doorway absolute error: {lower_error:.2f} m")

# Compare doorway widths across neighbouring columns
for col in range(78, 85):
    upper_cells = np.sum(grid[19:29, col] > 200)
    lower_cells = np.sum(grid[70:78, col] > 200)

    print(
        f"Column {col}: "
        f"Upper = {upper_cells * resolution:.2f} m, "
        f"Lower = {lower_cells * resolution:.2f} m"
    )

# Examine pixels around doorway boundaries
for row in list(range(15, 33)) + list(range(66, 82)):
    print(f"Row {row}: pixel value = {grid[row, 81]}")

# Signed measurement errors
upper_signed_error = upper_width - upper_true_width
lower_signed_error = lower_width - lower_true_width

print(f"Upper signed error: {upper_signed_error:.2f} m")
print(f"Lower signed error: {lower_signed_error:.2f} m")

# Mean Absolute Error (MAE)
absolute_errors = [upper_error, lower_error]

mae = np.mean(absolute_errors)

print(f"Scene B width MAE: {mae:.3f} m")

# Evaluate baseline classification accuracy
predictions = [upper_status, lower_status]
ground_truth = ["SAFE", "UNSAFE"]

correct = sum(
    predicted == actual
    for predicted, actual in zip(predictions, ground_truth)
)

accuracy = correct / len(ground_truth)

false_safe = sum(
    predicted == "SAFE" and actual == "UNSAFE"
    for predicted, actual in zip(predictions, ground_truth)
)

false_unsafe = sum(
    predicted == "UNSAFE" and actual == "SAFE"
    for predicted, actual in zip(predictions, ground_truth)
)

print(f"Baseline classification accuracy: {accuracy:.1%}")
print(f"False-safe decisions: {false_safe}")
print(f"False-unsafe decisions: {false_unsafe}")
