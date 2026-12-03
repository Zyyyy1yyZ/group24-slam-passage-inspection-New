
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

folder = Path.home() / "Downloads/Group24_Member1_Scenes_B_C/scene_c_autonomous_20261123_01"
grid = np.array(Image.open(folder / "map.pgm").convert("L"))

# Candidate positions: (column, row)
candidates = {
    "C1?": (79, 151.5),
    "C2?": (40, 118),
    "C3?": (120, 38),
    "C4?": (120, 118),
    "C5?": (200.5, 38),
}

plt.figure(figsize=(10, 8))
plt.imshow(grid, cmap="gray", origin="upper")

for name, (col, row) in candidates.items():
    plt.scatter(col, row, color="red", s=65)
    plt.annotate(name, (col, row), xytext=(6, -12),
                 textcoords="offset points", color="red",
                 fontsize=11, weight="bold")

plt.title("Scene C - Candidate Passage Locations")
plt.xlabel("Column (pixels)")
plt.ylabel("Row (pixels)")
plt.tight_layout()
plt.savefig(folder / "scene_c_candidates.png", dpi=150)
plt.close()

print("Candidate map saved.")
