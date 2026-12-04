import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

EVALUATION = Path(__file__).resolve().parent

# Load comparison metrics
with open(EVALUATION / "comparison_metrics.csv") as file:
    metrics = list(csv.DictReader(file))

methods = [row["method"] for row in metrics]

# Convert width errors from metres to millimetres
mae = [float(row["MAE"]) * 1000 for row in metrics]
rmse = [float(row["RMSE"]) * 1000 for row in metrics]

# Figure 1: Width estimation errors
x = np.arange(len(methods))
bar_width = 0.35

fig, ax = plt.subplots(figsize=(7, 4))

bars1 = ax.bar(
    x - bar_width / 2, mae, bar_width,
    label="MAE", color="#4472C4"
)

bars2 = ax.bar(
    x + bar_width / 2, rmse, bar_width,
    label="RMSE", color="#ED7D31"
)

ax.bar_label(bars1, fmt="%.1f", padding=3)
ax.bar_label(bars2, fmt="%.1f", padding=3)

ax.set_xticks(x, methods)
ax.set_ylabel("Width estimation error (mm)")
ax.set_xlabel("Assessment method")
ax.set_title("Comparison of Width Estimation Errors")
ax.set_ylim(0, max(rmse) * 1.2)
ax.legend()
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(
    EVALUATION / "width_error_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)


# Figure 2: Classification outcomes
correct = np.array([
    int(row["Correct"]) for row in metrics
])

incorrect = np.array([
    int(row["False SAFE"]) + int(row["False UNSAFE"])
    for row in metrics
])

uncertain = np.array([
    int(row["Uncertain"]) for row in metrics
])

fig, ax = plt.subplots(figsize=(7, 4))

ax.bar(methods, correct,
       label="Correct", color="#2E8B57")

ax.bar(methods, incorrect, bottom=correct,
       label="Incorrect", color="#C44E52")

ax.bar(methods, uncertain, bottom=correct + incorrect,
       label="Uncertain", color="#E5A823")

ax.set_ylabel("Number of passages")
ax.set_xlabel("Assessment method")
ax.set_title("Comparison of Classification Outcomes")
ax.set_yticks(range(9))
ax.set_ylim(0, 10)
ax.legend(loc="upper center", ncol=3)
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(
    EVALUATION / "classification_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)


# Figure 3: Reinspection uncertainty
with open(EVALUATION / "reinspection_results.csv") as file:
    reinspection = next(csv.DictReader(file))

initial_sigma = float(reinspection["initial_sigma_m"]) * 1000
fused_sigma = float(reinspection["fused_sigma_m"]) * 1000

reduction = (
    (initial_sigma - fused_sigma) / initial_sigma
) * 100

fig, ax = plt.subplots(figsize=(6, 4))

bars = ax.bar(
    ["Before reinspection", "After reinspection"],
    [initial_sigma, fused_sigma],
    color=["#E5A823", "#2E8B57"],
    width=0.5
)

ax.bar_label(bars, fmt="%.2f", padding=4)

ax.set_ylabel("Estimated uncertainty, σ (mm)")
ax.set_title(
    f"B2 Reinspection: {reduction:.1f}% Reduction in Uncertainty"
)
ax.set_ylim(0, initial_sigma * 1.25)
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(
    EVALUATION / "reinspection_uncertainty.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

print("All three comparison figures successfully saved.")