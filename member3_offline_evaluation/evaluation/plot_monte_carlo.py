import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

EVALUATION = Path(__file__).resolve().parent

# Load Monte Carlo metrics
with open(EVALUATION / "monte_carlo_metrics.csv") as file:
    metrics = list(csv.DictReader(file))

conditions = [
    "Nominal",
    "Map overestimation",
    "Map underestimation"
]

methods = ["M1", "M2", "M3", "M4"]

colors = {
    "M1": "#999999",
    "M2": "#4472C4",
    "M3": "#E5A823",
    "M4": "#2E8B57"
}

lookup = {
    (row["condition"], row["method"]): row
    for row in metrics
}


def get_values(method, metric):
    return [
        float(lookup[(condition, method)][metric])
        for condition in conditions
    ]


def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(
        EVALUATION / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


# General grouped bar chart
def grouped_plot(metric, ylabel, title, filename,
                 selected_methods):

    x = np.arange(len(conditions))
    width = 0.8 / len(selected_methods)

    fig, ax = plt.subplots(figsize=(8, 4.5))

    for i, method in enumerate(selected_methods):

        offset = (
            i - (len(selected_methods) - 1) / 2
        ) * width

        bars = ax.bar(
            x + offset,
            get_values(method, metric),
            width,
            label=method,
            color=colors[method]
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=8
        )

    ax.set_xticks(
        x,
        ["Nominal", "Map\noverestimation",
         "Map\nunderestimation"]
    )

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    maximum = max(
        max(get_values(method, metric))
        for method in selected_methods
    )

    ax.set_ylim(0, maximum * 1.25)

    save_figure(fig, filename)


# Figure 1: False SAFE rates
grouped_plot(
    metric="False_SAFE_rate_pct",
    ylabel="False SAFE rate (%)",
    title="False SAFE Rate under Measurement Uncertainty",
    filename="monte_carlo_false_safe.png",
    selected_methods=methods
)


# Figure 2: Width estimation errors
x = np.arange(len(conditions))
width = 0.18

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 4.5)
)

for ax, metric, title in zip(
    axes,
    ["MAE_mm", "RMSE_mm"],
    ["Mean Absolute Error", "Root Mean Square Error"]
):

    for i, method in enumerate(methods):

        offset = (i - 1.5) * width

        bars = ax.bar(
            x + offset,
            get_values(method, metric),
            width,
            label=method,
            color=colors[method]
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=2,
            fontsize=7
        )

    ax.set_xticks(
        x,
        ["Nominal", "Map\noverestimation",
         "Map\nunderestimation"]
    )

    ax.set_ylabel("Width estimation error (mm)")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    maximum = max(
        max(get_values(method, metric))
        for method in methods
    )

    ax.set_ylim(0, maximum * 1.2)

save_figure(
    fig,
    "monte_carlo_width_errors.png"
)


# Figure 3: Decision coverage
grouped_plot(
    metric="Coverage_pct",
    ylabel="Decision coverage (%)",
    title="Effect of Reinspection on Decision Coverage",
    filename="monte_carlo_coverage.png",
    selected_methods=["M3", "M4"]
)


# Figure 4: Overall classification outcomes
correct = []
incorrect = []
uncertain = []

for method in methods:

    rows = [
        row for row in metrics
        if row["method"] == method
    ]

    total = sum(int(row["Total"]) for row in rows)

    correct.append(
        100 * sum(
            int(row["Correct"]) for row in rows
        ) / total
    )

    incorrect.append(
        100 * sum(
            int(row["False_SAFE"])
            + int(row["False_UNSAFE"])
            for row in rows
        ) / total
    )

    uncertain.append(
        100 * sum(
            int(row["Uncertain"]) for row in rows
        ) / total
    )

correct = np.array(correct)
incorrect = np.array(incorrect)
uncertain = np.array(uncertain)

fig, ax = plt.subplots(figsize=(7, 5))

bars1 = ax.bar(
    methods,
    correct,
    label="Correct",
    color="#2E8B57"
)

bars2 = ax.bar(
    methods,
    incorrect,
    bottom=correct,
    label="Incorrect",
    color="#C44E52"
)

bars3 = ax.bar(
    methods,
    uncertain,
    bottom=correct + incorrect,
    label="Uncertain",
    color="#E5A823"
)

for bars, values in [
    (bars1, correct),
    (bars2, incorrect),
    (bars3, uncertain)
]:

    labels = [
        f"{value:.1f}%" if value >= 4 else ""
        for value in values
    ]

    ax.bar_label(
        bars,
        labels=labels,
        label_type="center",
        color="white",
        fontsize=10
    )

ax.set_ylabel("Percentage of trials (%)")
ax.set_xlabel("Assessment method")
ax.set_title("Overall Monte Carlo Classification Outcomes")
ax.set_ylim(0, 115)
ax.legend(loc="upper center", ncol=3)
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

save_figure(
    fig,
    "monte_carlo_classification.png"
)

print("All four Monte Carlo figures successfully saved.")