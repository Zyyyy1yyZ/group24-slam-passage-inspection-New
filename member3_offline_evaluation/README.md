# Group 24 — Passage Clearance Assessment and Offline Evaluation

## Overview

This directory contains Member 3's implementation and independent offline evaluation for the Group 24 robotics project. The implementation investigates uncertainty-aware passage clearance assessment and selective LiDAR reinspection.

The offline experiments use an earlier implementation and the v5.1 Markov localisation and measurement package. They are separate from the final integrated Gazebo evaluation.

## Implemented Functionality

- Occupancy-map passage detection.
- Detection of wall openings and restricted clearances.
- Uncertainty-aware passage classification.
- Localisation confidence gating.
- Accessible reinspection viewpoint selection.
- Automatic LiDAR boundary extraction.
- Map and LiDAR measurement fusion.
- Selective reinspection with termination conditions.

## Directory Structure

| Directory | Description |
|---|---|
| `evaluation/` | Experimental scripts, ground truth, CSV results and figures |
| `tests/` | Regression tests and demonstrations |
| `data/` | Original occupancy maps and recorded ROS bag |
| `dependencies/` | Original v5.1 Markov Python package |
| `development/` | Earlier implementation |
| `evidence/` | Visual evidence of passage detection |

## Installation

The offline experiments were tested using Python 3.14.6. Run the following commands from this directory.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD:$PWD/dependencies/markov_v5_1"
```

ROS 2 and Gazebo are not required to execute the offline evaluation scripts. Recorded ROS data is accessed using the `rosbags` Python library.

## Reproducing the Experiments

### 1. Baseline Method Comparison

```bash
python evaluation/compare_methods.py
python evaluation/plot_comparison.py
```

Four assessment methods are compared:

- M1: Raw map width with fixed-threshold classification.
- M2: Bias-corrected map width with fixed-threshold classification.
- M3: M2 with uncertainty-aware classification.
- M4: M3 with selective LiDAR reassessment and measurement fusion.

### 2. Detection Sensitivity Analysis

```bash
python evaluation/sensitivity_detection.py
```

Evaluates minimum spatial support values of 1, 2 and 3 across three occupancy maps.

### 3. Monte Carlo Experiment

```bash
python evaluation/monte_carlo.py
python evaluation/plot_monte_carlo.py
```

Evaluates classification robustness near the 0.51 m safety threshold under nominal measurement conditions, map overestimation and map underestimation.

Passage widths range from 0.47 m to 0.55 m in increments of 0.01 m. Each method is evaluated using 8,100 trials. The random seed is fixed at 42.

### 4. Recorded LiDAR Reinspection

```bash
python evaluation/evaluate_reinspection.py
```

Evaluates selective reinspection using recorded LiDAR observations and localisation estimates for a passage in Scene B.

### 5. LiDAR Sensitivity Analysis

```bash
python evaluation/sensitivity_lidar.py
python evaluation/plot_lidar_sensitivity.py
```

Evaluates five boundary extraction configurations using 74 eligible recorded observations.

Generated CSV results and figures are saved in the `evaluation/` directory. Rerunning experiments may overwrite existing outputs.

## Key Experimental Results

| Metric | Result |
|---|---|
| Raw map width MAE | 51.4 mm |
| Bias-corrected map width MAE | 6.1 mm |
| MAE reduction through bias correction | 88.1% |
| Detection precision and recall at support 2 | 100% |
| Monte Carlo false SAFE reduction (M2 to M3) | 96.2% |
| Uncertain classifications resolved through selective reinspection | 75.4% |
| Default LiDAR boundary extraction success | 74/74 |

## Regression Testing

Run all regression test scripts using:

```bash
for test in tests/test_*.py; do
    echo "Running $test"
    python "$test" || break
done
```

The regression tests cover localisation confidence, measurement uncertainty, boundary extraction, navigation accessibility, measurement fusion, stale measurements and reinspection termination.

## Limitations

- Detection sensitivity was evaluated using three fixed occupancy maps.
- Monte Carlo experiments use simulated measurement errors rather than live robot navigation.
- Recorded LiDAR sensitivity analysis uses observations of a single passage.
- Selective reinspection cannot resolve incorrect confident classifications that do not trigger additional inspection.
- Offline results are separate from the final integrated system evaluation.

## Contributions and Dependencies

The passage detection, assessment interface, viewpoint selection, boundary extraction, reinspection workflow and offline experimental evaluation were developed by Member 3.

The original occupancy maps were provided by Members 1 and 2. The v5.1 Markov localisation and measurement package and recorded ROS bag were provided by Member 2 and are retained to reproduce the original experimental results.

## Reproducibility Verification

All five offline experiments were rerun after packaging the original data and dependencies and replacing computer-specific file paths. The reproduced numerical results matched the original results, and no differences were reported between corresponding CSV files. All 12 regression test scripts executed successfully.

