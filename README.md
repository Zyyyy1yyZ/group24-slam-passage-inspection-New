# Group 24: SLAM and passage inspection

This repository packages Group 24's frozen v0.5.3 integrated project kit, the 30-run formal evaluation, the offline map-coverage and geometric-contact supplement, and Member 3's independent experimental evaluation. The original formal evaluation packages are retained for traceability and reproducibility.

The team is Yi Zhao (Member 1), Zikun Yang (Member 2), and Yara Albadi (Member 3). See [contribution attribution](docs/CONTRIBUTIONS.md), including how the integrated kit combines their work.

| Path | Contents |
| --- | --- |
| `code/` | Expanded original integrated source kit, including ROS packages, worlds, configuration, tests, and project scripts. |
| `tools/group24_peer_tools/` | Original installation/review helpers, including the unchanged `peer_original.zip` and `source.json`. |
| `tools/group24_formal_study/` | Original formal-campaign helpers and retained earlier helper archives. |
| `analysis/formal/` | Portable audit of the archived formal campaign. |
| `analysis/coverage_collision/` | Original supplementary analysis scripts and supplied results. |
| `results/formal/` | Supplied formal summary tables, audit records, and selected evidence. |
| `docs/historical/` | Original report/slide drafts and handoff guides, retained as historical records. |
| `archives/` | Both complete original input ZIPs, unchanged. |
| `PROVENANCE.json`, `files.sha256.json` | Packaging provenance and file-integrity records. |
| member3_offline_evaluation/ | Independent passage assessment experiments, source code, datasets, dependencies, tests, results and reproduction instructions. |

Project file contents are preserved from the packages. Five pytest cache files are omitted from the expanded `code/` tree, and some note filenames are normalized; the original names and files remain in the retained archives. Repository documentation and preparation/verification utilities are packaging additions.

## Offline reproduction

Run these commands from the repository root. Python analysis does not start ROS nodes or Gazebo.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python scripts/verify_submission.py
python scripts/prepare_evidence.py
python analysis/formal/audit_formal_campaign.py data/formal_v53_20261128_125652_173143 --output generated/formal_audit
```

The preparation utility extracts the cumulative raw export from the retained handoff archive into ignored `data/`. To regenerate the supplementary per-run table and example figure:

```bash
cd analysis/coverage_collision
python scripts/coverage_collision.py ../../data/formal_v53_20261128_125652_173143 out
python scripts/plot_cc.py
```

The plot script uses the literal `out/` directory relative to the current directory. These commands generate the per-run CSV, a local NumPy cache, and the PNG; the original scripts do not regenerate the supplied condition-summary CSV or DOCX. See [reproduction details and live-review requirements](docs/REPRODUCING.md).

## Formal evidence and interpretation

The campaign contains 30 test-started completed runs: three scenes, two strategies (`single` and `selective`), and five fresh sessions per condition. Exploration follows fixed waypoint tours with 12, 13, and 39 goals in Scenes A, B, and C. This evaluates prescribed tours rather than autonomous frontier exploration.

Both strategies correctly classified 40/40 labelled target instances, 80/80 combined. These are repeated observations of eight labelled passages across three scenes. All 30 runs returned home, while exploration reached 637/640 goals: F28 reached 36/39 and remains in the formal dataset. Six additional candidates lack adjudicated test-passage labels, so labelled-target accuracy is not a correctness claim for every detected candidate.

F26/C2 demonstrates an additional viewpoint followed by fusion of two accepted LiDAR views. Its first-view baseline decision was already correct. These results do not establish a general accuracy or speed advantage for selective inspection. The original recorded offline-suite status is **48 passed / 3 older expectation mismatches** against v0.5.3; this is historical evidence, not a new test run performed for repository packaging.

The supplementary tables report mean reference-floor coverage of 99.92% and a minimum of 99.73%. They contain zero detected geometric-contact events and zero near-miss events, with a smallest modeled footprint clearance of 2.83 cm. No physical contact sensor was recorded. The geometry analysis samples ground-truth poses and an approximate footprint, so it cannot establish a verified physical collision count or exclude contact between samples.

The analysis code uses a **1 cm raster**, despite older prose describing coverage at 2.5 cm. Coverage uses one saved map at the end of exploration, excludes a 10 cm band beside obstacles, and is not a map-alignment accuracy score. Historical guides may describe earlier missing metrics or old smoke-test workflows; the reproduction guide explains the current packaged analysis without changing those records.

## Independent passage assessment experiments

The [Member 3 offline evaluation](member3_offline_evaluation/README.md) contains five independent experiments covering baseline method comparison, passage detection sensitivity, recorded LiDAR reinspection, LiDAR parameter sensitivity and Monte Carlo evaluation.

These experiments evaluate earlier implementations separately from the frozen v0.5.3 formal simulation campaign. The directory includes the source code, datasets, dependencies, experimental results, plots, tests and instructions required to reproduce the offline experiments.
