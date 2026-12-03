Map coverage and geometric collision analysis of the frozen v5.3 formal campaign (30 runs), computed offline.
Reproduce (Python 3 with numpy, scipy, pillow, pyyaml, matplotlib):
  python3 scripts/coverage_collision.py <unpacked formal_v53_..._173143 folder> out
  python3 scripts/plot_cc.py        (run from the folder that contains out/)
results/coverage_collision_per_run.csv   one row per formal run (coverage, unknown/occupied share, false free area,
                                         path length, minimum footprint clearance and where, contact / near-miss events)
results/coverage_collision_by_condition.csv   mean/min per scene x strategy
results/Coverage_and_Collisions_EN.docx  method, checks, results, limitations (report section)
No formal run was repeated and no formal result was changed.
