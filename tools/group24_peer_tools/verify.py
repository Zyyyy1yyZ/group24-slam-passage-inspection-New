#!/usr/bin/env python3
import os
from pathlib import Path
import subprocess
import markov_loc.measurement as model
root = Path(os.environ['GROUP24_TRIAL_ROOT']).resolve()
prefix = Path(subprocess.check_output(['ros2', 'pkg', 'prefix', 'group24_markov_loc'], text=True).strip()).resolve()
if not prefix.is_relative_to(root / 'ws' / 'install'):
    raise SystemExit('Wrong ROS package selected: ' + str(prefix))
path = Path(model.__file__).resolve()
if not path.is_relative_to(root / 'ws'):
    raise SystemExit('Wrong Python localiser selected: ' + str(path))
print('ROS package:', prefix)
print('Python model:', path)
print('Independent overlay verified.')
