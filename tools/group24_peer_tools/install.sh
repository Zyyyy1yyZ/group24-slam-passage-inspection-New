#!/usr/bin/env bash
set -eo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
trial_root="$(/usr/bin/python3 "$here/install.py")"
source "$here/environment.sh"
mkdir -p "$trial_root/logs"
{
  echo "Independent workspace: $trial_root/ws"
  cd "$trial_root/ws"
  colcon build --base-paths src --packages-select group24_markov_loc
  source "$trial_root/ws/install/local_setup.bash"
  export GROUP24_TRIAL_ROOT="$trial_root"
  /usr/bin/python3 "$here/verify.py"
  /usr/bin/python3 "$trial_root/kit/self_check.py"
} 2>&1 | tee "$trial_root/logs/install.log"
printf '%s\n' "$trial_root" > "$HOME/group24_peer_trials/active_v53.txt"
echo "PEER_V53_ISOLATED_READY"
echo "Original group24_ws source, build and install were not changed."
