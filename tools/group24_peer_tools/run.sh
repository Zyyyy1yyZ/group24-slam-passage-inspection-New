#!/usr/bin/env bash
set -eo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -f "$HOME/group24_peer_trials/active_v53.txt" ]; then
  echo "Run install.sh first. No completed isolated installation found."; exit 1
fi
trial_root="$(cat "$HOME/group24_peer_trials/active_v53.txt")"
source "$here/environment.sh"
export GROUP24_TRIAL_ROOT="$trial_root"
/usr/bin/python3 "$here/verify.py"
mode="${1:-}"
scene="${2:-A}"
case "$scene" in A|B|C) ;; *) echo "Scene must be A, B or C"; exit 2;; esac
stamp="$(date +%Y%m%d_%H%M%S)_$$"
case "$mode" in
  scene)
    nodes="$(timeout 15s ros2 node list --no-daemon)"
    if printf '%s\n' "$nodes" | grep -Eq '^/(slam_toolbox|bt_navigator|markov_localiser)$'; then
      echo "Existing simulation/localiser found. Stop the old localiser and simulation with Ctrl+C, then retry."; exit 3
    fi
    bash "$trial_root/kit/run_scene.sh" "$scene" 2>&1 | tee "$trial_root/logs/scene_${scene}_${stamp}.log"
    ;;
  loc)
    ros2 launch group24_markov_loc markov_loc.launch.py use_sim_time:=true 2>&1 | tee "$trial_root/logs/localiser_${stamp}.log"
    ;;
  test)
    strategy="${3:-selective}"
    case "$strategy" in selective|single) ;; *) echo "Strategy must be selective or single"; exit 2;; esac
    timeout 15s ros2 service call /markov_loc/observe_now std_srvs/srv/Trigger '{}' 2>&1 | tee "$trial_root/logs/checkpoint_${stamp}.log"
    code=0
    /usr/bin/python3 -u "$trial_root/kit/full_test.py" "$scene" --strategy "$strategy" --run-name "reproduction_${scene}_${strategy}_${stamp}" 2>&1 | tee "$trial_root/logs/test_${scene}_${stamp}.log" || code=$?
    /usr/bin/python3 "$here/collect.py" "$trial_root" "$scene"
    echo "TEST_EXIT_CODE: $code"
    exit "$code"
    ;;
  collect) /usr/bin/python3 "$here/collect.py" "$trial_root" "$scene" ;;
  *) echo "Usage: bash run.sh scene|loc|test|collect A|B|C [selective|single]"; exit 2;;
esac
