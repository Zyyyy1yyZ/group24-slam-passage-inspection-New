#!/usr/bin/env bash
set -eo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
trial_root="$(cat "$HOME/group24_peer_trials/active_v53.txt")"
source "$HOME/group24_peer_tools/environment.sh"
export GROUP24_TRIAL_ROOT="$trial_root"
/usr/bin/python3 "$HOME/group24_peer_tools/verify.py"
/usr/bin/python3 -u "$here/run_one.py" --peer-root "$trial_root" "$@"
