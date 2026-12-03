#!/usr/bin/env bash
# Copy Member 2's helper scripts to ~/group24_ws/scripts (where the exploration scripts look).
set -e
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$HOME/group24_ws/scripts"
cp "$here/loc_confidence.py" "$HOME/group24_ws/scripts/"
chmod +x "$HOME/group24_ws/scripts/loc_confidence.py"
echo "Installed loc_confidence.py into ~/group24_ws/scripts"
