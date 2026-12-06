#!/bin/bash
# R4: self-play reinforcement learning in RoyaleSim, starting from models/r3.pt (tools/rl.py).
#   ./rl                start (or continue) models/rl1.pt; Ctrl+C stops safely, rerun continues
#   ./rl --status       how far it is + the last scores
#   ./rl --name rl2 --init models/rl1.pt     a new run from other weights
# Meant for the VM (./vm rl): uses every core. Log: runs/rl/<name>.log (tail -f).
cd "$(dirname "$0")" || exit 1
args=("$@")
[[ " $* " == *" --workers "* ]] || args+=(--workers "$(getconf _NPROCESSORS_ONLN)")
exec .venv/bin/python -m tools.rl "${args[@]}" 2> >(grep -v "objc\[" >&2)
