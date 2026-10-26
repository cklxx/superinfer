#!/usr/bin/env bash
# The single-card W4A8 bench: the smoke's measurement on the same fixture with the protocol overridable, for
# sweeps once scripts/smoke-w4a8.sh is green. Same output layout (lab/runs/bench-w4a8-*), verdict BENCH-W4A8: ...
#
#   scripts/bench-w4a8.sh [--fixture DIR] [--prompt N] [--out N] [--warmup N] [--reps N]
#   scripts/bench-w4a8.sh --dry-run [--prompt N --out N ...]
W4A8_KIND=bench exec "$(dirname "$0")/smoke-w4a8.sh" "$@"
