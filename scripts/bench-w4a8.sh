#!/usr/bin/env bash
# The W4A8 base bench: the smoke's measurement with the protocol overridable and a layout, for sweeps once
# scripts/smoke-w4a8.sh is green. Same output layout (lab/runs/bench-w4a8-*: console.txt, report.jsonl) and the same
# guarantee: the last line is a verdict, BENCH-W4A8: PASS | DRY-RUN PASS | REFUSED <what goes unmeasured> | FAIL <reason>.
#
#   scripts/bench-w4a8.sh [--layout 1] [--fixture DIR] [--prompt N --out N --warmup N --reps N]
#   scripts/bench-w4a8.sh --layout 8 --model DIR [...]       # 8 cards, the (8, 8, 8) cut of the W4A8 release
#   scripts/bench-w4a8.sh --dry-run [--layout 1|8] [...]     # no device
#
# Defaults: batch 1, in 2048, out 256, greedy, 100 warmup, 3 reps (single_card.PROTOCOL). The REPORT carries TTFT,
# ITL p50/p95, decode and e2e tok/s, peak HBM, collectives per token and their time at the measured alpha
# 34.68 us. Layout 1 is the G3 fixture with no collectives. Layout 8 is 81 collectives per token, 2.809 ms derived.
# Only a real card fills peak HBM, the collective share of ITL, and device timings; a dry run's timings are the CPU
# runtime's (`measured_on`, `device_fields` in the REPORT).
W4A8_KIND=bench exec "$(dirname "$0")/smoke-w4a8.sh" "$@"
