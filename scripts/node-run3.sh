#!/usr/bin/env bash
# The run-3 node plan as one command: the steps below in order, each under its own timeout with its own verdict
# line, continuing past a FAIL. It prints the plan with an estimate per step (to size the rental) before step 1, keeps
# summary.tsv in the run directory as the steps end, and ends with the table of every verdict. The last line is
# `NODE-RUN3: <n> PASS, <n> FAIL, <n> TIMEOUT, <n> SKIP of <steps> steps in <min> min; <run dir>`.
#
#   NODE_T0=<boot epoch> bash scripts/node-run3.sh [--cpu]
#
#   step         est  timeout  what (verdict line)
#   setup         25    35     node-run.sh four --setup-only: snapshot, bootstrap, NODE-PREFLIGHT (NODE-RUN four:)
#   selftest       2     5     nvshmem-selftest.sh (NVSHMEM-SELFTEST:)
#   alpha          3     6     WORLD=4 nvshmem-alpha.sh, report into the run dir (NVSHMEM-ALPHA:)
#   ref-l2        15    25     node-reference-check.sh, layers 0-1, 64 in; the reference venv setup is its first (REFERENCE-CHECK:)
#   ref-l4        10    15     node-reference-check.sh --layers 4, 1100 in (REFERENCE-CHECK layers 4:)
#   accept        45    60     node-reference-check.sh --accept: DSpark acceptance (tau at k 1/2/4/5) of the release's
#                              draft on the reference model, 6 prompts x 256 greedy ids; waits for the background
#                              conversion below; only if the budget holds it and the later ungated steps (DSPARK-ACCEPT:)
#   ref-full      40    45     node-reference-check.sh --full, only if the budget holds it and the later ungated steps
#   hop            5    10     hop_latency: per-hop cost of the megakernel's handoff, world 1 (no NVSHMEM, so no
#                              self-test needed), a chain and a 128-wide fan, 4 builds of ~1.5 min (HOP-LATENCY:);
#                              then hop_criteria, warm and cold (~25 s each): the hop against the one-block time
#                              of a last-arriver hc_post (e) and merge at R 1/5/8 (HOP-CRITERIA lines, not verdicts)
#   profile       20    30     scripts/node-profile.sh, SKIP by name when absent; run 2 loaded in ~6.5 min and
#                              compiled in ~5 before its first token (MPK-PROFILE:)
#   bench         25    95     node-run.sh four --bench-only: 2048 + 256, BENCH_WARMUP=2, the step-3 alpha when it
#                              passed, hang watch, evidence (NODE-RUN four:)
#   bench-local   25    95     the same with W4A8_DIAG_LOCAL_ALLREDUCE=1, the collective A/B (BENCH-eight-W4A8:)
#   collect        3    10     node-collect.sh final, WS=MODEL_DIR (COLLECT final:)
#
# The world-4 megakernel steps (ref-l2, ref-l4, ref-full, profile, bench) need the self-test's PASS: the megakernel is
# built P2P-only (NVSHMEM_BUILD_P2P_ONLY) and its init_kernel traps unless NVSHMEM's job connectivity is 1 (P2P with
# atomics), which the self-test, built the same way, measures first. Without it they are SKIP, naming the self-test's
# line; bench-local (W4A8_DIAG_LOCAL_ALLREDUCE, world size 1, no NVSHMEM) still runs.
# accept is torch and NCCL only, no megakernel, so it does not need the self-test.
# When setup passes, the backbone's reference conversion (node-reference-check.sh --convert-only, disk and RAM only,
# ~20-30 min) starts in the background, log <run>/convert.log, so accept and ref-full find it done or wait for it
# inside their own timeouts rather than convert again. The plan ends with its `CONVERT: <GB> in <s> s ...` line;
# NODE_RUN_CONVERT replaces its command like a step's.
# The allreduce follows the self-test's facts: `NVLS: no` with `P2P-atomics: all pairs` (an NVL box, no NVSwitch)
# exports MPK_ALLREDUCE=oneshot (the one-shot P2P allreduce) to those steps; else they keep the default, nvls. The
# choice prints as `NODE-RUN3: allreduce <nvls|oneshot> (<why>)` after step 2. hop is world 1, no collective.
# Estimates and timeouts are minutes; NODE_RUN3_BUDGET_MIN [180] counts from NODE_T0 and only decides accept and
# ref-full: each runs when T+now, its estimate and the later ungated steps' fit.
# NODE_RUN_<STEP> (the step name upper-cased, - as _: NODE_RUN_SETUP, NODE_RUN_REF_L2, NODE_RUN_BENCH_LOCAL, ...)
# replaces a step's command, run with bash -c; NODE_RUN3_TIMEOUT_S, when set, is every step's timeout in seconds. The
# desktop proof stubs the steps with them (tests/mpk/test_node_run3.py). --cpu goes to node-run.sh.
# REL, RANK_CACHE, MODEL_DIR [/workspace] and NODE_RUNS [lab/runs] as node-run.sh reads them.
set -uo pipefail
CPU=""
case "${1:-}" in --cpu) CPU=--cpu ;; "") ;; *) echo "usage: $0 [--cpu]" >&2; exit 2 ;; esac
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 2
MODEL_DIR=${MODEL_DIR:-/workspace}
export MODEL_DIR
# the node runs as root, and mpirun (nvshmem-selftest.sh, nvshmem-alpha.sh, the benches) refuses root without these
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
T0=${NODE_T0:-$(date +%s)}
BUDGET_MIN=${NODE_RUN3_BUDGET_MIN:-180}
SHA=$(git rev-parse --short HEAD 2>/dev/null || head -c 7 SOURCE_REVISION 2>/dev/null || echo unknown)
RUN=${NODE_RUNS:-$REPO/lab/runs}/node-run3-$(date -u +%Y%m%dT%H%M%SZ)-$SHA
mkdir -p "$RUN" || { echo "NODE-RUN3: FAIL cannot create $RUN"; exit 1; }
exec > >(tee -a "$RUN/node-run3.txt") 2>&1

# name|estimate min|timeout min|the verdict line's pattern (grep -E, no |: it is the field separator)
STEPS=(
  "setup|25|35|^NODE-RUN four: "
  "selftest|2|5|^NVSHMEM-SELFTEST: "
  "alpha|3|6|^NVSHMEM-ALPHA: "
  "ref-l2|15|25|^REFERENCE-CHECK: "
  "ref-l4|10|15|^REFERENCE-CHECK layers 4: "
  "accept|45|60|^DSPARK-ACCEPT: [A-Z]"
  "ref-full|40|45|^REFERENCE-CHECK full: "
  "hop|5|10|^HOP-LATENCY: "
  "profile|20|30|^MPK-PROFILE: "
  "bench|25|95|^NODE-RUN four: "
  "bench-local|25|95|^BENCH-eight-W4A8: "
  "collect|3|10|^COLLECT final: "
)
GATED="accept ref-full"  # run only when the budget holds them; in this order, so accept goes first
ALPHA_JSON=$RUN/alpha-measured-4xh200.json
command_of() {  # the step's command, for bash -c
  local over="NODE_RUN_$(tr 'a-z-' 'A-Z_' <<< "$1")"
  if [[ -n "${!over:-}" ]]; then echo "${!over}"; return; fi
  # the stubs are this script's, not node-run.sh's: a real step never inherits them
  local clean="env -u NODE_RUN_SETUP -u NODE_RUN_BENCH NODE_RUNS=$(printf %q "$RUN")"
  case "$1" in
    setup) echo "$clean NODE_T0=$T0 bash scripts/node-run.sh four $CPU --setup-only" ;;
    selftest) echo "WORLD=4 SELFTEST_DIR=$RUN/selftest bash scripts/nvshmem-selftest.sh" ;;
    alpha) echo "WORLD=4 ALPHA_DIR=$RUN/alpha ALPHA_JSON=$ALPHA_JSON bash scripts/nvshmem-alpha.sh" ;;
    ref-l2) echo "bash scripts/node-reference-check.sh" ;;
    ref-l4) echo "bash scripts/node-reference-check.sh --layers 4" ;;
    accept) echo "bash scripts/node-reference-check.sh --accept" ;;
    ref-full) echo "bash scripts/node-reference-check.sh --full" ;;
    hop) echo "source scripts/node-env.sh && \"\$PY\" -m superinfer.mpk.adapters.mirage.hop_latency --out $RUN/hop" \
              "| tee $RUN/hop-latency.txt; for c in '' --cold; do \"\$PY\" -m" \
              "superinfer.mpk.adapters.mirage.hop_criteria --hop-log $RUN/hop-latency.txt \$c; done" ;;
    profile) echo "bash scripts/node-profile.sh" ;;
    bench)
      local alpha=""
      [[ "${STATUS[alpha]:-}" == PASS && -f "$ALPHA_JSON" ]] && alpha=" --alpha-report $ALPHA_JSON"
      echo "$clean NODE_T0=\$(date +%s) BENCH_WARMUP=2 NODE_RUN_BENCH='bash scripts/bench-eight-w4a8.sh --world 4 --model \"\$RANK_CACHE\"$alpha' bash scripts/node-run.sh four $CPU --bench-only" ;;
    bench-local) echo "$clean NODE_T0=\$(date +%s) BENCH_WARMUP=2 W4A8_DIAG_LOCAL_ALLREDUCE=1 bash scripts/node-run.sh four $CPU --bench-only" ;;
    collect) echo "WS=$MODEL_DIR SRC=$REPO bash scripts/node-collect.sh final" ;;
  esac
}
field() { cut -d'|' -f"$2" <<< "$1"; }
elapsed() { echo $(( ($(date +%s) - T0) / 60 )); }

total=0
gated=0
echo "NODE-RUN3: commit $SHA, run dir $RUN, T0 $(date -d "@$T0" +%H:%M:%S)${NODE_T0:+ (NODE_T0)}, budget T+$BUDGET_MIN"
printf '%-12s %5s %8s %7s\n' step est-min timeout ends-T+
for s in "${STEPS[@]}"; do
  total=$(( total + $(field "$s" 2) ))
  [[ " $GATED " == *" $(field "$s" 1) "* ]] && gated=$(( gated + $(field "$s" 2) ))
  printf '%-12s %5s %8s %7s\n' "$(field "$s" 1)" "$(field "$s" 2)" "$(field "$s" 3)" "$total"
done
echo "NODE-RUN3: plan $total min estimated with accept and ref-full, $(( total - gated )) without; each step's timeout caps it"

declare -A STATUS
printf 'step\tstatus\test_min\tmin\tverdict\n' > "$RUN/summary.tsv"
for i in "${!STEPS[@]}"; do
  s=${STEPS[$i]}
  name=$(field "$s" 1) est=$(field "$s" 2) cap=$(field "$s" 3) pat=$(field "$s" 4)
  log=$RUN/$(( i + 1 ))-$name.log
  start=$(date +%s)
  cmd=$(command_of "$name")
  [[ " ref-l2 ref-l4 ref-full profile bench " == *" $name "* && "${ALLREDUCE:-nvls}" == oneshot ]] && \
    cmd="export MPK_ALLREDUCE=oneshot; $cmd"
  over="NODE_RUN_$(tr 'a-z-' 'A-Z_' <<< "$name")"
  line=""
  if [[ " ref-l2 ref-l4 ref-full profile bench " == *" $name "* && "${STATUS[selftest]}" != PASS ]]; then
    status=SKIP line="needs NVSHMEM-SELFTEST: PASS (the P2P-only megakernel traps without P2P atomics); step 2: $SELFTEST_LINE"
  elif [[ "$name" == profile && -z "${!over:-}" && ! -f scripts/node-profile.sh ]]; then
    status=SKIP line="scripts/node-profile.sh absent"
  elif [[ " $GATED " == *" $name "* ]] && \
       (( $(elapsed) + est + $(for t in "${STEPS[@]:i+1}"; do [[ " $GATED " == *" $(field "$t" 1) "* ]] || echo -n "+$(field "$t" 2)"; done) > BUDGET_MIN )); then
    status=SKIP line="no time: T+$(elapsed) + $est min and the later ungated steps' estimates pass the budget T+$BUDGET_MIN"
  else
    limit=${NODE_RUN3_TIMEOUT_S:-$(( 60 * cap ))}
    echo "STEP $(( i + 1 )) $name: T+$(elapsed), timeout $limit s, est $est min, log $log"
    # timeout signals its whole process group, so the TERM reaches mpirun and the ranks
    timeout --signal=TERM --kill-after=30 "$limit" bash -c "$cmd" > "$log" 2>&1; rc=$?
    tail -n 5 "$log"
    line=$(grep -E "$pat" "$log" | tail -n 1)
    if (( rc == 124 || rc == 137 )); then
      status=TIMEOUT line="killed after $limit s${line:+; last: $line}"
    elif [[ "$name" == collect ]]; then
      [[ $rc == 0 && "$line" =~ ^COLLECT\ final:\ [0-9a-f]{32}\  ]] && status=PASS || status=FAIL
    elif [[ "$line" =~ :\ PASS( |$) ]]; then
      status=PASS
    else
      status=FAIL
    fi
    last=$(grep -v '^\s*$' "$log" | tail -n 1)
    [[ -n "$line" ]] || line="exit $rc, no verdict line; ${last:+last: $last}"; [[ -n "$last" ]] || line+="empty log"
  fi
  STATUS[$name]=$status
  if [[ "$name" == setup && "$status" == PASS ]]; then
    convert=${NODE_RUN_CONVERT:-bash scripts/node-reference-check.sh --convert-only}
    setsid bash -c "$convert" > "$RUN/convert.log" 2>&1 < /dev/null &
    echo "CONVERT: started in the background (pid $!), log $RUN/convert.log"
  fi
  if [[ "$name" == selftest ]]; then
    SELFTEST_LINE=$line
    if [[ $status == PASS ]] && grep -qx 'NVLS: no' "$log" && grep -qx 'P2P-atomics: all pairs' "$log"; then
      ALLREDUCE=oneshot why="NVLS: no, P2P-atomics: all pairs"
    else
      ALLREDUCE=nvls why=$(grep -E '^NVLS: ' "$log" | tail -n 1)
      why=${why:-"the default; the self-test printed no NVLS fact"}
    fi
  fi
  min=$(( ($(date +%s) - start + 30) / 60 ))
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$status" "$est" "$min" "$line" >> "$RUN/summary.tsv"
  echo "STEP $(( i + 1 )) $name: $status in $min min (est $est): $line"
  [[ "$name" == selftest ]] && echo "NODE-RUN3: allreduce $ALLREDUCE ($why) for ref-l2, ref-l4, ref-full, profile, bench"
done

echo
if [[ -f "$RUN/convert.log" ]]; then
  line=$(grep -a '^CONVERT: ' "$RUN/convert.log" | tail -n 1)
  echo "${line:-CONVERT: still running or no verdict; $RUN/convert.log}"
fi
echo "NODE-RUN3 summary (T+$(elapsed) min, $RUN/summary.tsv):"
awk -F'\t' '{printf "%-12s %-8s %6s %5s  %s\n", $1, $2, $3, $4, $5}' "$RUN/summary.tsv"
counts=""
for st in PASS FAIL TIMEOUT SKIP; do counts+="$(cut -f2 "$RUN/summary.tsv" | grep -cx "$st") $st, "; done
echo "NODE-RUN3: ${counts%, } of ${#STEPS[@]} steps in $(elapsed) min; $RUN"
grep -qxE 'FAIL|TIMEOUT' <(cut -f2 "$RUN/summary.tsv") && exit 1 || exit 0
