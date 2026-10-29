#!/usr/bin/env bash
# The node plan (run 4) as one command: the steps below in order, each under its own timeout with its own verdict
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
#   alpha-split    1     4     WORLD=4 nvshmem-alpha.sh --variant split: the oneshot's 1x5120 allreduce as put only,
#                              pack + put and the full oneshot, one launch (NVSHMEM-ALPHA-SPLIT:)
#   rank-cache     3    15     bench-eight-w4a8.sh --fetch-only --world 4 into RANK_CACHE: the rank manifests the
#                              reference checks and the benches read (run 3's ref steps ran before the bench had
#                              built them) (RANK-CACHE:)
#   accept        45    60     node-reference-check.sh --accept: DSpark acceptance (tau at k 1/2/4/5) of the release's
#                              draft on the reference model, 6 prompts x 256 greedy ids, each prompt ending in
#                              <｜Assistant｜><think> (THINK-CHECK); waits for the background conversion below. Every
#                              tau before 2026-10-28's think fix was measured without <think>, so it runs every time,
#                              before the DSpark steps: they take its prompts and reference greedy (DSPARK-ACCEPT:)
#   dspark        15    30     node-dspark.sh, DSPARK_BASE=1: the in-kernel DSpark step graph at world 4 against
#                              MPK's own non-speculative greedy on accept's prompts, its greedy prefix against accept's
#                              reference; its own cap is 25 (DSPARK-STEP:)
#   dspark-k      22    40     node-dspark-k.sh: the step graph again at k=4 and k=3 (DSPARK_BASE=0, held to the k=5
#                              run's non-speculative ids), one load (warm) and compile each: step(R) at R = 4, 5 beside
#                              dspark's R = 6 and its base's R = 1 (DSPARK-K:)
#   dspark-profile 15   30     node-profile.sh --dspark: the DSpark step graph in a profiling build (MPK_PROFILE=1,
#                              DSPARK_BASE=0, 64 out), decoded by mpk_profile, rank 0's raw profile kept as
#                              raw-rank0.tar.zst (MPK-PROFILE dspark:)
#   prefill-skip  45    65     node-dspark.sh three times, MPK_PREFILL_SKIP=0, 1, then 1 with MPK_PREFILL_ROWS=8
#                              (DSPARK_BASE=0, held to dspark's base ids, cap 20 each): a prefill pass before the
#                              prompt's last skipping the draft and back parts must leave every decoded id and the
#                              accept histogram as they were, 8-row prefill chunks every id and decode pass's accept,
#                              TTFT and the 8-row plan's ITL beside; gated by the budget like ref-full (PREFILL-SKIP-AB:)
#   bench         25    95     node-run.sh four --bench-only: 2048 + 256, BENCH_WARMUP=2, the step-3 alpha when it
#                              passed, hang watch, evidence; the default MoE layout (every rank a column slice of
#                              every expert), so it needs the TP rank cache below (NODE-RUN four:)
#   bench-ep      25    45     the bench with MPK_MOE_LAYOUT=ep (whole experts per rank) from RANK_CACHE, the
#                              plain --fetch-only (NODE-RUN four:)
#   profile       20    30     scripts/node-profile.sh, SKIP by name when absent; run 2 loaded in ~6.5 min and
#                              compiled in ~5 before its first token (MPK-PROFILE:)
#   ref-l2        15    25     node-reference-check.sh, layers 0-1, 64 in; the reference venv setup is its first (REFERENCE-CHECK:)
#   ref-l4        10    15     node-reference-check.sh --layers 4, 1100 in (REFERENCE-CHECK layers 4:)
#   index-fp4      8    20     the FP4 indexer proof on the reference side: node_reference.py indexcap (torchrun, the
#                              reference venv, ckpt-L4, the L4 run's prompt) captures layer 2's indexer on every
#                              rank into <run>/index-fp4, index_fp4_proof.py (CPU) checks MPK's FP4 cast and partial
#                              scores exact against them; SKIP by name without ckpt-L4 or an L4 run (INDEX-FP4-PROOF:)
#   bench-tile512 25    45     the bench with MPK_ALLREDUCE_TILE_COLS=512; gated by the budget like ref-full, to make
#                              room for ref-engram (NODE-RUN four:)
#   hop            5    10     hop_latency: per-hop cost of the megakernel's handoff, world 1 (no NVSHMEM, so no
#                              self-test needed), a chain and a 128-wide fan, 4 builds of ~1.5 min (HOP-LATENCY:);
#                              then hop_criteria, warm and cold (~25 s each): the hop against the one-block time
#                              of a last-arriver hc_post (e) and merge at R 1/5/8 (HOP-CRITERIA lines, not verdicts)
#   ref-full      40    45     node-reference-check.sh --full, only if the budget holds it and the later ungated steps
#   profile-prefetch 20 30     node-profile.sh again with MPK_NEXT_PREFETCH=1 (patch 0046), then prefetch_ab.py: the
#                              prefetched kinds' exec per task off (profile) vs on, the prefetch task's own, the step;
#                              gated by the budget like ref-full (NEXT-PREFETCH-AB:)
#   bench-local   25    95     the bench with W4A8_DIAG_LOCAL_ALLREDUCE=1, the collective A/B; gated by the budget
#                              like ref-full (BENCH-eight-W4A8:)
#   ref-engram    30    45     node-reference-check.sh --engram --agent agent-fnmatch: layers 0-1 with Engram on
#                              both sides (MPK W4A8_ENGRAM_HOST=1, layer 1's ~101 GB table pinned on the host; the
#                              reference converts it into ckpt-L2-engram) on a 2373-id coding-agent prompt, after
#                              ENGRAM-HASH-CHECK; not gated: Engram in the correctness run is the user's ask
#                              (REFERENCE-CHECK engram:)
#   collect        3    10     node-collect.sh final, WS=MODEL_DIR (COLLECT final:)
#
# The world-4 megakernel steps ($MEGAKERNEL below) need the self-test's PASS: the megakernel is
# built P2P-only (NVSHMEM_BUILD_P2P_ONLY) and its init_kernel traps unless NVSHMEM's job connectivity is 1 (P2P with
# atomics), which the self-test, built the same way, measures first. Without it they are SKIP, naming the self-test's
# line; bench-local (W4A8_DIAG_LOCAL_ALLREDUCE, world size 1, no NVSHMEM) still runs.
# accept is torch and NCCL only, no megakernel, so it does not need the self-test.
# When setup passes, the backbone's reference conversion (node-reference-check.sh --convert-only, disk and RAM only,
# ~20-30 min) starts in the background, log <run>/convert.log, so accept and ref-full find it done or wait for it
# inside their own timeouts rather than convert again. The plan ends with its `CONVERT: <GB> in <s> s ...` line;
# NODE_RUN_CONVERT replaces its command like a step's. After ref-l4 leaves an L4 run with a reference.json, the CPU
# act_quant experiment (scripts/cpu-act-quant.sh, FORCE_L4=1, nice 10: L2 then L4, each without and with the reference's
# activation quant, then L4 again with its compressed-KV FP4, ~60 min and ~2 x 30 GB RSS on a 384-core node) starts in the background into <run>/act-quant, log
# <run>/act-quant.log; NODE_RUN_ACT_QUANT replaces it, and the plan ends with its CPU-ACT-QUANT lines. Beside it starts the TP rank cache (the default layout,
# --fetch-only into RANK_CACHE_TP [MODEL_DIR/rank-cache-tp], then scripts/stored_rank_cache.py: each rank's expert w2
# slices stored contiguously, ~28 GB per rank on disk, a few minutes), log <run>/tp-cache.log, under the lock
# RANK_CACHE_TP.lock that bench waits on; NODE_RUN_TP_CACHE replaces it.
# Pulling as it goes: after every step a `PULL <n> <step>: <log> <dirs>` line names that step's log and the run
# directories it wrote, so the desktop can copy them before the node goes (run 3's vanished with 1 GB uncollected).
# The allreduce follows the self-test's facts: `NVLS: no` with `P2P-atomics: all pairs` (an NVL box, no NVSwitch)
# exports MPK_ALLREDUCE=oneshot (the one-shot P2P allreduce) to those steps; else they keep the default, nvls. The
# choice prints as `NODE-RUN3: allreduce <nvls|oneshot> (<why>)` after step 2. hop is world 1, no collective.
# Estimates and timeouts are minutes; NODE_RUN3_BUDGET_MIN [320] counts from NODE_T0 and only decides the gated steps
# (prefill-skip, bench-tile512, ref-full, profile-prefetch, bench-local): each runs when T+now, its estimate and the
# later ungated steps' fit. At the default 320, with the estimates met, prefill-skip ends at T+176; bench-tile512
# (T+342), ref-full (T+357), profile-prefetch (T+337) and bench-local (T+342) are skipped (all of them need
# NODE_RUN3_BUDGET_MIN=427).
# NODE_RUN_<STEP> (the step name upper-cased, - as _: NODE_RUN_SETUP, NODE_RUN_REF_L2, NODE_RUN_BENCH_LOCAL, ...)
# replaces a step's command, run with bash -c; NODE_RUN3_TIMEOUT_S, when set, is every step's timeout in seconds. The
# real setup's 35-minute table cap is replaced by node-run.sh's measured-rate deadline and NODE_SETUP_MAX_MIN [120]
# ceiling (+30 s signal grace outside it). NODE_SETUP_MIN fixes that inner deadline; DOWNLOAD_MIN_MBS overrides its
# floor. An explicit NODE_RUN3_TIMEOUT_S still wins; overridden NODE_RUN_SETUP commands retain the table cap.
# The desktop proof stubs the steps with them (tests/mpk/test_node_run3.py). --cpu goes to node-run.sh.
# NODE_RUN3_STEPS="<step> ...": run only those steps, in plan order (the rest leave the plan; a name not in it is
# refused). --run5 is the short plan of run 5 (~185 min): setup selftest rank-cache accept dspark dspark-k bench
# ref-engram collect, with accept on the six prompts and the coding-agent set (ACCEPT_SET=all, <= 4096 ids each: 10
# prompts, accept 60/75 min) and the DSpark steps on that run's prompts and reference (DSPARK_PROMPTS=all).
# --calib is the H200 calibration run (201 min estimated, 246 with prefill-skip), in this order: topo
# (scripts/node-topo.sh, 1/2 min, NODE-TOPO:, before setup: on its FAIL the plan ends there, destroy the instance), setup
# selftest alpha alpha-ll (WORLD=4 nvshmem-alpha.sh --variant ll, 2/5 min, NVSHMEM-ALPHA-LL:, its own SKIP when the script
# has no ll variant, before patch 0056) rank-cache accept dspark dspark-k dspark-profile profile ref-engram prefill-skip
# collect: accept and the DSpark steps on both prompt sets as --run5; ref-engram before optional prefill-skip.
# NODE_RUN3_BUDGET_MIN [180] gates prefill-skip only (246 runs it on the estimates); DSPARK_KS=4 limits the k sweep.
# REL, RANK_CACHE, MODEL_DIR [/workspace] and NODE_RUNS [lab/runs] as node-run.sh reads them.
set -uo pipefail
# Run 7 is a print-only plan until containment/source-safety prerequisites land.
if [[ "${1:-}" == --verify ]]; then
  shift
  root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  exec "${PYTHON:-$root/.venv/bin/python}" -I "$root/scripts/node-run7.py" plan "$@"
fi
# The outer guardian owns even setsid background conversion/cache jobs. A normal exit,
# failure or killed public runner must not leave work behind for the next plan.
if [[ "${NODE_RUN3_OWNED:-}" != 1 ]]; then
  root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  exec python3 "$root/scripts/node_step.py" -- env NODE_RUN3_OWNED=1 bash "$root/scripts/node-run3.sh" "$@"
fi
CPU=""
RUN5=""
CALIB=""
for arg in "$@"; do
  case "$arg" in
    --cpu) CPU=--cpu ;; --run5) RUN5=1 ;; --calib) CALIB=1 ;;
    *) echo "usage: $0 [--cpu] [--run5 | --calib]" >&2; exit 2 ;;
  esac
done
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 2
MODEL_DIR=${MODEL_DIR:-/workspace}
REL=${REL:-$MODEL_DIR/DeepSeek-V4.1-Flash-1017}
REF_HOME=${REF_HOME:-$MODEL_DIR/ref-check}
RANK_CACHE=${RANK_CACHE:-$MODEL_DIR/rank-cache}
RANK_CACHE_TP=${RANK_CACHE_TP:-$MODEL_DIR/rank-cache-tp}
export MODEL_DIR REL RANK_CACHE
# the node runs as root, and mpirun (nvshmem-selftest.sh, nvshmem-alpha.sh, the benches) refuses root without these
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
T0=${NODE_T0:-$(date +%s)}
BUDGET_MIN=${NODE_RUN3_BUDGET_MIN:-320}
SHA=$(git rev-parse --short HEAD 2>/dev/null || head -c 7 SOURCE_REVISION 2>/dev/null || echo unknown)
RUN=${NODE_RUNS:-$REPO/lab/runs}/node-run3-$(date -u +%Y%m%dT%H%M%SZ)-$SHA
mkdir -p "$RUN" || { echo "NODE-RUN3: FAIL cannot create $RUN"; exit 1; }
exec > >(tee -a "$RUN/node-run3.txt") 2>&1

# name|estimate min|timeout min|the verdict line's pattern (grep -E, no |: it is the field separator)
STEPS=(  # by value: if the node dies mid-plan, the steps that matter most have run
  "setup|25|35|^NODE-RUN four: "
  "selftest|2|5|^NVSHMEM-SELFTEST: "
  "alpha|3|6|^NVSHMEM-ALPHA: "
  "alpha-split|1|4|^NVSHMEM-ALPHA-SPLIT: "
  "rank-cache|3|15|^RANK-CACHE: "
  "accept|45|60|^DSPARK-ACCEPT: [A-Z]"
  "dspark|15|30|^DSPARK-STEP: "
  "dspark-k|22|40|^DSPARK-K: [A-Z]"
  "dspark-profile|15|30|^MPK-PROFILE dspark: "
  "prefill-skip|45|65|^PREFILL-SKIP-AB: [A-Z]"
  "bench|25|95|^NODE-RUN four: "
  "bench-ep|25|45|^NODE-RUN four: "
  "profile|20|30|^MPK-PROFILE: "
  "ref-l2|15|25|^REFERENCE-CHECK: "
  "ref-l4|10|15|^REFERENCE-CHECK layers 4: "
  "index-fp4|8|20|^INDEX-FP4-PROOF: "
  "bench-tile512|25|45|^NODE-RUN four: "
  "hop|5|10|^HOP-LATENCY: "
  "ref-full|40|45|^REFERENCE-CHECK full: "
  "profile-prefetch|20|30|^NEXT-PREFETCH-AB: [A-Z]"
  "bench-local|25|95|^BENCH-eight-W4A8: "
  "ref-engram|30|45|^REFERENCE-CHECK engram: "
  "collect|3|10|^COLLECT final: "
)
GATED="prefill-skip bench-tile512 ref-full profile-prefetch bench-local"  # run only when the budget holds them, in plan order
MEGAKERNEL="ref-l2 ref-l4 ref-full ref-engram profile profile-prefetch bench dspark dspark-k dspark-profile prefill-skip bench-tile512 bench-ep"  # world 4: need the self-test
if [[ -n "$RUN5" ]]; then  # run 5: the six and the agent set in accept, the DSpark steps on them, Engram last
  export ACCEPT_SET=all DSPARK_PROMPTS=all
  NODE_RUN3_STEPS=${NODE_RUN3_STEPS:-setup selftest rank-cache accept dspark dspark-k bench ref-engram collect}
  STEPS=("${STEPS[@]/#accept|45|60|/accept|60|75|}")  # 10 prompts x 256 ids, not 6
fi
if [[ -n "$CALIB" ]]; then  # the calibration run: its own order, the topology before anything is paid for
  export ACCEPT_SET=all DSPARK_PROMPTS=all
  BUDGET_MIN=${NODE_RUN3_BUDGET_MIN:-180}
  STEPS+=("topo|1|2|^NODE-TOPO: " "alpha-ll|2|5|^NVSHMEM-ALPHA-LL: ")
  calib=()
  for want in topo setup selftest alpha alpha-ll rank-cache accept dspark dspark-k dspark-profile profile ref-engram prefill-skip collect; do
    for s in "${STEPS[@]}"; do [[ "${s%%|*}" == "$want" ]] && calib+=("${s/#accept|45|60|/accept|60|75|}"); done
  done
  STEPS=("${calib[@]}")
fi
if [[ -n "${NODE_RUN3_STEPS:-}" ]]; then
  keep=()
  for want in $NODE_RUN3_STEPS; do
    printf '%s\n' "${STEPS[@]}" | cut -d'|' -f1 | grep -qx "$want" \
      || { echo "NODE-RUN3: FAIL NODE_RUN3_STEPS names $want, not a step of the plan"; exit 1; }
  done
  for s in "${STEPS[@]}"; do [[ " $NODE_RUN3_STEPS " == *" ${s%%|*} "* ]] && keep+=("$s"); done
  STEPS=("${keep[@]}")
fi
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
    alpha-split) echo "WORLD=4 ALPHA_DIR=$RUN/alpha bash scripts/nvshmem-alpha.sh --variant split" ;;
    alpha-ll) echo "if grep -q -- '--variant split|ll' scripts/nvshmem-alpha.sh; then WORLD=4 ALPHA_DIR=$RUN/alpha" \
                   "bash scripts/nvshmem-alpha.sh --variant ll; else echo 'NVSHMEM-ALPHA-LL: SKIP nvshmem-alpha.sh has" \
                   "no --variant ll (patch 0056 not merged)'; fi" ;;
    topo) echo "WORLD=4 bash scripts/node-topo.sh" ;;
    rank-cache) echo "RUNS=$(printf %q "$RUN") W4A8_LOCAL_DIR=$(printf %q "$REL") bash scripts/bench-eight-w4a8.sh --fetch-only --world 4" \
                     "--model $(printf %q "$RANK_CACHE") && echo 'RANK-CACHE: PASS 4 rank manifests in $RANK_CACHE'" \
                     "|| { echo 'RANK-CACHE: FAIL bench-eight-w4a8.sh --fetch-only'; exit 1; }" ;;
    ref-l2) echo "bash scripts/node-reference-check.sh" ;;
    ref-l4) echo "bash scripts/node-reference-check.sh --layers 4" ;;
    accept) echo "bash scripts/node-reference-check.sh --accept" ;;
    index-fp4)
      local r l4
      r=$(printf %q "$REF_HOME")
      l4="\$(ls -d $r/runs/L4-P1100-* 2>/dev/null | sort | tail -n 1)"
      echo "[ -f $r/ckpt-L4/stamp.json ] || { echo 'INDEX-FP4-PROOF: SKIP no converted ckpt-L4 in $REF_HOME'; exit 0; };" \
           "L4=$l4; [ -f \"\$L4/prompt.json\" ] || { echo 'INDEX-FP4-PROOF: SKIP no L4-P1100 run with a prompt'; exit 0; };" \
           "$r/venv/bin/torchrun --nproc-per-node 4 scripts/node_reference.py indexcap --ref $r/inference" \
           "--ckpt $r/ckpt-L4 --layers 4 --layer 2 --prompt \"\$L4/prompt.json\" --to $(printf %q "$RUN/index-fp4")" \
           "|| { echo \"INDEX-FP4-PROOF: FAIL indexcap rc \$?\"; exit 1; };" \
           "source scripts/node-env.sh && \"\$PY\" scripts/index_fp4_proof.py $(printf %q "$RUN/index-fp4")" \
           "$(printf %q "$REL/config.json")" ;;
    ref-full) echo "bash scripts/node-reference-check.sh --full" ;;
    ref-engram) echo "bash scripts/node-reference-check.sh --engram --agent agent-fnmatch" ;;
    hop) echo "source scripts/node-env.sh && \"\$PY\" -m superinfer.mpk.adapters.mirage.hop_latency --out $RUN/hop" \
              "| tee $RUN/hop-latency.txt; for c in '' --cold; do \"\$PY\" -m" \
              "superinfer.mpk.adapters.mirage.hop_criteria --hop-log $RUN/hop-latency.txt \$c; done" ;;
    profile) echo "NODE_RUNS=$(printf %q "$RUN") bash scripts/node-profile.sh" ;;
    profile-prefetch)
      local r
      r=$(printf %q "$RUN")
      echo "NODE_RUNS=$r MPK_NEXT_PREFETCH=1 PROFILE_TAG=prefetch bash scripts/node-profile.sh;" \
           "source scripts/node-env.sh && \"\$PY\" scripts/prefetch_ab.py --off \"\$(ls -d $r/node-profile-* | tail -n 1)\"" \
           "--on \"\$(ls -d $r/node-prefetch-profile-* | tail -n 1)\"" ;;
    bench|bench-tile512|bench-ep)
      local alpha="" env=""
      [[ "${STATUS[alpha]:-}" == PASS && -f "$ALPHA_JSON" ]] && alpha=" --alpha-report $ALPHA_JSON"
      [[ "$1" == bench-tile512 ]] && env="MPK_ALLREDUCE_TILE_COLS=512 "
      # the default layout is tp, and its rank cache is built in the background after setup: wait for its lock
      [[ "$1" == bench ]] && env="RANK_CACHE=$(printf %q "$RANK_CACHE_TP") " && \
        echo -n "flock $(printf %q "$RANK_CACHE_TP.lock") true && "
      [[ "$1" == bench-ep ]] && env="MPK_MOE_LAYOUT=ep "
      echo "$clean ${env}NODE_T0=\$(date +%s) BENCH_WARMUP=2 NODE_RUN_BENCH='bash scripts/bench-eight-w4a8.sh --world 4 --model \"\$RANK_CACHE\"$alpha' bash scripts/node-run.sh four $CPU --bench-only" ;;
    dspark) echo "NODE_RUNS=$(printf %q "$RUN") DSPARK_BASE=1 bash scripts/node-dspark.sh" ;;
    dspark-k) echo "NODE_RUNS=$(printf %q "$RUN") DSPARK_BASELINE=\"\$(ls $(printf %q "$RUN")/node-dspark-*/base/result.json" \
                   "2>/dev/null | head -n 1)\" bash scripts/node-dspark-k.sh" ;;
    dspark-profile) echo "NODE_RUNS=$(printf %q "$RUN") bash scripts/node-profile.sh --dspark" ;;
    prefill-skip)  # the step graph with MPK_PREFILL_SKIP 0, 1, then 1 at MPK_PREFILL_ROWS=8, on the same prompts, held
      local r base  # to the dspark run's base ids
      r=$(printf %q "$RUN")
      base="DSPARK_BASELINE=\"\$(ls $r/node-dspark-*/base/result.json 2>/dev/null | head -n 1)\""
      echo "for s in 0 1 8; do NODE_RUNS=$r/prefill-skip-\$s DSPARK_BASE=0 DSPARK_CAP_MIN=20 MPK_PREFILL_SKIP=\$(( s > 0 ))" \
           "MPK_PREFILL_ROWS=\$( (( s == 8 )) && echo 8) $base bash scripts/node-dspark.sh; done; source scripts/node-env.sh &&" \
           "\"\$PY\" scripts/prefill_skip_ab.py --off \"\$(ls -d $r/prefill-skip-0/node-dspark-* | tail -n 1)\"" \
           "--on \"\$(ls -d $r/prefill-skip-1/node-dspark-* | tail -n 1)\" --rows \"\$(ls -d $r/prefill-skip-8/node-dspark-* | tail -n 1)\"" ;;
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
echo "NODE-RUN3: plan $total min estimated with the budget-gated ${GATED// /, }, $(( total - gated )) without; each step's timeout caps it"

declare -A STATUS
SELFTEST_LINE="selftest is not in this plan"
printf 'step\tstatus\test_min\tmin\tverdict\n' > "$RUN/summary.tsv"
for i in "${!STEPS[@]}"; do
  s=${STEPS[$i]}
  name=$(field "$s" 1) est=$(field "$s" 2) cap=$(field "$s" 3) pat=$(field "$s" 4)
  log=$RUN/$(( i + 1 ))-$name.log
  start=$(date +%s)
  cmd=$(command_of "$name")
  [[ " $MEGAKERNEL " == *" $name "* && "${ALLREDUCE:-nvls}" == oneshot ]] && \
    cmd="export MPK_ALLREDUCE=oneshot; $cmd"
  over="NODE_RUN_$(tr 'a-z-' 'A-Z_' <<< "$name")"
  line=""
  rc=0
  if [[ " $MEGAKERNEL " == *" $name "* && "${STATUS[selftest]:-}" != PASS ]]; then
    status=SKIP line="needs NVSHMEM-SELFTEST: PASS (the P2P-only megakernel traps without P2P atomics); step 2: $SELFTEST_LINE"
  elif [[ "$name" == profile* && -z "${!over:-}" && ! -f scripts/node-profile.sh ]]; then
    status=SKIP line="scripts/node-profile.sh absent"
  elif [[ " $GATED " == *" $name "* ]] && \
       (( $(elapsed) + est + $(for t in "${STEPS[@]:i+1}"; do [[ " $GATED " == *" $(field "$t" 1) "* ]] || echo -n "+$(field "$t" 2)"; done) > BUDGET_MIN )); then
    status=SKIP line="no time: T+$(elapsed) + $est min and the later ungated steps' estimates pass the budget T+$BUDGET_MIN"
  else
    limit=${NODE_RUN3_TIMEOUT_S:-$(( 60 * cap ))}
    if [[ "$name" == setup && -z "${NODE_RUN3_TIMEOUT_S:-}${NODE_RUN_SETUP:-}" ]]; then
      # node-run owns the rate-adjusted deadline; this outer cap is only its absolute ceiling + signal grace.
      ceiling=${NODE_SETUP_MAX_MIN:-120}
      [[ "$ceiling" =~ ^[1-9][0-9]*$ ]] || { echo 'NODE-RUN3: FAIL NODE_SETUP_MAX_MIN must be positive; rate not measured'; exit 1; }
      limit=$(( T0 + 60 * ceiling - $(date +%s) + 30 )); (( limit > 0 )) || limit=1
      echo "NODE-RUN3: setup deadline follows measured rate in node-run.sh; outer ceiling T+$ceiling min + 30 s"
    fi
    echo "STEP $(( i + 1 )) $name: T+$(elapsed), timeout $limit s, est $est min, log $log"
    echo "COMMAND: $cmd" > "$log"
    guard=(--gpu-idle)
    [[ "$name" == collect || "$name" == topo ]] && guard=()  # read-only evidence/topology, no compute
    python3 scripts/node_step.py --timeout "$limit" "${guard[@]}" -- bash -c "$cmd" >> "$log" 2>&1; rc=$?
    tail -n 5 "$log"
    line=$(grep -E "$pat" "$log" | tail -n 1)
    if (( rc == 125 || rc == 137 )); then
      status=FAIL line="owned-step cleanup could not be verified; ending plan"
    elif (( rc == 124 )); then
      status=TIMEOUT line="killed after $limit s${line:+; last: $line}"
      if [[ "$name" == setup ]]; then
        rate_note='rate not measured'
        for rate_file in "$RUN"/node-run-four-*/download.rate; do
          [[ ! -s "$rate_file" ]] || { read -r sample rate < "$rate_file"; rate_note="rate $rate MB/s"; }
        done
        line+="; $rate_note"  # timeout kills tee too, so the child's final FAIL may never reach the step log
      fi
    elif (( rc != 0 )); then
      status=FAIL line="exit $rc${line:+; $line}"
    elif [[ "$name" == collect ]]; then
      [[ $rc == 0 && "$line" =~ ^COLLECT\ final:\ [0-9a-f]{32}\  ]] && status=PASS || status=FAIL
    elif [[ "$line" =~ ^[^:]*:\ PASS( |$) ]]; then
      status=PASS
    elif [[ "$line" =~ ^[^:]*:\ SKIP( |$) ]]; then  # the step's own SKIP, naming what it lacks
      status=SKIP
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
    tp=${NODE_RUN_TP_CACHE:-"source scripts/node-env.sh && export W4A8_LOCAL_DIR=$(printf %q "$REL") && \
export RUNS=$(printf %q "$RUN") && { bash scripts/bench-eight-w4a8.sh --fetch-only --world 4 --model \
$(printf %q "$RANK_CACHE_TP") || { echo 'STORED-CACHE: FAIL the tp --fetch-only'; exit 1; }; } && \
\"\$PY\" scripts/stored_rank_cache.py --model $(printf %q "$RANK_CACHE_TP") --world 4"}
    mkdir -p "$(dirname "$RANK_CACHE_TP")"
    setsid flock "$RANK_CACHE_TP.lock" bash -c "$tp" > "$RUN/tp-cache.log" 2>&1 < /dev/null &
    echo "TP-CACHE: started in the background (pid $!), log $RUN/tp-cache.log"
  fi
  l4=$(ls -d "$REF_HOME"/runs/L4-P1100-* 2>/dev/null | sort | tail -n 1)
  if [[ "$name" == ref-l4 && ( -n "${NODE_RUN_ACT_QUANT:-}" || -f "$l4/reference.json" ) ]]; then
    aq=${NODE_RUN_ACT_QUANT:-"REL=$(printf %q "$REL") RUNS=$(printf %q "$REF_HOME/runs") OUT=$(printf %q "$RUN/act-quant") \
THREADS=\$(nproc) FORCE_L4=1 nice -n 10 bash scripts/cpu-act-quant.sh"}
    setsid bash -c "$aq" > "$RUN/act-quant.log" 2>&1 < /dev/null &
    echo "CPU-ACT-QUANT: started in the background (pid $!), log $RUN/act-quant.log"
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
  # what to pull now: the step's log and the run directories it names (the nested node-run, reference, profile ones),
  # a named file standing for its directory (accept's `log <REF_HOME>/runs/accept-*/accept.log`: accept.json, routes.json)
  dirs=$( [[ -f "$log" ]] && grep -aoE '/[A-Za-z0-9_.:/-]+' "$log" | while read -r d; do
            [[ -f "$d" ]] && d=$(dirname "$d")
            [[ -d "$d" && ( "$d" == "$RUN"/* || "$d" == "$MODEL_DIR"/*/runs/* || "$d" == "$REPO"/lab/runs/* ) ]] && echo "$d"
          done | sort -u | head -n 8 | tr '\n' ' ')
  echo "PULL $(( i + 1 )) $name: $log${dirs:+ $dirs}"
  [[ "$name" == selftest ]] && echo "NODE-RUN3: allreduce $ALLREDUCE ($why) for ${MEGAKERNEL// /, }"
  if (( rc == 125 || rc == 137 )); then
    echo "NODE-RUN3: FAIL containment verification failed; no later steps may launch"
    break
  fi
  if [[ "$name" == topo && "$status" != PASS ]]; then
    echo "NODE-RUN3: topo $status: the plan ends here, before setup; destroy the instance"
    break
  fi
done

echo
if [[ -f "$RUN/convert.log" ]]; then
  line=$(grep -a '^CONVERT: ' "$RUN/convert.log" | tail -n 1)
  echo "${line:-CONVERT: still running or no verdict; $RUN/convert.log}"
fi
if [[ -f "$RUN/act-quant.log" ]]; then
  grep -a '^CPU-ACT-QUANT' "$RUN/act-quant.log" | tail -n 7 | grep . || echo "CPU-ACT-QUANT: still running; $RUN/act-quant.log"
fi
if [[ -f "$RUN/tp-cache.log" ]]; then
  line=$(grep -a '^STORED-CACHE: ' "$RUN/tp-cache.log" | tail -n 1)
  echo "${line:-STORED-CACHE: still running or no verdict; $RUN/tp-cache.log}"
fi
# the background jobs have no step of their own: their logs and act-quant's directory (the L2, L4 and L4-kv json)
bg=$(for f in "$RUN/convert.log" "$RUN/tp-cache.log" "$RUN/act-quant.log" "$RUN/act-quant"; do
       [[ -e "$f" ]] && echo "$f"; done | tr '\n' ' ')
[[ -n "$bg" ]] && echo "PULL background: ${bg% }"
echo "NODE-RUN3 summary (T+$(elapsed) min, $RUN/summary.tsv):"
awk -F'\t' '{printf "%-12s %-8s %6s %5s  %s\n", $1, $2, $3, $4, $5}' "$RUN/summary.tsv"
counts=""
for st in PASS FAIL TIMEOUT SKIP; do counts+="$(cut -f2 "$RUN/summary.tsv" | grep -cx "$st") $st, "; done
echo "NODE-RUN3: ${counts%, } of ${#STEPS[@]} steps in $(elapsed) min; $RUN"
grep -qxE 'FAIL|TIMEOUT' <(cut -f2 "$RUN/summary.tsv") && exit 1 || exit 0
