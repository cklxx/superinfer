#!/usr/bin/env bash
# One node-side command for a multi-card stage: setup to NODE-PREFLIGHT: PASS, then the capped bench, then the
# evidence check, all into one run directory. The launch guard's abort points are enforced by wall clock from the
# boot (NODE_T0): setup has an attempt-relative estimate under an absolute ceiling (node_setup.py), and the
# bench is capped so its verdict line exists by T+120 (unchanged; use --setup-only for a slower setup).
# The last line is `NODE-RUN <stage>: PASS <run dir>` or `NODE-RUN <stage>: FAIL <why>`.
#
#   NODE_T0=<boot epoch> bash scripts/node-run.sh four|eight [--cpu] [--setup-only | --bench-only]
#
# REL        the release snapshot the bench links from (W4A8_LOCAL_DIR) [$MODEL_DIR/DeepSeek-V4.1-Flash-1017]: the
#            pinned deepseek-ai/DeepSeek-V4.1-Flash-1017 @ 1bae0e10 (docs/checkpoint-v41.md), as every run used it
# RANK_CACHE the bench's --model, outside REL [$MODEL_DIR/rank-cache]; MODEL_DIR [/workspace]
# NODE_T0    epoch seconds of the boot; the abort times count from it [now]
# NODE_RUNS  where the run directory goes [lab/runs]
# --cpu      the desktop rehearsal: no download, no install, no build (the venv is left as it is); setup is
#            preflight-node.sh STAGE alone, which fails by name without the cards
# --setup-only  stop after NODE-PREFLIGHT: PASS (`NODE-RUN <stage>: PASS setup`); --bench-only  no setup: the bench
#            and the evidence alone, on a node already set up (scripts/node-run3.sh runs its steps through both)
# NODE_RUN_SETUP and NODE_RUN_BENCH override the setup and bench commands (tests use them to reach the bench without
# a node); NODE_RUN_HANG_S [600] and NODE_RUN_POLL_S [10] time the hang watch; BENCH_WARMUP [2].
# Setup, by default: the snapshot download in the background (when REL does not hold 48 shards; hf_xet
# high-performance, else hf_transfer), then node-bootstrap.sh --stage STAGE, then, once the download has ended,
# node-preflight.sh REL. DOWNLOAD_RATE_S [60] samples the default route's /proc/net/dev rx bytes. Adaptive setup
# starts with 30 minutes from this attempt's start minute; each sample may extend it to attempt start plus
# ceil(510286023000 / MB/s / 60e6) + NODE_SETUP_ALLOWANCE_MIN [15], capped at absolute NODE_SETUP_MAX_MIN [120].
# This full-payload MODEL is conservative on retries, not verified-byte progress: RX includes other traffic.
# The default floor fits the full payload into the attempt's remaining ceiling window after allowance (at least
# one minute). DOWNLOAD_MIN_MBS overrides this floor. NODE_SETUP_MIN instead fixes the boot-relative deadline.
# Faster/repeated samples never shorten or slide the deadline; no sample keeps the attempt's initial budget.
# These limits do not extend the run's billing/destroy deadline. NODE_RUN_DOWNLOAD, NODE_RUN_BOOTSTRAP and
# NODE_RUN_RX (a command printing an rx byte count) stand in for the download, bootstrap and counter in tests.
set -uo pipefail
STAGE=${1:-}
CPU=0
ONLY=""
usage() { echo "usage: $0 four|eight [--cpu] [--setup-only | --bench-only]" >&2; exit 2; }
for a in "${@:2}"; do
  case "$a" in --cpu) CPU=1 ;; --setup-only) ONLY=${ONLY:+x}setup ;; --bench-only) ONLY=${ONLY:+x}bench ;; *) usage ;; esac
done
[[ "$ONLY" == x* ]] && usage
case "$STAGE" in four) WORLD=4 ;; eight) WORLD=8 ;; *) usage ;; esac
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 2
source scripts/node-env.sh
MODEL_DIR=${MODEL_DIR:-/workspace}
REL=${REL:-$MODEL_DIR/DeepSeek-V4.1-Flash-1017}
RANK_CACHE=${RANK_CACHE:-$MODEL_DIR/rank-cache}
export MODEL_DIR RANK_CACHE W4A8_LOCAL_DIR=$REL
(( CPU )) && export CUDA_VISIBLE_DEVICES=""
T0=${NODE_T0:-$(date +%s)}
SHA=$(git rev-parse --short HEAD 2>/dev/null || head -c 7 SOURCE_REVISION 2>/dev/null || echo unknown)
RUN=${NODE_RUNS:-$REPO/lab/runs}/node-run-$STAGE-$(date -u +%Y%m%dT%H%M%SZ)-$SHA
mkdir -p "$RUN" || { echo "NODE-RUN $STAGE: FAIL cannot create $RUN"; exit 1; }
exec > >(tee -a "$RUN/node-run.txt") 2>&1
verdict() { echo "NODE-RUN $STAGE: $*"; [[ "$1" == PASS ]] && exit 0 || exit 1; }
setup_rate() {
  local stamp rate
  if [[ -s "$RUN/download.rate" ]] && read -r stamp rate < "$RUN/download.rate"; then printf 'rate %s MB/s' "$rate"
  else printf 'rate not measured'; fi
}
trap 'verdict FAIL "interrupted by a signal at T+$(( ($(date +%s) - T0) / 60 )) min; $(setup_rate); see $RUN/node-run.txt"' INT TERM HUP

# the abort minutes come from the guard (stdlib only, so the system python3 can read them before the venv exists)
read -r SETUP_MIN VERDICT_MIN < <(python3 -c "
import sys; sys.path.insert(0, '.')
from scripts.launch_guard import STAGES
aborts = STAGES['$STAGE'].aborts
print(aborts[0][0], next(m for m, what in aborts if 'verdict line' in what))") \
  || verdict FAIL "cannot read the $STAGE abort points from scripts/launch_guard.py"
left() { echo $(( T0 + 60 * $1 - $(date +%s) )); }  # seconds until T+$1
echo "NODE-RUN $STAGE: commit $SHA, run dir $RUN, T0 $(date -d "@$T0" +%H:%M:%S)${NODE_T0:+ (NODE_T0)}"
[[ -n "${NODE_T0:-}" ]] || echo "NODE-RUN $STAGE: T0 is now; pass NODE_T0=<boot epoch> so the abort times count from the boot"
python3 -m scripts.launch_guard deadline "$STAGE" --start "$T0"
echo 'SETUP budget: the setup deadline above is initial; NODE_SETUP_MIN or the measured-rate budget replaces it; other deadlines unchanged'

# 1. setup, killed at T+SETUP_MIN; it must end in NODE-PREFLIGHT: PASS
rate_watch() {  # <download pid>: atomic samples for the deadline owner (node_setup.py)
  local s=${DOWNLOAD_RATE_S:-60} iface rx0 rx1 mbs t0 t1
  [[ "$s" =~ ^[1-9][0-9]*$ ]] || { echo 'SETUP download: FAIL DOWNLOAD_RATE_S must be positive; rate not measured'; return 1; }
  iface=$(awk '$2 == "00000000" {print $1; exit}' /proc/net/route 2>/dev/null)
  rx() { if [[ -n "${NODE_RUN_RX:-}" ]]; then bash -c "$NODE_RUN_RX"
         else sed -n "s/^ *$iface: *//p" /proc/net/dev | awk '{print $1}'; fi; }
  while [[ ! -e "$RUN/download.started" ]]; do kill -0 "$1" 2>/dev/null || return 0; sleep 1; done
  rx0=$(rx); t0=$(date +%s%N)
  while kill -0 "$1" 2>/dev/null; do
    sleep "$s"
    kill -0 "$1" 2>/dev/null || return 0
    rx1=$(rx); t1=$(date +%s%N)
    [[ "$rx0" =~ ^[0-9]+$ && "$rx1" =~ ^[0-9]+$ ]] || { echo "SETUP download: no rx counter for '${iface:-?}'; initial deadline retained"; return 0; }
    mbs=$(( (rx1 - rx0) * 1000 / (t1 - t0) ))
    printf '%s %s\n' "$t1" "$mbs" > "$RUN/download.rate.tmp"
    mv "$RUN/download.rate.tmp" "$RUN/download.rate"
    echo "SETUP download: $mbs MB/s over $s s (rx ${iface:-?})"
    rx0=$rx1; t0=$t1
  done
}
setup_default() {
  local download=""
  if (( CPU )); then
    echo "SETUP --cpu: no download, no install, no build"
    bash scripts/preflight-node.sh "$STAGE" || return 1
    bash scripts/node-preflight.sh --cpu --bootstrap
    return
  fi
  if [[ $(ls "$REL"/*.safetensors 2>/dev/null | wc -l) != 48 ]]; then
    echo "SETUP download: $REL has $(ls "$REL"/*.safetensors 2>/dev/null | wc -l) of 48 shards; downloading, log $RUN/download.log"
    # NODE_RUN_DOWNLOAD stands in for the whole of it in the tests; its lines go to the setup log by fd 3
    ( [[ -z "${NODE_RUN_DOWNLOAD:-}" ]] || { : > "$RUN/download.started"; exec bash -c "$NODE_RUN_DOWNLOAD"; }
      # the CUDA images ship neither (pytorch/pytorch:2.7.0-cuda12.8, run 3 attempt 1: ModuleNotFoundError at T+3); hub
      # 0.36 downloads Xet-backed repos with hf_xet, hf_transfer is the fallback; a PEP 668 python needs the second try
      python3 -c 'import huggingface_hub, hf_xet, hf_transfer' 2>/dev/null \
        || python3 -m pip install -q 'huggingface_hub[hf_xet]<1' hf_transfer \
        || python3 -m pip install -q --break-system-packages 'huggingface_hub[hf_xet]<1' hf_transfer \
        || echo "SETUP download: pip could not install huggingface_hub hf_xet hf_transfer, see $RUN/download.log" >&3
      # the pinned release, 16 workers. hf_xet high-performance: 1097-1111 MB/s on 10 GbE hosts against hf_transfer's
      # 898-902 (/data/tmp/probe/findings.md, 2026-10-28); without hf_xet, hf_transfer as in the runs of 2026-10-27
      if python3 -c 'import hf_xet' 2>/dev/null; then
        echo "SETUP download: hf_xet, HF_XET_HIGH_PERFORMANCE=1, 16 workers" >&3
        export HF_HUB_ENABLE_HF_TRANSFER=0 HF_XET_HIGH_PERFORMANCE=1
      else
        echo "SETUP download: no hf_xet: hf_transfer, 16 workers" >&3
        export HF_HUB_ENABLE_HF_TRANSFER=$(python3 -c 'import hf_transfer' 2>/dev/null && echo 1 || echo 0)
      fi
      exec 3>&-
      : > "$RUN/download.started"  # the rate window starts here, after the pip install
      exec python3 -c 'import sys; from huggingface_hub import snapshot_download as s
s("deepseek-ai/DeepSeek-V4.1-Flash-1017", revision="1bae0e1088993b9b82de08f59de5be5a34e42170", local_dir=sys.argv[1], max_workers=16)' \
        "$REL" ) 3>&1 > "$RUN/download.log" 2>&1 &
    download=$!
    # node_setup.py consumes these samples and owns the deadline and the entire setup process group.
    rate_watch "$download" &
    watch=$!
  fi
  bash -c "${NODE_RUN_BOOTSTRAP:-bash scripts/node-bootstrap.sh --stage $STAGE}" \
    || { [[ -n "$download" ]] && kill "$download"; return 1; }
  if [[ -n "$download" ]]; then
    echo "SETUP download: waiting for pid $download"
    wait "$download" || { echo "SETUP download: FAIL, see $RUN/download.log"; tail -n 3 "$RUN/download.log"; return 1; }
    kill "$watch" 2>/dev/null
  fi
  bash scripts/node-preflight.sh "$REL"
}
if [[ "$ONLY" == bench ]]; then
  echo "STEP setup: skipped (--bench-only)"
else
  SETUP_MIN=${NODE_SETUP_MIN-$SETUP_MIN}
  [[ "$SETUP_MIN" =~ ^[1-9][0-9]*$ ]] || verdict FAIL 'NODE_SETUP_MIN must be positive; rate not measured'
  if [[ ${NODE_SETUP_MIN+x} ]]; then
    budget=$(left "$SETUP_MIN")
    (( budget > 0 )) || verdict FAIL "T+$SETUP_MIN passed before setup started: no NODE-PREFLIGHT: PASS; destroy the instance; rate not measured"
    echo "STEP setup: initially until T+$SETUP_MIN ($budget s); explicit boot-relative deadline"
  else
    echo "STEP setup: adaptive attempt-relative initial $SETUP_MIN min; absolute ceiling T+${NODE_SETUP_MAX_MIN:-120}"
  fi
  export -f setup_default rate_watch; export STAGE CPU REL RUN
  python3 scripts/node_setup.py --start "$T0" --initial "$SETUP_MIN" --rate "$RUN/download.rate" \
    --state "$RUN/setup.budget" -- bash -c "${NODE_RUN_SETUP:-setup_default}" > "$RUN/setup.log" 2>&1; rc=$?
  RATE=unmeasured
  [[ ! -f "$RUN/setup.budget" ]] || read -r SETUP_MIN RATE < "$RUN/setup.budget"
  rate_note="rate $RATE MB/s"; [[ "$RATE" != unmeasured ]] || rate_note='rate not measured'
  cat "$RUN/setup.log"
  if (( rc == 124 || rc == 137 )); then
    verdict FAIL "T+$SETUP_MIN: setup still running at the abort point, no NODE-PREFLIGHT: PASS; destroy the instance; $rate_note"
  fi
  if (( rc != 0 )) || ! grep -q '^NODE-PREFLIGHT: PASS' "$RUN/setup.log"; then
    rows=$(sed -nE 's/^FAIL ([a-z0-9-]+):.*/\1/p' "$RUN/setup.log" | paste -sd, - | sed 's/,/, /g')
    last=$(grep -E '^(PREFLIGHT-NODE|NODE-PREFLIGHT)[ :].*FAIL|^node-bootstrap: |^SETUP download: FAIL' "$RUN/setup.log" | tail -n 1)
    verdict FAIL "T+$SETUP_MIN gate: setup exited $rc without NODE-PREFLIGHT: PASS: ${last:-see $RUN/setup.log}${rows:+ (FAIL rows: $rows)}; $rate_note"
  fi
  [[ "$ONLY" == setup ]] && verdict PASS "setup: NODE-PREFLIGHT: PASS at T+$(( ($(date +%s) - T0) / 60 )) min"
fi

# 2. the bench, capped so that its verdict line exists by T+VERDICT_MIN (2 min kept for the wrapper's own lines)
cap=$(( ($(left "$VERDICT_MIN") - 120) / 60 ))
(( cap > 90 )) && cap=90
(( cap >= 5 )) || verdict FAIL "T+$VERDICT_MIN gate: $cap min left for the bench, need >= 5; destroy the instance"
# A first-number run: 2 warmups, not the 100 x 2048+256 protocol (about an hour with no line until it ends). After
# [MPK INIT] the first `warmup 1/` line must follow within NODE_RUN_HANG_S (10 min); on 2026-10-27 the kernel hung
# there and nothing told a hang from slow warmups.
export BENCH_WARMUP=${BENCH_WARMUP:-2}
HANG_S=${NODE_RUN_HANG_S:-600}
echo "STEP bench: LAUNCH_CAP_MIN=$cap (verdict by T+$VERDICT_MIN), BENCH_WARMUP=$BENCH_WARMUP, hang after [MPK INIT] at $HANG_S s"
export W4A8_DROP_ENGRAM=1 LAUNCH_CAP_MIN=$cap RUNS="$RUN" WORLD
setsid bash -c "${NODE_RUN_BENCH:-bash scripts/bench-eight-w4a8.sh --world \"\$WORLD\" --model \"\$RANK_CACHE\"}" &
pid=$!
trap 'kill -TERM -- -$pid 2>/dev/null; verdict FAIL "interrupted by a signal at T+$(( ($(date +%s) - T0) / 60 )) min; see $RUN/node-run.txt"' INT TERM HUP
init_at=""
while kill -0 "$pid" 2>/dev/null; do
  sleep "${NODE_RUN_POLL_S:-10}"
  logs=$(ls -d "$RUN"/bench-eight-w4a8-* 2>/dev/null | tail -n 1)
  [[ -n "$logs" ]] || continue
  if [[ -z "$init_at" ]] && grep -qs '\[MPK INIT\]' "$logs"/console.txt "$logs"/rank-*.stdout; then
    init_at=$(date +%s); echo "BENCH: [MPK INIT] seen at T+$(( (init_at - T0) / 60 )) min; waiting for warmup 1/"
  fi
  if [[ -n "$init_at" ]] && ! grep -qs 'warmup 1/' "$logs"/console.txt "$logs"/rank-*.stdout \
     && (( $(date +%s) - init_at >= HANG_S )); then
    kill -TERM -- -"$pid" 2>/dev/null; sleep 5; kill -KILL -- -"$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    verdict FAIL "bench: no 'warmup 1/' line within $HANG_S s of [MPK INIT]: the kernel hangs; collect, then destroy the instance"
  fi
done
wait "$pid"
bench=$(ls -d "$RUN"/bench-eight-w4a8-* 2>/dev/null | tail -n 1)
line=$(tail -n 1 "$bench/console.txt" 2>/dev/null)
[[ "$line" == "BENCH-eight-W4A8: PASS "* ]] || verdict FAIL "bench: ${line:-no verdict line in ${bench:-$RUN}/console.txt}"

# 3. the evidence, from the files the bench wrote
"$PY" -m scripts.launch_guard evidence "$STAGE" "$bench" > "$RUN/evidence.txt" 2>&1
cat "$RUN/evidence.txt"
green=$(tail -n 1 "$RUN/evidence.txt")
[[ "$green" == "LAUNCH-EVIDENCE $STAGE: GREEN"* ]] || verdict FAIL "evidence: ${green:-no LAUNCH-EVIDENCE line}"
echo "COLLECT: bash scripts/node-collect.sh final, pull its tarball, compare md5, then destroy"
verdict PASS "$bench"
