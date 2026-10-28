#!/usr/bin/env bash
# The in-kernel DSpark step graph on the node, world 4, after node-run.sh's setup (one command, about 20 min: the
# bench's ~6.5 min load and ~5 min compile, then one launch per prompt):
#
#   bash scripts/node-dspark.sh [--dry-run]
#
# superinfer.mpk.adapters.mirage.dspark_launch: 4 MPI ranks, each the step graph (target verify over k + 1 rows,
# accept, the heads' first shift and draft-window store, the draft block, the Markov chain, eagle3_commit) cut for its
# rank, the main stack from RANK_CACHE/rank-<r>, mtp.* from REL; greedy decode of each prompt in one launch. It prints
# the accepted tokens per decode pass (tau) and the ITL per prompt and overall. The prompts are the newest accept run's
# (REF_HOME/runs/accept-*/prompts.json, node-reference-check.sh --accept), its accept.json the reference for the
# greedy prefix; without one, DSPARK_PROMPT [2048] seeded ids. Engram dropped (the bench's W4A8_DROP_ENGRAM scope).
# DSPARK_PROMPTS [accept] the set: agent or all take the newest accept-<set>-* run (node-reference-check.sh --accept
# with ACCEPT_SET=<set>) and its reference, or without one tokenize the set here by PY (node_reference.py prompts
# --set, chat.py's encoder: the coding-agent sessions), at most DSPARK_MAX_IDS [4096] ids each, no reference; no
# seeded fallback for them.
# DSPARK_WORLD [4] the ranks (mpirun -n), 8 on an eight-card node after node-run.sh eight: the rank cache must be
# that world's cut.
# DSPARK_K [5], DSPARK_OUT [256]; DSPARK_CAP_MIN [25] caps the run, inside node-run3's 30 min step, so a cap still
# prints the verdict. REL / RANK_CACHE / MODEL_DIR / REF_HOME as node-run.sh and node-reference-check.sh;
# MPK_ALLREDUCE as node-run3 exports it. DSPARK_BASE [1]: first MPK's non-speculative decoder on the same prompts
# (DSPARK-BASE:, its own load and compile, ~5 min), then the step graph held to its ids: every decoded id must equal
# them (strict verify commits the target's own argmax); 0 skips it, and DSPARK_BASELINE=<an earlier run's
# base/result.json> holds the step graph to those ids instead (node-dspark-k.sh). --dry-run: CPU only, every rank cut, mapped against the release headers and
# registered, no MPI and no GPU.
# Last line: `DSPARK-STEP: PASS tau=<tokens/pass> itl=<ms>ms tok/s=<n> ...` or `DSPARK-STEP: [DRY-RUN ]FAIL <why>`.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 2
source scripts/node-env.sh
MODEL_DIR=${MODEL_DIR:-/workspace}
REL=${REL:-$MODEL_DIR/DeepSeek-V4.1-Flash-1017}
RANK_CACHE=${RANK_CACHE:-$MODEL_DIR/rank-cache}
REF_HOME=${REF_HOME:-$MODEL_DIR/ref-check}
RUN=${NODE_RUNS:-$REPO/lab/runs}/node-dspark-$(date -u +%Y%m%dT%H%M%SZ)
args=(--world "${DSPARK_WORLD:-4}" --k "${DSPARK_K:-5}" --out "${DSPARK_OUT:-256}" --prompt "${DSPARK_PROMPT:-2048}")
case "${1:-}" in
  --dry-run) exec "$PY" -m superinfer.mpk.adapters.mirage.dspark_launch --dry-run "${args[@]}" ;;
  "") ;;
  *) echo "usage: $0 [--dry-run]" >&2; exit 2 ;;
esac
mkdir -p "$RUN" || { echo "DSPARK-STEP: FAIL cannot create $RUN"; exit 1; }
# the rank cache's fetch keeps one directory per release revision (bench_eight_w4a8.py fetch: RANK_CACHE/<rev>/rank-r)
cache=$(dirname "$(ls -d "$RANK_CACHE"/rank-0 "$RANK_CACHE"/*/rank-0 2>/dev/null | head -n 1)")
[[ -d "$cache/rank-0" ]] || { echo "DSPARK-STEP: FAIL no rank cache under $RANK_CACHE (node-run.sh four|eight --setup-only)"; exit 1; }
# a world-W cut is rank-0..W-1: a world-4 run on an eight-card cache would load slices that fit no slot
w=${DSPARK_WORLD:-4}
[[ -d "$cache/rank-$(( w - 1 ))" && ! -d "$cache/rank-$w" ]] \
  || { echo "DSPARK-STEP: FAIL $cache is not a world-$w rank cache (rank-0..$(( w - 1 ))); set DSPARK_WORLD"; exit 1; }
# every prompt must end in the release's generation prefix <｜Assistant｜><think> (node_reference.py thinkcheck): a python
# with tokenizers, the repo's or the reference's
TPY=""
for py in "$PY" "$REF_HOME/venv/bin/python"; do "$py" -c 'import tokenizers' 2> /dev/null && TPY=$py && break; done
think() { [[ -n "$TPY" ]] && "$TPY" scripts/node_reference.py thinkcheck --tokenizer "$REL/tokenizer.json" --prompts "$1"; }
SET=${DSPARK_PROMPTS:-accept}
case "$SET" in
  accept) accept=$(ls -d "$REF_HOME"/runs/accept-2* 2>/dev/null | tail -n 1) ;;  # accept-<time>, not accept-agent-*
  agent|all) accept=$(ls -d "$REF_HOME/runs/accept-$SET-"* 2>/dev/null | tail -n 1) ;;
  *) echo "DSPARK-STEP: FAIL DSPARK_PROMPTS=$SET: accept, agent or all"; exit 1 ;;
esac
if [[ -n "$accept" && -f "$accept/prompts.json" ]] && think "$accept/prompts.json"; then
  args+=(--prompts "$accept/prompts.json")
  [[ -f "$accept/accept.json" ]] && args+=(--reference "$accept/accept.json")
  echo "DSPARK-STEP prompts: $accept"
else
  # no accept run on this node yet (it runs later in node-run3), or one whose prompts predate <think>: the same six
  # prompts, tokenized here, so the non-speculative comparison runs on them; the reference-greedy prefix waits for an
  # accept run on them
  [[ -n "$accept" ]] && echo "DSPARK-STEP prompts: $accept's prompts fail the THINK-CHECK (or no tokenizers); not used"
  tok=("$TPY" scripts/node_reference.py prompts)
  [[ $SET == accept ]] || tok=("$PY" scripts/node_reference.py prompts --set "$SET" --max-ids "${DSPARK_MAX_IDS:-4096}")
  if [[ -n "$TPY" ]] && "${tok[@]}" --tokenizer "$REL/tokenizer.json" --to "$RUN/prompts.json" && think "$RUN/prompts.json"; then
    args+=(--prompts "$RUN/prompts.json")
    echo "DSPARK-STEP prompts: no $SET accept run with <think> under $REF_HOME/runs; the $SET prompts in $RUN/prompts.json, no reference"
  elif [[ $SET != accept ]]; then
    echo "DSPARK-STEP: FAIL the $SET prompts did not tokenize or fail the THINK-CHECK; $RUN"; exit 1
  else
    echo "DSPARK-STEP prompts: no accept run under $REF_HOME/runs and no tokenizers; one seeded prompt of ${DSPARK_PROMPT:-2048} ids (ending <｜Assistant｜><think>)"
  fi
fi
start=$(date +%s)
if [[ "${DSPARK_BASE:-1}" != 1 && -f "${DSPARK_BASELINE:-}" ]]; then  # an earlier run's non-speculative ids
  args+=(--baseline "$DSPARK_BASELINE")
  echo "DSPARK-STEP baseline: $DSPARK_BASELINE"
fi
if [[ "${DSPARK_BASE:-1}" == 1 ]]; then
  timeout --signal=INT --kill-after=60 "${DSPARK_CAP_MIN:-25}m" \
    "$PY" -m superinfer.mpk.adapters.mirage.dspark_launch --base --rank-cache "$cache" --release "$REL" \
    --logs "$RUN/base" "${args[@]}" > "$RUN/base.txt" 2>&1
  grep "^DSPARK-BASE: " "$RUN/base.txt" | tail -n 1
  if grep -q "^DSPARK-BASE: PASS" "$RUN/base.txt"; then
    args+=(--baseline "$RUN/base/result.json")
  else
    echo "DSPARK-STEP: the non-speculative run failed ($RUN/base.txt); the step graph runs without its ids"
  fi
fi
left=$(( ${DSPARK_CAP_MIN:-25} * 60 - ($(date +%s) - start) ))
(( left > 60 )) || { echo "DSPARK-STEP: FAIL capped at ${DSPARK_CAP_MIN:-25} min by the non-speculative run; $RUN"; exit 1; }
timeout --signal=INT --kill-after=60 "${left}s" \
  "$PY" -m superinfer.mpk.adapters.mirage.dspark_launch --rank-cache "$cache" --release "$REL" --logs "$RUN" \
  "${args[@]}" > "$RUN/launch.txt" 2>&1
rc=$?
grep -v "^DSPARK-STEP: " "$RUN/launch.txt" | tail -n 20
last=$(grep "^DSPARK-STEP: " "$RUN/launch.txt" | tail -n 1)
if [[ -n "$last" ]]; then
  [[ "$last" == *"$RUN"* ]] || last+="; $RUN"
  echo "$last"
  [[ "$last" == "DSPARK-STEP: PASS"* ]]
  exit
fi
(( rc == 124 || rc == 130 )) && echo "DSPARK-STEP: FAIL capped at ${DSPARK_CAP_MIN:-25} min; $RUN" \
  || echo "DSPARK-STEP: FAIL exit $rc with no verdict; $RUN/launch.txt"
exit 1
