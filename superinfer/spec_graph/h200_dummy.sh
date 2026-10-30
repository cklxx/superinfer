#!/usr/bin/env bash
# h200_dummy.sh OUT_DIR: 1xH200 reduced dummy-weight DSv4.1 run of the DSpark
# post-forward graph. Run inside the pinned vllm/vllm-openai container, from the
# root of an extracted `pack_overlay.sh <rev>` tarball. Stops at one hour.
#   0  node_check.sh            pinned image, nothing overlaid yet
#   1  stock baseline           image vLLM                   -> BASELINE-READY
#   2  node_check.sh --overlay  overlay this branch's vLLM files
#   3  flag off, twice          cross-run noise floor (IDs reported, not asserted)
#   4  flag on + in-process A/B -> CAPTURE-ATTEMPTED / CAPTURE-PASS
#   5  stale-hidden mutant      must fail the A/B; the installed helper is restored
#   6  next-step preparation    SUPERINFER_DSPARK_PREPARE_NEXT=1 + prep A/B -> PREP-PASS
#   7  two preparation mutants  stale positions, ignored new blocks: must fail
set -u
cd "$(dirname "$0")/../.." || exit 1
OUT=${1:?usage: h200_dummy.sh OUT_DIR}
mkdir -p "$OUT"
CONFIG=superinfer/spec_graph/v41_dummy
BENCH=superinfer/bench/spec_graph_v41.py
SP=${SITE_PACKAGES:-/usr/local/lib/python3.12/dist-packages}
HELPER=vllm/v1/worker/gpu/spec_decode/dspark/post_forward.py
DEADLINE=$(( $(date +%s) + 3600 ))
export TMPDIR=${TMPDIR:-/tmp} PYTHONSAFEPATH=1 VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_GPU_SYNC_CHECK=error VLLM_ALLOW_INSECURE_SERIALIZATION=1 HF_HUB_OFFLINE=1
# The dummy loader zeroes FP8 scales; keep the SM90 serving stack (default on
# since #485) out of the reduced model.
export SUPERINFER_ATTN_LAYER=0 SUPERINFER_SHARE_MLA_PLAN=0 SUPERINFER_MOE_GEMM=0 \
  SUPERINFER_MHC_SM90=0

step() {  # step NAME CMD...: run with the remaining budget, log to OUT/NAME.log
  local name=$1 left=$(( DEADLINE - $(date +%s) ))
  shift
  if [ "$left" -le 120 ]; then
    echo "CHECKPOINT: one-hour budget reached before $name"; exit 3
  fi
  echo "== $name ($left s left)"
  timeout --kill-after=30 "$left" "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  grep -hE '^(ALIGN-NODE|SCALES|WEIGHTS|TOKENS|ROUTER|FINITE|BASELINE|CAPTURE|IDS|MUTANT|PREP)|Error|PASS' \
    "$OUT/$name.log" | cut -c1-400
  echo "== $name rc=$rc"
  return $rc
}

step 0-node-check bash superinfer/align/node_check.sh || exit 1
step 1-stock python3 -I $BENCH --config $CONFIG --output "$OUT/stock.json" \
  || { echo "STATE: baseline-blocked"; exit 1; }
echo "STATE: baseline-ready"
step 2-overlay bash superinfer/align/node_check.sh --overlay || exit 1
VLLM_DSPARK_POST_FORWARD_GRAPH=0 step 3-off python3 -I $BENCH --config $CONFIG \
  --output "$OUT/off.json" --compare "$OUT/stock.json" || exit 1
VLLM_DSPARK_POST_FORWARD_GRAPH=0 step 3-off-repeat python3 -I $BENCH --config $CONFIG \
  --output "$OUT/off2.json" --compare "$OUT/off.json" || exit 1
VLLM_DSPARK_POST_FORWARD_GRAPH=1 step 4-on python3 -I $BENCH --config $CONFIG \
  --ab-steps 4 --output "$OUT/on.json" --compare "$OUT/off.json"
rc=$?
if grep -q '^CAPTURE-PASS' "$OUT/4-on.log" && [ $rc -eq 0 ]; then
  echo "STATE: capture-PASS"
elif grep -q '^CAPTURE-ATTEMPTED' "$OUT/4-on.log"; then
  echo "STATE: capture-attempted (no PASS)"; exit 1
else
  echo "STATE: baseline-ready (capture not attempted)"; exit 1
fi

cp "$SP/$HELPER" "$OUT/helper.orig.py"
python3 -I - "$SP/$HELPER" <<'EOF' || exit 1
import sys
from pathlib import Path
path = Path(sys.argv[1])
text = path.read_text()
old = "        srcs = [hidden, drafter_hidden, *aux]\n"
assert text.count(old) == 1, "mutant site changed"
new = old.replace("[hidden,", "[hidden if warmup else self.hidden,")
path.write_text(text.replace(old, new))
print("MUTANT INSTALLED: target hidden frozen after warmup")
EOF
VLLM_DSPARK_POST_FORWARD_GRAPH=1 step 5-mutant python3 -I $BENCH --config $CONFIG \
  --ab-steps 4 --output "$OUT/mutant.json"
rc=$?
if cp "$OUT/helper.orig.py" "$SP/$HELPER" && cmp -s "$HELPER" "$SP/$HELPER"; then
  echo "helper restored"
else
  echo "HELPER RESTORE FAILED"; exit 1
fi
if [ $rc -ne 0 ] && grep -qE 'AssertionError: A/B step [0-9]+: (outputs|graph state) differ' \
    "$OUT/5-mutant.log"; then
  echo "MUTANT REJECTED by the in-process A/B"
else
  echo "MUTANT NOT REJECTED (rc=$rc): the A/B gate is not trustworthy"; exit 1
fi
echo "DONE: capture-PASS with mutant rejected"

VLLM_DSPARK_POST_FORWARD_GRAPH=1 SUPERINFER_DSPARK_PREPARE_NEXT=1 step 6-prepare \
  python3 -I $BENCH --config $CONFIG --ab-steps 8 --output "$OUT/prepare.json" \
  --compare "$OUT/off.json"
rc=$?
if [ $rc -ne 0 ] || ! grep -q '^PREP-PASS' "$OUT/6-prepare.log"; then
  echo "STATE: prepare FAIL (rc=$rc)"; exit 1
fi
echo "STATE: prepare-PASS"
for kind in positions blocks; do
  python3 -I superinfer/spec_graph/make_s1_mutant.py "$SP/$HELPER" $kind || exit 1
  VLLM_DSPARK_POST_FORWARD_GRAPH=1 SUPERINFER_DSPARK_PREPARE_NEXT=1 \
    step 7-mutant-$kind python3 -I $BENCH --config $CONFIG --ab-steps 30 \
    --output "$OUT/mutant-$kind.json"
  rc=$?
  if ! cp "$OUT/helper.orig.py" "$SP/$HELPER" || ! cmp -s "$HELPER" "$SP/$HELPER"; then
    echo "HELPER RESTORE FAILED"; exit 1
  fi
  if [ $rc -ne 0 ] && grep -qE 'AssertionError: (prep )?A/B step [0-9]+' \
      "$OUT/7-mutant-$kind.log"; then
    echo "MUTANT $kind REJECTED by the in-process A/B"
  else
    echo "MUTANT $kind NOT REJECTED (rc=$rc)"; exit 1
  fi
done
echo "DONE: prepare-PASS with both preparation mutants rejected"
