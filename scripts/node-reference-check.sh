#!/usr/bin/env bash
# MPK world-4 tokens against DeepSeek's own reference implementation (inference/ of the release repo at the pinned
# revision; scripts/node_reference.py), on the node's 4 GPUs, one after the other:
#   scripts/node-reference-check.sh               # layers 0-1 (sliding window, MoE, hc, allreduces, head)  < 10 min
#   scripts/node-reference-check.sh --layers 4    # adds the ratio-2 compressed layers and the indexer          < 10 min
#   scripts/node-reference-check.sh --full        # the 40-layer backbone                                       < 30 min
# A 64-id prompt (fixed text, tokenized) goes through `single_card bench --layout 4` with W4A8_PROMPT_IDS,
# W4A8_DIAG_LAYERS=N (not with --full) and W4A8_DROP_ENGRAM=1, for 32 greedy ids. The reference, cut the same way
# (N layers, no Engram, MTP or vision), converted from the snapshot by the release convert.py (MP=4, in the
# background while MPK runs), prefills the prompt and is fed MPK's ids one at a time; each step records its fp32
# top-5 and where MPK's id stands. Last line:
#   REFERENCE-CHECK[ layers N| full]: PASS|FAIL <N> layers, 64 in 32 out: ids equal .../32 (matched prefix ...), ...
# PASS: at every step MPK's id is the reference's argmax, or a near tie (within REFERENCE_TOL logits of it).
#
# MODEL_DIR [/workspace]; REL, the release snapshot [$MODEL_DIR/DeepSeek-V4.1-Flash-1017]; RANK_CACHE, the W4A8 rank
# shards [$MODEL_DIR/rank-cache]; REF_HOME, the reference's venv, code and converted shards [$MODEL_DIR/ref-check];
# REFERENCE_TOL [1.0]; REFERENCE_CAP_MIN, the cap after setup [10, --full 30]; HF_ENDPOINT is inherited.
# Setup (timed, outside the cap, once per node): the reference files, sha256-pinned, and a venv with the release's
# requirements (torch 2.10.0+cu128, tilelang 0.1.12), apart from the bench's own venv.
set -uo pipefail
if [ -d /data ]; then export TMPDIR=/data/tmp; else export TMPDIR=${TMPDIR:-/workspace/tmp}; fi  # a node has no /data
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 2
LAYERS=2
LABEL=""
case "${1:-}" in
  "") ;;
  --layers) [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo "usage: $0 [--layers N | --full]" >&2; exit 2; }
            LAYERS=$2; [ "$LAYERS" = 2 ] || LABEL=" layers $LAYERS" ;;
  --full) LAYERS=40; LABEL=" full" ;;
  *) echo "usage: $0 [--layers N | --full]" >&2; exit 2 ;;
esac
say() { echo "REFERENCE-CHECK$LABEL: $*"; }
fail() { say "FAIL $*"; exit 1; }
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}  # before node-env.sh, whose default is the desktop's
source scripts/node-env.sh
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
REV=1bae0e1088993b9b82de08f59de5be5a34e42170
MODEL_DIR=${MODEL_DIR:-/workspace}
REL=${REL:-$MODEL_DIR/DeepSeek-V4.1-Flash-1017}  # the pinned release at $REV, as scripts/node-run.sh
RANK_CACHE=${RANK_CACHE:-$MODEL_DIR/rank-cache}
REF_HOME=${REF_HOME:-$MODEL_DIR/ref-check}
TOL=${REFERENCE_TOL:-1.0}
PROMPT=64
OUT=32
[ "$LAYERS" -le 40 ] || fail "--layers $LAYERS: the backbone has 40"
[ -f "$REL/tokenizer.json" ] || fail "no release snapshot at REL=$REL"
[ -d "$RANK_CACHE/$REV/rank-0" ] || fail "no W4A8 rank shards at $RANK_CACHE/$REV"
RUN=$REF_HOME/runs/L$LAYERS-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$RUN/mpk" || fail "cannot create $RUN"
echo "run dir $RUN"

# setup, timed and outside the cap
t=$(date +%s)
python3 -I scripts/node_reference.py fetch --to "$REF_HOME/inference" || fail "the reference files did not fetch"
RPY=$REF_HOME/venv/bin/python
if ! "$RPY" -c 'import torch, tilelang, safetensors, sympy, PIL, tqdm' 2> /dev/null; then
  command -v uv > /dev/null || python3 -m pip install -q uv  # the CUDA images ship no uv; pip has it
  UV=$(command -v uv || echo "$(python3 -c 'import sysconfig; print(sysconfig.get_path("scripts"))')/uv")
  { "$UV" venv --python 3.12 "$REF_HOME/venv" \
    && "$UV" pip install --python "$RPY" --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 \
    && "$UV" pip install --python "$RPY" tilelang==0.1.12 'safetensors>=0.7.0' numpy sympy Pillow tqdm; } \
    > "$RUN/setup.log" 2>&1 || { tail -n 5 "$RUN/setup.log"; fail "the reference venv did not install (log $RUN/setup.log)"; }
fi
echo "setup: $(( $(date +%s) - t )) s; $("$RPY" -c 'import torch, tilelang; print("torch", torch.__version__, "tilelang", getattr(tilelang, "__version__", "?"))')"
CAP=$(( 60 * ${REFERENCE_CAP_MIN:-$([ "$LAYERS" = 40 ] && echo 30 || echo 10)} ))
T0=$(date +%s)
left() { local s=$(( T0 + CAP - $(date +%s) )); echo $(( s > 0 ? s : 1 )); }  # timeout 0 would mean none

"$PY" scripts/node_reference.py prompt --tokenizer "$REL/tokenizer.json" --to "$RUN/prompt.json" --n "$PROMPT" \
  || fail "the prompt did not tokenize"
CKPT=$REF_HOME/ckpt-L$LAYERS
echo "convert: $CKPT in the background, log $RUN/convert.log; $(df -h --output=avail "$REF_HOME" | tail -n 1) free"
timeout --kill-after=10 "$(left)" "$RPY" scripts/node_reference.py convert --ref "$REF_HOME/inference" --snapshot "$REL" \
  --layers "$LAYERS" --to "$CKPT" > "$RUN/convert.log" 2>&1 &
convert=$!

diag=()
[ "$LAYERS" = 40 ] || diag=(W4A8_DIAG_LAYERS="$LAYERS")
echo "mpk: world 4, $LAYERS layers, $PROMPT in $OUT out, log $RUN/mpk/console.txt"
env "${diag[@]}" W4A8_DROP_ENGRAM=1 W4A8_PROMPT_IDS="$RUN/prompt.json" W4A8_LOCAL_DIR="$REL" \
  W4A8_EIGHT_MODEL_ROOT="$RANK_CACHE/$REV" W4A8_EIGHT_LOGS="$RUN/mpk" PYTHONUNBUFFERED=1 \
  timeout --kill-after=30 "$(left)" "$PY" -m superinfer.mpk.adapters.mirage.single_card bench --layout 4 \
  --model "$RANK_CACHE/$REV/rank-0" --report "$RUN/mpk/report.jsonl" --prompt "$PROMPT" --out "$OUT" --warmup 0 --reps 1 \
  > "$RUN/mpk/console.txt" 2>&1
line=$(grep '^BENCH-W4A8:' "$RUN/mpk/console.txt" | tail -n 1)
echo "mpk: ${line:-no verdict} ($(( $(date +%s) - T0 )) s)"
if [[ "$line" != "BENCH-W4A8: PASS"* ]]; then
  kill "$convert" 2> /dev/null
  fail "the MPK run: ${line:-no verdict, $(tail -n 1 "$RUN/mpk/console.txt")} (log $RUN/mpk)"
fi
"$PY" -c 'import json, sys; print(json.dumps(json.loads(open(sys.argv[1]).read().splitlines()[-1])["first_ids"]))' \
  "$RUN/mpk/report.jsonl" > "$RUN/mpk-ids.json" || fail "no first_ids in $RUN/mpk/report.jsonl"
echo "mpk ids: $(cat "$RUN/mpk-ids.json")"

wait "$convert" || { tail -n 5 "$RUN/convert.log"; fail "the reference conversion (log $RUN/convert.log)"; }
tail -n 1 "$RUN/convert.log"
echo "reference: torchrun MP=4, log $RUN/reference.log"
timeout --kill-after=30 "$(left)" "$REF_HOME/venv/bin/torchrun" --nproc-per-node 4 scripts/node_reference.py run \
  --ref "$REF_HOME/inference" --ckpt "$CKPT" --layers "$LAYERS" --prompt "$RUN/prompt.json" --mpk "$RUN/mpk-ids.json" \
  --to "$RUN/reference.json" > "$RUN/reference.log" 2>&1 \
  || { tail -n 5 "$RUN/reference.log"; fail "the reference run (log $RUN/reference.log)"; }
echo "done in $(( $(date +%s) - T0 )) s after setup"
"$PY" scripts/node_reference.py judge --result "$RUN/reference.json" --tol "$TOL" --label "${LABEL# }"
