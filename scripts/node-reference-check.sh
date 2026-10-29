#!/usr/bin/env bash
# MPK world-4 tokens against DeepSeek's own reference implementation (inference/ of the release repo at the pinned
# revision; scripts/node_reference.py), on the node's 4 GPUs, one after the other:
# REF_ENGRAM_TABLE_DIR optionally routes only MPK's host tables to validated staging; REL remains the complete source.
# --paths-only validates and prints those paths without setup, conversion or a device launch.
#   scripts/node-reference-check.sh             # layers 0-1 (window, MoE, hc, allreduces, head), 64 in, < 10 min
#   scripts/node-reference-check.sh --layers 4  # + the ratio-2 compressed layers and the indexer, 1100 in, < 10 min
#   scripts/node-reference-check.sh --full      # the 40-layer backbone, 1100 in, < 30 min
#   --prompt P                                  # P prompt ids instead
# With compressed layers the prompt defaults to 1100 ids: the plan extent (prompt + 32) over ratio 2 is 566 compressed
# candidates, above index_topk 512, so the device's index_topk runs its selection branch (64 + 32 would not: 48 <= 512).
# A P-id prompt (fixed text, tokenized) goes through `single_card bench --layout 4` with W4A8_PROMPT_IDS,
# W4A8_DIAG_LAYERS=N (not with --full) and W4A8_DROP_ENGRAM=1, for 32 greedy ids. The reference, cut the same way
# (N layers, no Engram, MTP or vision), converted from the snapshot by the release convert.py (MP=4, in the
# background while MPK runs), prefills the prompt and is fed MPK's ids one at a time; each step records its fp32
# top-5 and where MPK's id stands. Last line:
#   REFERENCE-CHECK[ layers N| full]: PASS|FAIL [step S: MPK id, reference top [...];] <N> layers, P in 32 out:
#   ids equal .../32 (matched prefix ...), near ties ..., max logit deficit ... at step ..., ...
# PASS: at every step MPK's id is the reference's argmax, or a near tie: the reference ranks it lower, within
# REFERENCE_TOL (1.0) fp32 logits of its argmax. The tolerance is fixed here, before any run: the two sides differ by
# construction -- the reference quantises activations to FP8 (its act_quant), runs the FP4 experts and an fp32 head;
# MPK runs W4A8 weights on bf16 activations, a bf16 head, and sums bf16 partials over NVLS -- so a step whose top two
# logits are closer than that can flip, and a step farther apart cannot.
#
# MODEL_DIR [/workspace]; REL, the release snapshot [$MODEL_DIR/DeepSeek-V4.1-Flash-1017]; RANK_CACHE, the W4A8 rank
# shards [$MODEL_DIR/rank-cache]; REF_HOME, the reference's venv, code and converted shards [$MODEL_DIR/ref-check];
# REFERENCE_TOL [1.0]; REFERENCE_CAP_MIN, the cap after setup [10, --full 30]; HF_ENDPOINT is inherited.
# --full converts the backbone in RAM (~306 GB, 76.5 GB per rank shard) and writes it to REF_HOME: it refuses when the
# container's cgroup memory limit or MemAvailable is under 400 GB, or REF_HOME has under 320 GB free.
# --dspark (with --full; the draft reads the main stream at layers 37-39) then runs DSPARK_CMD [execute-dspark.sh
# --device --layout 4 on the same prompt, every k, writing dspark_executor's steps.json] under DSPARK_CAP_MIN [30] and
# judges it: its ids must equal the greedy ids above exactly -- speculation must never change the output -- and every
# step must commit the matching draft prefix plus one. The last line is then
#   REFERENCE-CHECK dspark: PASS|FAIL ... k=1: acceptance <accepted/drafted>, <tokens>/step; k=2: ...
# --accept measures DSpark acceptance on the real model instead, with no MPK run: the whole reference model (backbone
# converted as --full does, Engram dropped as MPK drops it) and the release's draft (the 3 mtp.* layers, converted to
# REF_HOME/ckpt-mtp, ~5 GB) decode each of ACCEPT_PROMPTS greedy for ACCEPT_OUT [256] ids, and at every position the
# draft proposes its block (dspark_block_size 5). The speculative loop over those drafts at each of ACCEPT_K [1 2 4 5]
# (more than the block is named, not run) prints
#   DSPARK-ACCEPT: k=<k> tau=<mean accepted + 1> per-token=<accepted / (accepted + rejections)> over <n> steps
#   DSPARK-ACCEPT: PASS|FAIL <n> prompts, ...; tau k=1 ..., per prompt ..., 700 tok/s needs a step <= ...
# under REFERENCE_CAP_MIN [55]; the run's ids and drafts are in REF_HOME/runs/accept-<time>/accept.json.
# ACCEPT_SET [accept] the prompts (node_reference.py prompts --set): accept the six; agent the coding-agent sessions
# (scripts/agent_prompts.py: tool schemas, tool calls and results, 1.5k-15k ids) or all, tokenized by the reference
# venv (chat.py's encoder: tokenizers and pydantic; the stdlib sources its Python's), so accept needs no bench setup,
# at most ACCEPT_MAX_IDS [4096] ids each (the longer ones are named and dropped); their runs are accept-<set>-<time>,
# which node-dspark.sh DSPARK_PROMPTS=<set> reads.
# Before them, `DSPARK-ROUTES: k=5 R=6 ...`: the distinct experts each backbone layer routes a 6-row verify pass to,
# against its 36 slots (routes.json beside accept.json; node_reference.py routes).
# With them, ACCEPT_ALTS [3] top ids per draft call and their ACCEPT_BRANCH_DEPTH [2] branches go into accept.json, and
# `DSPARK-TREE: K,B,L rows=.. tau=..` per tree shape and DSPARK-CONFCUT lines follow (node_reference.py tree).
# --engram (with --layers N >= 2 or --full; not with --dspark) keeps Engram on both sides: MPK runs with
# W4A8_ENGRAM_HOST=1 (the release's tables mapped from REL into pinned host memory, read by the gather) instead of
# W4A8_DROP_ENGRAM=1, the reference converts and loads the Engram layers below N (layer 1; 14 from N=15) into
# REF_HOME/ckpt-L<N>-engram, row-sharded, and hashes n-grams from the tokenizer. Before either runs,
# `ENGRAM-HASH-CHECK: PASS|FAIL` compares the two sides' n-gram row ids on the prompt (node_reference.py
# engramcheck, CPU). Each Engram layer is ~101 GB of tables: the conversion holds about twice that and MPK pins one
# copy, so it refuses under 3 x the tables (+ 400 GB for --full) of MemAvailable, or REF_HOME free under the tables
# (+ 320 GB). The verdict line is `REFERENCE-CHECK[ layers N| full] engram: ...`.
# --agent NAME takes the prompt from the coding-agent sessions (node_reference.py prompts --set agent, tokenized by
# the reference venv as accept's) instead of the fixed text: NAME, e.g. agent-fnmatch (2373 ids at 1bae0e10), at its own length (no --prompt).
# --convert-only converts the backbone (as --full and --accept do) and stops: scripts/node-run3.sh starts it in the
# background right after setup. Its last line is `CONVERT: <GB> in <s> s (<MB/s>), ...` or `CONVERT: FAIL <why>`
# (REFERENCE_CAP_MIN [60]). One conversion per checkpoint at a time: each takes REF_HOME/ckpt-L<N>.lock, so a later
# --accept or --full waits for a running one (inside its own cap) and then finds its stamp; the stamp is written only
# when the conversion completes. The venv setup takes REF_HOME/setup.lock the same way.
# Setup (timed, outside the cap, once per node): the reference files, sha256-pinned, and a venv with the release's
# requirements (torch 2.10.0+cu128, tilelang 0.1.12), apart from the bench's own venv.
set -uo pipefail
if [ -d /data ]; then export TMPDIR=/data/tmp; else export TMPDIR=${TMPDIR:-/workspace/tmp}; fi  # a node has no /data
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 2
LAYERS=2
LABEL=""
PROMPT=""
DSPARK=0
ACCEPT=0
CONVERT=0
ENGRAM=0
PATHS_ONLY=0  # public CPU-only path validation; no setup, conversion or device launch
AGENT=""
usage() {
  echo "usage: $0 [--layers N | --full [--dspark] | --accept | --convert-only] [--engram] [--prompt P | --agent NAME] [--paths-only]" >&2
  exit 2
}
while [ $# -gt 0 ]; do
  case "$1" in
    --layers) [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || usage; LAYERS=$2; shift ;;
    --full) LAYERS=40 ;;
    --prompt) [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || usage; PROMPT=$2; shift ;;
    --dspark) DSPARK=1 ;;
    --accept) ACCEPT=1 LAYERS=40 ;;
    --convert-only) CONVERT=1 LAYERS=40 ;;
    --engram) ENGRAM=1 ;;
    --paths-only) PATHS_ONLY=1 ;;
    --agent) [[ "${2:-}" =~ ^agent-[a-z-]+$ ]] || usage; AGENT=$2; shift ;;
    *) usage ;;
  esac
  shift
done
[ "$DSPARK" = 0 ] || [ "$LAYERS" = 40 ] || usage  # the draft reads the main stream at layers 37-39
# Engram's first layer is 1; the DSpark and accept paths drop it; an agent prompt has its own length
[ "$ENGRAM" = 0 ] || { [ "$LAYERS" -ge 2 ] && [ "$DSPARK$ACCEPT$CONVERT" = 000 ]; } || usage
[ -z "$AGENT" ] || { [ -z "$PROMPT" ] && [ "$ACCEPT$CONVERT" = 00 ]; } || usage
[ "$LAYERS" = 40 ] && LABEL=" full" || { [ "$LAYERS" = 2 ] || LABEL=" layers $LAYERS"; }
[ "$ENGRAM" = 0 ] || LABEL+=" engram"
PROMPT=${PROMPT:-$([ "$LAYERS" -le 2 ] && echo 64 || echo 1100)}  # layers 0-1 are sliding-window only
say() {
  if [ "$ACCEPT" = 1 ]; then echo "DSPARK-ACCEPT: $*"; elif [ "$CONVERT" = 1 ]; then echo "CONVERT: $*"
  else echo "REFERENCE-CHECK$LABEL: $*"; fi
}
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
OUT=32
[ "$LAYERS" -le 40 ] || fail "--layers $LAYERS: the backbone has 40"
[ -f "$REL/tokenizer.json" ] || fail "no release snapshot at REL=$REL"
# Table-only staging is NOT a conversion source. Keep REL for convert/tokenizer.
MPK_REL=$REL
if [[ -n "${REF_ENGRAM_TABLE_DIR:-}" ]]; then
  [[ "$ENGRAM" == 1 ]] || fail "REF_ENGRAM_TABLE_DIR requires --engram"
  "$PY" scripts/node-run7.py tables --source "$REL" --staged "$REF_ENGRAM_TABLE_DIR" --layers "$LAYERS" \
    || fail "invalid REF_ENGRAM_TABLE_DIR (no fallback to REL)"
  MPK_REL=$REF_ENGRAM_TABLE_DIR
fi
snapshot_args=(--snapshot "$REL")
mpk_snapshot_env() { env W4A8_LOCAL_DIR="$MPK_REL" "$@"; }
if [[ "$PATHS_ONLY" == 1 ]]; then
  mpk_snapshot_env "$PY" -I -c 'import json,os,sys; print("REFERENCE-PATHS: " + json.dumps(dict(convert_source=sys.argv[1], tokenizer_source=sys.argv[2], mpk_source=os.environ["W4A8_LOCAL_DIR"])))' "${snapshot_args[1]}" "$REL"
  exit
fi
[ "$ACCEPT$CONVERT" != 00 ] || [ -d "$RANK_CACHE/$REV/rank-0" ] || fail "no W4A8 rank shards at $RANK_CACHE/$REV"
mkdir -p "$REF_HOME" || fail "cannot create $REF_HOME"
cg=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup 2> /dev/null)  # cgroup v2: this process's group, else v1
limit=$(cat "/sys/fs/cgroup$cg/memory.max" 2> /dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2> /dev/null || echo unknown)
avail=$(awk '/MemAvailable/ {printf "%.0f\n", $2 * 1024}' /proc/meminfo)  # not print: mawk prints integers with %d, clipped at 2^31
free_gb=$(( $(df -k --output=avail "$REF_HOME" | tail -n 1) / 1000000 ))
echo "memory: cgroup limit $limit, $(( avail / 1000000000 )) GB available; $free_gb GB free in $REF_HOME"
if [ "$LAYERS" = 40 ]; then
  [[ "$limit" =~ ^[0-9]+$ ]] && [ "$limit" -lt 400000000000 ] && fail "the cgroup memory limit $limit B is under 400 GB"
  [ "$avail" -ge 400000000000 ] || fail "$(( avail / 1000000000 )) GB of memory available; the conversion holds ~306 GB"
  [ "$free_gb" -ge 320 ] || [ -f "$REF_HOME/ckpt-L40/stamp.json" ] || fail "$free_gb GB free in $REF_HOME; the converted backbone needs 320"
fi
if [ "$ENGRAM" = 1 ]; then  # the Engram tables below the cut: rows x (256 FP8 codes + 8 UE8M0 scales) each
  tables=$(python3 -I -c 'import json, sys
c = json.load(open(sys.argv[1]))
c = c.get("text_config", c)
print(sum(r * 264 for l, r in zip(c["engram_layer_ids"], c["engram_num_embeddings"]) if l < int(sys.argv[2])) // 10**9)' \
    "$REL/config.json" "$LAYERS") || fail "no Engram table sizes in $REL/config.json"
  base=$([ "$LAYERS" = 40 ] && echo 400 || echo 0)
  echo "engram: ${tables} GB of tables below layer $LAYERS: the conversion holds ~$(( 2 * tables )) GB, MPK pins $tables GB"
  [ "$(( avail / 1000000000 ))" -ge $(( base + 3 * tables )) ] \
    || fail "$(( avail / 1000000000 )) GB of memory available; Engram needs $(( base + 3 * tables )) GB"
  [ -f "$REF_HOME/ckpt-L$LAYERS-engram/stamp.json" ] || [ "$free_gb" -ge $(( tables + (base ? 320 : 10) )) ] \
    || fail "$free_gb GB free in $REF_HOME; the converted Engram checkpoint needs $(( tables + (base ? 320 : 10) ))"
fi
SET=${ACCEPT_SET:-accept}
case "$SET" in accept) NAME=accept ;; agent|all) NAME=accept-$SET ;; *) fail "ACCEPT_SET=$SET: accept, agent or all" ;; esac
CASE=L$LAYERS-$([ -n "$AGENT" ] && echo "$AGENT" || echo "P$PROMPT")$([ "$ENGRAM" = 0 ] || echo -engram)
RUN=$REF_HOME/runs/$([ "$ACCEPT" = 1 ] && echo "$NAME" || { [ "$CONVERT" = 1 ] && echo convert || echo "$CASE"; })-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$RUN/mpk" || fail "cannot create $RUN"
echo "run dir $RUN"

# setup, timed and outside the cap; one at a time (a background --convert-only may be installing the venv)
t=$(date +%s)
exec 9> "$REF_HOME/setup.lock"
flock 9
python3 -I scripts/node_reference.py fetch --to "$REF_HOME/inference" || fail "the reference files did not fetch"
RPY=$REF_HOME/venv/bin/python
if ! "$RPY" -c 'import torch, tilelang, safetensors, sympy, PIL, tqdm, tokenizers, pydantic' 2> /dev/null; then
  command -v uv > /dev/null || python3 -m pip install -q uv  # the CUDA images ship no uv; pip has it
  UV=$(command -v uv || echo "$(python3 -c 'import sysconfig; print(sysconfig.get_path("scripts"))')/uv")
  # --allow-existing: a venv from before tokenizers joined the check (recent uv, 0.13 here, refuses to overwrite one)
  { "$UV" venv --allow-existing --python 3.12 "$REF_HOME/venv" \
    && "$UV" pip install --python "$RPY" --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 \
    && "$UV" pip install --python "$RPY" tilelang==0.1.12 'safetensors>=0.7.0' numpy sympy Pillow tqdm tokenizers \
      pydantic==2.14.1; } \
    > "$RUN/setup.log" 2>&1 || { tail -n 5 "$RUN/setup.log"; fail "the reference venv did not install (log $RUN/setup.log)"; }
fi
flock -u 9
echo "setup: $(( $(date +%s) - t )) s; $("$RPY" -c 'import torch, tilelang; print("torch", torch.__version__, "tilelang", getattr(tilelang, "__version__", "?"))')"
CAP=$(( 60 * ${REFERENCE_CAP_MIN:-$([ "$ACCEPT" = 1 ] && echo 55 || { [ "$CONVERT" = 1 ] && echo 60 || { [ "$LAYERS" = 40 ] && echo 30 || echo 10; }; })} ))
T0=$(date +%s)
left() { local s=$(( T0 + CAP - $(date +%s) )); echo $(( s > 0 ? s : 1 )); }  # timeout 0 would mean none

# the release convert.py under the checkpoint's lock: a running conversion of the same checkpoint is waited for
convert() {  # <dir> <convert flags...>
  local dir=$1
  shift
  timeout --kill-after=10 "$(left)" flock "$dir.lock" "$RPY" scripts/node_reference.py convert \
    --ref "$REF_HOME/inference" "${snapshot_args[@]}" --to "$dir" "$@"
}

if [ "$CONVERT" = 1 ]; then
  echo "convert: $REF_HOME/ckpt-L40, log $RUN/convert.log"
  convert "$REF_HOME/ckpt-L40" --layers 40 > "$RUN/convert.log" 2>&1 \
    || { tail -n 5 "$RUN/convert.log"; fail "the reference conversion (log $RUN/convert.log)"; }
  tail -n 1 "$RUN/convert.log"
  exit 0
fi

if [ "$ACCEPT" = 1 ]; then
  # the reference venv tokenizes every set (agent and all: chat.py's encoder needs tokenizers and pydantic, both here),
  # so accept runs on a node whose setup, and so the bench's venv, never finished (run 5's host: fabric FAIL)
  tok=("$RPY" scripts/node_reference.py prompts)
  [ "$SET" = accept ] || tok+=(--set "$SET" --max-ids "${ACCEPT_MAX_IDS:-4096}")
  "${tok[@]}" --tokenizer "$REL/tokenizer.json" --to "$RUN/prompts.json" \
    && "$RPY" scripts/node_reference.py thinkcheck --tokenizer "$REL/tokenizer.json" --prompts "$RUN/prompts.json" \
    || fail "the prompts did not tokenize or fail the THINK-CHECK"
  for part in "ckpt-L40" "ckpt-mtp --mtp"; do
    echo "convert: $REF_HOME/$part (waits for a running one), log $RUN/convert.log"
    # shellcheck disable=SC2086  # $part is the directory and its flags, word-split on purpose
    convert $REF_HOME/$part --layers 40 >> "$RUN/convert.log" 2>&1 \
      || { tail -n 5 "$RUN/convert.log"; fail "the reference conversion (log $RUN/convert.log)"; }
    tail -n 1 "$RUN/convert.log"
  done
  echo "accept: torchrun MP=4, ${ACCEPT_OUT:-256} ids per prompt, log $RUN/accept.log"
  timeout --kill-after=30 "$(left)" "$REF_HOME/venv/bin/torchrun" --nproc-per-node 4 scripts/node_reference.py accept \
    --ref "$REF_HOME/inference" --ckpt "$REF_HOME/ckpt-L40" --mtp "$REF_HOME/ckpt-mtp" --prompts "$RUN/prompts.json" \
    --out "${ACCEPT_OUT:-256}" --to "$RUN/accept.json" --routes "$RUN/routes.json" \
    --alts "${ACCEPT_ALTS:-3}" --branch-depth "${ACCEPT_BRANCH_DEPTH:-2}" > "$RUN/accept.log" 2>&1 \
    || { tail -n 5 "$RUN/accept.log"; fail "the reference DSpark run (log $RUN/accept.log)"; }
  echo "done in $(( $(date +%s) - T0 )) s after setup"
  # --alts is fail-soft: its verdict is in accept.log, a FAIL leaves the plain accept and DSPARK-TREE: FAIL below
  grep -a '^ACCEPT-ALTS: ' "$RUN/accept.log" | tail -n 1
  # the experts a k + 1 row verify pass routes to (MoE tasks grouped by expert); informational, not the verdict
  "$PY" scripts/node_reference.py routes --result "$RUN/accept.json" --routes "$RUN/routes.json" --k 5 \
    || echo "DSPARK-ROUTES: FAIL see $RUN/routes.json"
  # tree verify and the confidence cut, replayed offline from the --alts top ids and branches; informational. Shape
  # 5,0,1 is the plain chain and must equal tau's k=5. The thresholds are a first guess at the head's score scale: the
  # first DSPARK-CONFCUT line prints its quantiles for an offline re-sweep.
  "$PY" scripts/node_reference.py tree --result "$RUN/accept.json" --tree 5,0,1 4,0,1 3,0,1 4,1,1 4,1,2 4,2,2 5,1,2 \
    --confidence $(seq -2 0.5 2) || echo "DSPARK-TREE: FAIL see $RUN/accept.json"
  # shellcheck disable=SC2086  # ACCEPT_K is a list
  exec "$PY" scripts/node_reference.py tau --result "$RUN/accept.json" --k ${ACCEPT_K:-1 2 4 5}
fi

if [ -n "$AGENT" ]; then  # one coding-agent session, tokenized as served traffic is, by the venv accept tokenizes in
  "$RPY" scripts/node_reference.py prompts --set agent --tokenizer "$REL/tokenizer.json" --to "$RUN/agent.json" \
    && "$RPY" -c 'import json, sys
ids = next((p["ids"] for p in json.load(open(sys.argv[1])) if p["name"] == sys.argv[2]), None)
sys.exit(f"no {sys.argv[2]} in {sys.argv[1]}") if ids is None else json.dump(ids, open(sys.argv[3], "w"))' \
      "$RUN/agent.json" "$AGENT" "$RUN/prompt.json" || fail "the agent prompt $AGENT did not tokenize"
  PROMPT=$("$RPY" -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "$RUN/prompt.json")
  echo "prompt: $AGENT, $PROMPT ids"
else
  "$RPY" scripts/node_reference.py prompt --tokenizer "$REL/tokenizer.json" --to "$RUN/prompt.json" --n "$PROMPT" \
    || fail "the prompt did not tokenize"
fi
"$RPY" scripts/node_reference.py thinkcheck --tokenizer "$REL/tokenizer.json" --prompts "$RUN/prompt.json" \
  || fail "the prompt fails the THINK-CHECK"
mpk_engram=(W4A8_DROP_ENGRAM=1)
CKPT=$REF_HOME/ckpt-L$LAYERS
ref_engram=()
if [ "$ENGRAM" = 1 ]; then
  mpk_engram=(W4A8_ENGRAM_HOST=1)
  CKPT+=-engram
  ref_engram=(--engram)
  # both sides' n-gram row ids on this prompt, before either side spends its time
  "$PY" scripts/node_reference.py engramcheck --ref "$REF_HOME/inference" --tokenizer "$REL/tokenizer.json" \
    --prompt "$RUN/prompt.json" --layers "$LAYERS" | tee "$RUN/engramcheck.log" | tail -n 1
  grep -q '^ENGRAM-HASH-CHECK: PASS' "$RUN/engramcheck.log" || fail "the two sides hash n-grams differently (log $RUN/engramcheck.log)"
fi
echo "convert: $CKPT in the background, log $RUN/convert.log"
convert "$CKPT" --layers "$LAYERS" "${ref_engram[@]}" > "$RUN/convert.log" 2>&1 &
convert=$!

diag=()
[ "$LAYERS" = 40 ] || diag=(W4A8_DIAG_LAYERS="$LAYERS")
echo "mpk: world 4, $LAYERS layers, $PROMPT in $OUT out, log $RUN/mpk/console.txt"
mpk_snapshot_env env "${diag[@]}" "${mpk_engram[@]}" W4A8_PROMPT_IDS="$RUN/prompt.json" \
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
  --to "$RUN/reference.json" "${ref_engram[@]}" ${ref_engram[0]:+--tokenizer "$REL/tokenizer.json"} \
  > "$RUN/reference.log" 2>&1 \
  || { tail -n 5 "$RUN/reference.log"; fail "the reference run (log $RUN/reference.log)"; }
echo "done in $(( $(date +%s) - T0 )) s after setup"
"$PY" scripts/node_reference.py judge --result "$RUN/reference.json" --tol "$TOL" --label "${LABEL# }"
rc=$?
[ "$DSPARK" = 1 ] || exit "$rc"

# DSpark on the same prompt, against the greedy ids above (exact) and the reference; its own cap
LABEL=" dspark"
DSPARK_CMD=${DSPARK_CMD:-scripts/execute-dspark.sh --device --model "$RANK_CACHE/$REV/rank-0" --layout 4 \
  --prompt "$PROMPT" --out "$OUT" --warmup 0 --reps 1 --prompt-ids "$(cat "$RUN/prompt.json")" \
  --observations "$RUN/steps.json"}
echo "dspark: ${DSPARK_CMD:0:200}..., log $RUN/dspark.log"
t=$(date +%s)
W4A8_DROP_ENGRAM=1 W4A8_LOCAL_DIR="$REL" W4A8_EIGHT_MODEL_ROOT="$RANK_CACHE/$REV" W4A8_EIGHT_LOGS="$RUN/mpk" \
  PYTHONUNBUFFERED=1 timeout --kill-after=30 "$(( 60 * ${DSPARK_CAP_MIN:-30} ))" bash -c "$DSPARK_CMD" \
  > "$RUN/dspark.log" 2>&1
echo "dspark: exited $? in $(( $(date +%s) - t )) s: $(grep -a '^DSPARK-' "$RUN/dspark.log" | tail -n 1)"
[ -s "$RUN/steps.json" ] || fail "no observations from the DSpark run (log $RUN/dspark.log)"
"$PY" scripts/node_reference.py dspark --observations "$RUN/steps.json" --prompt "$RUN/prompt.json" \
  --base "$RUN/mpk-ids.json" --reference "$RUN/reference.json" && exit "$rc"
