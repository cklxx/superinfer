#!/usr/bin/env bash
# Black-box gate: public boundaries only (docs/reports/test-reduction.md). One `GATE PASS|FAIL <check>` line per check,
# then `GATE: PASS|FAIL at <sha> in <s> s`; exit 0 only on PASS. Device-free; compiles run serially to leave a worker slot.
#   http-contract   scripts/blackbox.py: a real `python -m superinfer.server --engine stub` over HTTP, openapi schemas
#   smoke-*         scripts/black_box_smoke.py serve|short|speculation (SYNTHETIC; no device)
#   eight-dry-run   scripts/bench-eight-w4a8.sh --dry-run verdict
#   single-dry-run  W4A8_DROP_ENGRAM=1 scripts/smoke-w4a8.sh --dry-run verdict
#   dspark-rows     execute-dspark.sh --rows-check --layout 1: the R-row CPU pass equals R single-row passes, R = 2, 5, 6,
#                   compressed layers included
#   index-fp4       index_fp4_check: the CPU runtime's FP4 indexer cast and scores equal the release reference's
#                   formulas bit for bit (no GPU, seconds)
#   engram-*        engram_host --plan host: PASS with the four ops, 45.78 GiB of tables per rank at world 8;
#                   --plan decoder (the hc trunk, Engram spliced, windows from engram_ngram): PASS with the five ops
#   engram-lut      engram_host --lut on the release tokenizer.json in $ENGRAM_TOKENIZER (default
#                   /data/tmp/si-b2/release-tok-1bae0e10/tokenizer.json; not in the repo), its sha256 pinned: the lut's
#                   pinned sha256, equal to DeepInfer's CompressedVocabulary. Without the file `GATE SKIP engram-lut`
#   ownership-w*    the ownership CLI regenerates docs/reports/artifacts/v41-ownership-w{4,8}.tsv byte for byte (item 4);
#                   ownership-replicas: its serving-replica line, 2,403,743,168 B per rank, unlisted 0, replicated 0
#   manifest-check  scripts/manifest-crosscheck-release.py on the 48 real shard headers in $MANIFEST_HEADERS
#                   (default /data/tmp/si-manifest-headers; not in the repo): MANIFEST-CHECK: PASS 0 mismatches (item 2).
#                   Without that directory it prints `GATE SKIP manifest-check` and does not count as a pass
#   tree-G2/G3/G4   docs/STATUS.md source gates: no NotImplementedError in builders/bind.py; no `mirage` in superinfer/
#                   outside superinfer/mpk/adapters/mirage/; no .py under superinfer/ or tests/ naming the deleted runtime
#                   (tracked and untracked-unignored files)
#   ruff-core       scripts/ruff_core.py (docs/core-standards.md C8): new superinfer/mpk .py files fully clean, changed
#                   ones clean on their changed lines (ruff check, ruff format), against the merge base with main; the
#                   core's ruff check count at most scripts/ruff-core-baseline.txt
#   harness-launch  scripts/harness_launch.py: every CUDA launch in MPK *_harness.cu and scripts/*.cu uses the shared
#                   immediate launch-error check; device-free, FAIL with file:line for an unchecked launch (C6)
#   harness-build   compile every MPK *_device_harness.cu for sm_89 using its release-shape build recipe, GATE_JOBS
#                   jobs (default6), no GPU required; sources $GATE_COMPILE_ENV as nvshmem-selftest does below;
#                   FAIL (never SKIP) on missing compile env, nvcc, headers, unknown recipe or build error
#   compile-sm90    wire --register-only on the release config, world 4 rank 0, --compile-to: the megakernel through
#                   nvcc for sm_90a, then COMPILE-ONLY PASS only with 0 CALLs in worker_kernel's SASS (a call makes
#                   ptxas serialise every wgmma, C7509; a6db5c2 brought one back unseen). Needs the compile env
#                   $GATE_COMPILE_ENV (default /data/tmp/si-rank0/env.sh: CUDA 12.8, g++-14, z3, NVSHMEM/MPI headers)
#                   and the worktree's native core built for the tree's patch series (build-mirage-native.sh's
#                   _native/.superinfer-patches); otherwise `GATE SKIP compile-sm90: <why>`
#   compile-dspark-w1/w4/w4-whole DSpark k=5 step graphs, --seq-len 128 --tokens 64, default feature flags (oneshot
#                   at w4), then w4 with MPK_MOE_SPLIT_WIDTH=whole; each through nvcc and the same 0-CALL check.
#                   Serial with compile-sm90: at most one heavy compile from the gate at a time.
#   compile-dspark-w4-top2  The same default-width world-4 graph with opt-in target-logit capture; serial, 0 CALLs.
#   moe-emission    gate-owned R1/R5/R6 graphs at TP4/EP4, active split on/off, default/whole/grid widths: emitted
#                   MoE ROWS/SPLIT and budget match the selection (0058); graph-only, no nvcc/device. Missing env/native FAILs.
#   prefill-skip    prefill_skip_check on those two step graphs' task graphs (CPU, seconds): MPK_PREFILL_SKIP's skipped
#                   tasks are read by no task that runs and carry no state into the next pass (wire.prefill_skip);
#                   skipped with them
#   draft-rows-w1/w4/w4-whole/w4-top2  emitted task-local row metadata selects all and only draft tasks, independently of skip.
#   nvshmem-selftest  nvshmem-selftest.sh --compile-only, then nvshmem-alpha.sh --compile-only plain and --variant
#                   split and ll: the standalone NVSHMEM programs a node's selftest and alpha steps build (the megakernel's
#                   tasks/hopper/allreduce.cuh without its -D set; 0051 broke both unseen). Needs the same compile env;
#                   without it the row FAILs (no SKIP: a node run without a selftest loses every megakernel step)
#   act-quant       act_quant_check: the CPU runtime's SI_CPU_ACT_QUANT=1 activation quant equals the release
#                   reference's act_quant formula value by value (no GPU, seconds)
#   kv-fp4          kv_fp4_check: the CPU runtime's SI_CPU_KV_FP4=1 compressed-KV FP4 equals the release reference's
#                   fp4_act_quant (16 lanes, E4M3 scale) formula value by value (no GPU, seconds)
#   flags           superinfer.mpk.flags (docs/core-standards.md C2): every MPK_*/W4A8_* switch named under
#                   superinfer/mpk/ has one registry entry (default, owner, what it changes, off-identity) and every
#                   entry has a reader: FLAGS-CHECK: PASS
#   dspark-top2     synthetic result.json CLI comparison: first divergence, side margins, malformed inputs
#   run7            print-only plan/parser, synthetic per-set metrics, staged-reference path routing (CPU)
#   collect         `pytest --collect-only -q tests` collects every test file with no error
#   pytest          every tests/**/test_*.py: they drive scripts, lab CLIs and the HTTP server only (black-box)
set -uo pipefail
export TMPDIR=${TMPDIR:-/data/tmp}
cd "$(dirname "$0")/.."
PY="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}"
export PY
export RUNS=${RUNS:-$(mktemp -d "$TMPDIR/gate-runs.XXXXXX")}
start=$SECONDS fail=0
run() {  # run [--rc N] NAME REGEX CMD...: PASS when CMD exits N (default 0) and a line matches REGEX
  local expect=0
  if [ "$1" = --rc ]; then expect=$2; shift 2; fi
  local name=$1 want=$2; shift 2
  local log="$RUNS/$name.log" t0=$SECONDS rc line
  "$@" > "$log" 2>&1; rc=$?
  line=$(grep -E "$want" "$log" | tail -n 1)
  if [ "$rc" -eq "$expect" ] && [ -n "$line" ]; then
    echo "GATE PASS $name ($((SECONDS - t0)) s): $line"
  else
    echo "GATE FAIL $name rc=$rc ($((SECONDS - t0)) s): $(tail -n 3 "$log" | tr '\n' ' ' | cut -c1-300)"
    fail=1
  fi
}
run http-contract '^blackbox: [0-9]+ passed, 0 failed' "$PY" scripts/blackbox.py
for s in serve short speculation; do run "smoke-$s" '"expectation": "PASS"' "$PY" scripts/black_box_smoke.py "$s"; done
run eight-dry-run '^BENCH-eight-W4A8: PASS dry-run' bash scripts/bench-eight-w4a8.sh --dry-run
run single-dry-run '^SMOKE-W4A8: (DRY-RUN PASS|REFUSED)' env W4A8_DROP_ENGRAM=1 bash scripts/smoke-w4a8.sh --dry-run
run dspark-rows '^DSPARK-ROWS: PASS cpu, R-row pass equals R single-row passes bit for bit' \
  bash scripts/execute-dspark.sh --synthetic "$RUNS/dspark-rows-fixture" --rows-check --layout 1
run index-fp4 '^INDEX-FP4-CHECK: PASS' "$PY" -m superinfer.mpk.adapters.cpu.index_fp4_check
run flags '^FLAGS-CHECK: PASS' "$PY" -m superinfer.mpk.flags
run dspark-top2 '^DSPARK-TOP2-CHECK: PASS [1-9][0-9]* subprocess cases; synthetic results only$' \
  "$PY" -I scripts/dspark-top2-check.py
run run7 '^RUN7-CHECK: PASS [1-9][0-9]* black-box cases; CPU/synthetic only$' "$PY" -I scripts/node-run7-check.py
RELEASE=tests/server/models/checkpoints/deepseek_v4_1/config.json
run engram-host '^ENGRAM-PLAN: PASS host: .*ops engram_gate, engram_gather, engram_hash, engram_projection, no refusal' \
  "$PY" -m superinfer.mpk.adapters.mirage.engram_host --plan host --config "$RELEASE"
run engram-tables '^ENGRAM-TABLES 2 layers, world 8: .* = 49,153,462,400 B \(45\.78 GiB\) per rank$' \
  "$PY" -m superinfer.mpk.adapters.mirage.engram_host --plan host --config "$RELEASE"
run engram-decoder '^ENGRAM-PLAN: PASS decoder: layers \[1, 14\], ops engram_gate, engram_gather, engram_hash, engram_ngram, engram_projection, no refusal' \
  "$PY" -m superinfer.mpk.adapters.mirage.engram_host --plan decoder --config "$RELEASE"
TOKENIZER=${ENGRAM_TOKENIZER:-/data/tmp/si-b2/release-tok-1bae0e10/tokenizer.json}
engram_lut() {  # the release tokenizer at 1bae0e10, then its compression lut against DeepInfer's own
  local sum; sum=$(sha256sum "$TOKENIZER" | cut -d' ' -f1)
  if [ "$sum" != c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b ]; then
    echo "ENGRAM-LUT: FAIL $TOKENIZER sha256 $sum, not the release tokenizer.json at 1bae0e10"; return 1
  fi
  "$PY" -m superinfer.mpk.adapters.mirage.engram_host --lut "$TOKENIZER" --config "$RELEASE"
}
if [ -f "$TOKENIZER" ]; then
  run engram-lut '^ENGRAM-LUT: PASS 129,280 entries, compressed to 99,092 ids, sha256 c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481; .* on the same file equal;' \
    engram_lut
else
  echo "GATE SKIP engram-lut: no tokenizer $TOKENIZER (set ENGRAM_TOKENIZER)"
fi
ownership() {  # ownership WORLD: regenerate the strict-ownership map and compare it with the committed one
  local out="$RUNS/v41-ownership-w$1.tsv" ckpt=tests/server/models/checkpoints/deepseek_v4_1
  "$PY" -m superinfer.mpk.builders.ownership --tensors "$ckpt/tensors.tsv" --config "$ckpt/config.json" --world "$1" \
    --out "$out" && cmp "$out" "docs/reports/artifacts/v41-ownership-w$1.tsv" && echo "OWNERSHIP w$1: identical"
}
for w in 4 8; do run "ownership-w$w" "^OWNERSHIP w$w: identical" ownership "$w"; done
# kailun's rule: every tensor the serving cut keeps on all ranks is listed in ownership.SERVING_REPLICAS, none silently
run ownership-replicas '^OWNERSHIP serving replicas: [0-9]+ tensors, 2,403,743,168 B per rank, unlisted: 0; replicated: 0$' \
  grep -h '^OWNERSHIP serving replicas' "$RUNS/ownership-w8.log"
py_files() { git ls-files -co --exclude-standard -- "$@" | grep '[.]py$'; }
tree_g2() { echo "TREE G2 $(grep -c NotImplementedError superinfer/mpk/builders/bind.py) NotImplementedError in bind.py"; }
tree_g3() {
  local hits; hits=$(py_files superinfer | grep -v '^superinfer/mpk/adapters/mirage/' | xargs grep -il mirage)
  echo "TREE G3 $(printf '%s' "$hits" | grep -c .) files name mirage outside superinfer/mpk/adapters/mirage/ ${hits//$'\n'/ }"
}
tree_g4() {  # the word is spelled by code point so this script passes its own check
  local word hits; word=$(printf '\x66\x61\x6b\x65'); hits=$(py_files superinfer tests | xargs grep -li "$word")
  echo "TREE G4 $(printf '%s' "$hits" | grep -c .) .py files name the deleted runtime ${hits//$'\n'/ }"
}
run tree-G2 '^TREE G2 0 ' tree_g2
run tree-G3 '^TREE G3 0 ' tree_g3
run tree-G4 '^TREE G4 0 ' tree_g4
run ruff-core '^RUFF-CORE: PASS ' "$PY" scripts/ruff_core.py
run harness-launch '^HARNESS-LAUNCH: PASS ' "$PY" scripts/harness_launch.py
run accept-window '^ACCEPT-WINDOW-CHECK: PASS [1-9][0-9]* subprocess cases; synthetic results only$' \
  "$PY" -I scripts/accept-window-check.py
run run7-draft-rows '^RUN7-DRAFT-ROWS-CHECK: PASS [1-9][0-9]* subprocess cases; synthetic results only$' \
  "$PY" -I scripts/run7-draft-rows-check.py
COMPILE_ENV=${GATE_COMPILE_ENV:-/data/tmp/si-rank0/env.sh}
harness_builds() (  # keep the compile environment out of the later checks
  # shellcheck disable=SC1090
  source "$COMPILE_ENV" > /dev/null 2>&1 || { echo "HARNESS-BUILD: FAIL no compile env $COMPILE_ENV"; return 1; }
  "$PY" -m superinfer.mpk.adapters.mirage.harness_build --out "$RUNS/harness-build" --jobs "${GATE_JOBS:-6}"
)
run harness-build '^HARNESS-BUILD: PASS ' harness_builds
HEADERS=${MANIFEST_HEADERS:-/data/tmp/si-manifest-headers}
if [ -d "$HEADERS" ]; then
  run manifest-check '^MANIFEST-CHECK: PASS 0 mismatches' "$PY" scripts/manifest-crosscheck-release.py "$HEADERS"
else
  echo "GATE SKIP manifest-check: no header directory $HEADERS (set MANIFEST_HEADERS)"
fi
native_stale() {  # empty when the installed core was built for the tree's patch series
  local stamp=superinfer/mpk/adapters/mirage/runtime/_native/.superinfer-patches patches series
  patches=(scripts/mirage-native-patches/*.patch)
  series=$(cat /dev/null "${patches[@]}" | sha256sum | cut -d' ' -f1)
  [ -f "$stamp" ] || { echo "native core unstamped (run scripts/build-mirage-native.sh)"; return; }
  [ "$(head -n 1 "$stamp")" = "series $series" ] ||
    echo "native core stale (built for $(($(wc -l < "$stamp") - 1)) patches, tree has ${#patches[@]})"
}
compile_sm90() (  # a subshell: the env's PATH and PYTHONPATH stay out of the later checks
  # shellcheck disable=SC1090
  source "$COMPILE_ENV" > /dev/null 2>&1
  "$PY" -m superinfer.mpk.adapters.mirage.wire --register-only "$RELEASE" --packed --world 4 --rank 0 --drop-engram \
    --compile-to "$RUNS/compile-sm90"
)
compile_dspark() (  # compile_dspark WORLD [WIDTH] [top2|accept]: independent of the caller's experiment
  local world=$1 width=${2:-default} flag suffix=$1
  local capture=()
  [ "$width" = whole ] && suffix=$1-whole
  if [ "${3:-}" = top2 ]; then suffix=$suffix-top2; capture=(--target-top2); fi
  if [ "${3:-}" = accept ]; then suffix=$suffix-accept; capture=(--target-top2 --accept-window); fi
  # shellcheck disable=SC1090
  source "$COMPILE_ENV" > /dev/null 2>&1 || return
  for flag in "${!MPK_@}" "${!W4A8_@}"; do
    case "$flag" in
      MPK_NVSHMEM_INC|MPK_NVSHMEM_LIB|MPK_MPI_INC|MPK_MPI_LIB) ;;  # toolchain paths, not feature switches
      *) unset "$flag" ;;
    esac
  done
  [ "$world" -eq 4 ] && export MPK_ALLREDUCE=oneshot
  [ "$width" = whole ] && export MPK_MOE_SPLIT_WIDTH=whole
  "$PY" -m superinfer.mpk.adapters.mirage.wire --register-only "$RELEASE" --packed --world "$world" --rank 0 \
    --drop-engram --dspark-graph 5 --seq-len 128 --tokens 64 "${capture[@]}" --compile-to "$RUNS/compile-dspark-w$suffix"
)
run moe-emission '^MOE-EMISSION: PASS 36 fresh graphs' bash scripts/moe-emission-check.sh
stale=$(native_stale)
if [ ! -f "$COMPILE_ENV" ]; then
  for name in compile-sm90 compile-dspark-w1 compile-dspark-w4 compile-dspark-w4-whole compile-dspark-w4-top2 compile-dspark-w4-accept prefill-skip draft-rows-w1 draft-rows-w4 draft-rows-w4-whole draft-rows-w4-top2; do
    echo "GATE SKIP $name: no compile env $COMPILE_ENV (set GATE_COMPILE_ENV)"
  done
elif [ -n "$stale" ]; then
  for name in compile-sm90 compile-dspark-w1 compile-dspark-w4 compile-dspark-w4-whole compile-dspark-w4-top2 compile-dspark-w4-accept prefill-skip draft-rows-w1 draft-rows-w4 draft-rows-w4-whole draft-rows-w4-top2; do echo "GATE SKIP $name: $stale"; done
else
  run compile-sm90 '^COMPILE-ONLY PASS: ' compile_sm90
  run compile-dspark-w1 '^COMPILE-ONLY PASS: ' compile_dspark 1
  run compile-dspark-w4 '^COMPILE-ONLY PASS: ' compile_dspark 4
  run compile-dspark-w4-whole '^COMPILE-ONLY PASS: ' compile_dspark 4 whole
  run compile-dspark-w4-top2 '^COMPILE-ONLY PASS: ' compile_dspark 4 default top2
  run compile-dspark-w4-accept '^COMPILE-ONLY PASS: ' compile_dspark 4 default accept
  run prefill-skip '^PREFILL-SKIP-CHECK: PASS 2 of 2' "$PY" -m superinfer.mpk.adapters.mirage.prefill_skip_check \
    "$RUNS/compile-dspark-w1/task_graph_rank0.json" "$RUNS/compile-dspark-w4/task_graph_rank0.json"
  for world in 1 4 4-whole 4-top2; do
    run draft-rows-w$world '^DRAFT-ROWS: PASS' "$PY" -m superinfer.mpk.adapters.mirage.draft_rows_check \
      "$RUNS/compile-dspark-w$world"
  done
fi
nvshmem_builds() (  # a subshell, as compile_sm90; each script prints its own FAIL line
  # shellcheck disable=SC1090
  source "$COMPILE_ENV" > /dev/null 2>&1 || { echo "NVSHMEM-BUILDS: FAIL no compile env $COMPILE_ENV"; return 1; }
  SELFTEST_DIR="$RUNS/nvshmem-selftest" bash scripts/nvshmem-selftest.sh --compile-only &&
    ALPHA_DIR="$RUNS/nvshmem-alpha" bash scripts/nvshmem-alpha.sh --compile-only &&
    ALPHA_DIR="$RUNS/nvshmem-alpha-split" bash scripts/nvshmem-alpha.sh --variant split --compile-only &&
    ALPHA_DIR="$RUNS/nvshmem-alpha-ll" bash scripts/nvshmem-alpha.sh --variant ll --compile-only &&
    echo "NVSHMEM-BUILDS: PASS nvshmem-selftest, nvshmem-alpha and its split and ll variants compile for sm_90a"
)
run nvshmem-selftest '^NVSHMEM-BUILDS: PASS' nvshmem_builds
run act-quant '^ACT-QUANT-CHECK: PASS' "$PY" -m superinfer.mpk.adapters.cpu.act_quant_check
run kv-fp4 '^KV-FP4-CHECK: PASS' "$PY" -m superinfer.mpk.adapters.cpu.kv_fp4_check
run conf-cap '^CONF-CAP-CHECK: PASS' "$PY" -m superinfer.mpk.adapters.cpu.conf_cap_check
# CPU only: random and oracle drafts put EOS at every offset of an accepted block; no --out/device kernel.
run eos-cpu '^EOS-STEP: PASS' env PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  "$PY" scripts/eos_step.py --cpu-fixture "$RUNS/eos-cpu-fixture"
run collect '^[0-9]+ tests collected in ' "$PY" -m pytest --collect-only -q -p no:cacheprovider tests
# every test file, one pytest process each, GATE_JOBS at a time (default 6); every test left is black-box
pytest_all() {
  local dir="$RUNS/pytest" rc=0 log
  mkdir -p "$dir"
  git ls-files -co --exclude-standard -- 'tests/*test_*.py' | sort | GATE_DIR=$dir xargs -P "${GATE_JOBS:-6}" -I{} bash -c '
    log="$GATE_DIR/$(echo "$1" | tr / _).log"
    "$PY" -m pytest -q -p no:cacheprovider "$1" > "$log" 2>&1 || echo "FAILED $1" >> "$GATE_DIR/failed"' _ {}
  for log in "$dir"/*.log; do tail -n 1 "$log"; done | python3 -c '
import re, sys
n = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
for line in sys.stdin:
    for count, kind in re.findall(r"(\d+) (passed|failed|errors?|skipped)", line):
        n[kind.rstrip("s") if kind.startswith("error") else kind] += int(count)
print("%(passed)d passed, %(failed)d failed, %(error)d errors, %(skipped)d skipped" % n)'
  [ -e "$dir/failed" ] && { cat "$dir/failed"; rc=1; }
  return $rc
}
run pytest ' passed, 0 failed, 0 errors' pytest_all
echo "GATE: $([ "$fail" = 0 ] && echo PASS || echo FAIL) at $(git rev-parse --short HEAD)$(git status --porcelain --untracked-files=no | grep -q . && echo ' +uncommitted') in $((SECONDS - start)) s (logs $RUNS)"
exit "$fail"
