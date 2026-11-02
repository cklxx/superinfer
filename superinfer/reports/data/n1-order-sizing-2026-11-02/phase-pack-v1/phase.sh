#!/usr/bin/env bash
# N1-A serving phase (diag1 release2 subpack): paired real-trace A/B of
# SUPERINFER_MOE_RING_AFTER_SHARED_W13 (off, then on) on one private runtime, a
# torch-profiler CUPTI order window per arm after its load, and gsm8k on the live
# servers (off twice, on once). Writes only OUT, /workspace/sp-n1, /workspace/n1,
# /workspace/tmp/n1. Kills only its own server session. Frozen rules: CLAIMS record 5.
set -uo pipefail
OUT=${1:?usage: phase.sh OUT}
HERE=$(cd "$(dirname "$0")" && pwd)
WS=${N1_DRY_WORKSPACE:-/workspace}  # override for CPU dry runs only
mkdir -p "$WS/tmp/n1" && export TMPDIR=$WS/tmp/n1
SRC=$WS/n1 RT=$WS/sp-n1
FLAG=SUPERINFER_MOE_RING_AFTER_SHARED_W13
MARK='SUPERINFER_MOE_RING_AFTER_SHARED_W13: routed experts wait'
REAL_SPEC='{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"standard","enable_adaptive_verification":false}'
NAME=$HF_HOME/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6
SPID=
verdict() { echo "N1-A $1" >> "$OUT/summary.txt"; log "N1-A $1"; exit "$2"; }
stop_server() {
  [ -n "$SPID" ] || return 0
  kill -TERM -- "-$SPID" 2>/dev/null
  for _ in $(seq 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 2; done
  kill -9 -- "-$SPID" 2>/dev/null; SPID=
  for _ in $(seq 24); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && return 0; sleep 5; done
  log "N1 GPUs still busy after own server stop: refusing to kill unowned PIDs"; return 1
}
trap 'stop_server' EXIT

# Setup: private copy of the pristine image vLLM plus this pack's overlay (028fb4de6).
[ ! -e "$SRC" ] && [ ! -e "$RT" ] || verdict "FAIL: $SRC or $RT already exists" 1
mkdir -p "$SRC" && tar xzf "$HERE/n1-overlay.tgz" -C "$SRC" || verdict "FAIL: overlay unpack" 1
private n1 || verdict "FAIL: private runtime copy" 1
uv venv --system-site-packages --python "$IMAGE_PY" "$RT/.venv" > "$OUT/venv.log" 2>&1 || verdict "FAIL: venv" 1
PATH="$RT/.venv/bin:$PATH" SITE_PACKAGES="$RT" check n1 --overlay || verdict "FAIL: overlay alignment" 1
cp -a "$SRC/superinfer" "$RT/superinfer" || verdict "FAIL: superinfer copy" 1
grep -q "$FLAG" "$RT/vllm/model_executor/layers/fused_moe/runner/shared_experts.py" || verdict "FAIL: flag missing from runtime" 1
PYTHONPATH="$RT" "$RT/.venv/bin/python" -c "import vllm,sys; sys.exit(0 if vllm.__file__.startswith('$RT/') else 1)" \
  || verdict "FAIL: vllm is not the private runtime" 1
log "N1 setup PASS ($(left) min to cap)"

arm() {  # arm off|on: one server, smoke + real-trace load, gsm8k, profiler window, stop
  local a=$1 O=$OUT/$1
  mkdir -p "$O/torch" "$OUT/q1"
  (
    unset SB_SPEC $(compgen -e | grep '^SUPERINFER_')
    [ "$a" = on ] && export "$FLAG=1"
    export PYTHONPATH="$RT" PATH="$RT/.venv/bin:$PATH" VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
    echo "env SUPERINFER_*: $(compgen -e | grep '^SUPERINFER_' | tr '\n' ' ')" > "$O/env.txt"
    cd "$WS" && exec setsid vllm serve "$MODEL" --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 --host 0.0.0.0 --port 8000 \
      --served-model-name "$NAME" --tensor-parallel-size 4 --language-model-only \
      --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
      --reasoning-parser deepseek_v41 --engram-config '{"cpu_offload":true}' --speculative-config "$REAL_SPEC" \
      --max-model-len 1048576 --max-cudagraph-capture-size 64 --max-num-batched-tokens 4096 --max-num-seqs 16 \
      --safetensors-load-strategy prefetch --disable-uvicorn-access-log \
      --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$O/torch\",\"torch_profiler_activities\":[\"CUDA\"],\"torch_profiler_with_stack\":false,\"ignore_frontend\":true,\"max_iterations\":20}"
  ) > "$O/serve.log" 2>&1 &
  SPID=$!
  local t0; t0=$(date +%s)
  until curl -sf localhost:8000/health > /dev/null; do
    kill -0 "$SPID" 2>/dev/null || { log "n1 $a server died"; tail -5 "$O/serve.log"; return 1; }
    (( $(date +%s) - t0 < 1500 )) || { log "n1 $a server not ready in 25 min"; return 1; }
    sleep 10
  done
  log "n1 $a server ready after $(( $(date +%s) - t0 )) s ($(left) min to cap)"
  env -u PYTHONPATH bash "$REAL_KIT/run-real-load.sh" "$O" http://localhost:8000 --smoke > "$O/real-smoke.log" 2>&1 \
    || { log "n1 $a smoke failed"; return 1; }
  env -u PYTHONPATH bash "$REAL_KIT/run-real-load.sh" "$O" http://localhost:8000 > "$O/benchmark.log" 2>&1; local brc=$?
  "$AX/bin/python" -I -B "$HERE/collect_aiperf.py" "$O" > "$O/collect.log" 2>&1; local crc=$?
  log "n1 $a load rc=$brc export rc=$crc"
  local labels=on; [ "$a" = off ] && labels="off_a off_b"
  for l in $labels; do
    env -u PYTHONPATH "$IMAGE_PY" -I -B "$SRC/superinfer/bench/q1_gsm8k.py" run --eval "$HERE/gsm8k_eval.py" \
      --label "$l" --output "$OUT/q1/$l.json" >> "$OUT/q1/q1.log" 2>&1 || log "n1 gsm8k $l failed"
  done
  # Order window after the timed load: 20 engine steps of one decode request.
  curl -sf -m 120 -X POST localhost:8000/start_profile -H 'Content-Type: application/json' -d '{}' > /dev/null || log "n1 $a start_profile failed"
  curl -sf -m 300 localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a 300-word story about a lighthouse.\"}],\"max_tokens\":512,\"temperature\":1.0}" > "$O/window-request.json" || true
  curl -sf -m 300 -X POST localhost:8000/stop_profile > /dev/null || log "n1 $a stop_profile failed"
  local last=-1 size
  for _ in $(seq 36); do size=$(du -sb "$O/torch" | cut -f1); [ "$size" = "$last" ] && [ "$size" -gt 4096 ] && break; last=$size; sleep 5; done
  log "n1 $a markers: flag ranks $(grep -aF "$MARK" "$O/serve.log" | grep -ao 'Worker_TP[0-3]' | sort -u | wc -l)/4; trace bytes $(du -sb "$O/torch" | cut -f1)"
  stop_server || return 1
  [ "$brc" = 0 ] && [ "$crc" = 0 ]
}

for a in off on; do
  need=30; [ "$a" = off ] && need=40  # MODEL min: startup 3-11.4 + load 16 + gsm8k 2-5 + window/stop 4
  [ "$(left)" -ge "$need" ] || verdict "SKIPPED: $a arm needs $need min, $(left) left" 1
  arm "$a" || verdict "FAIL: $a arm did not complete" 1
done

pair=$("$AX/bin/python" -I -B "$HERE/pair_real.py" "$OUT/off" "$OUT/on" 2>&1 | tee "$OUT/pair.txt" | tail -1)
"$AX/bin/python" -I -B "$HERE/order_check.py" "$OUT/off" "$OUT/on" > "$OUT/order.json" 2> "$OUT/order.txt"
q1=$(env -u PYTHONPATH "$IMAGE_PY" -I -B "$SRC/superinfer/bench/q1_gsm8k.py" gate "$OUT/q1/off_a.json" "$OUT/q1/off_b.json" "$OUT/q1/on.json" 2>&1 | tee "$OUT/q1/gate.txt" | tail -1)
on_ranks=$(grep -aF "$MARK" "$OUT/on/serve.log" | grep -ao 'Worker_TP[0-3]' | sort -u | wc -l)
off_ranks=$(grep -aF "$MARK" "$OUT/off/serve.log" | grep -ao 'Worker_TP[0-3]' | sort -u | wc -l)
order_ok=$("$AX/bin/python" -I -B -c "
import json, sys
d = json.load(open(sys.argv[1]))
on, off = d.get('on', {}), d.get('off', {})
ok = (len(on.get('ranks', {})) >= 4 and all(v['layers'] >= 200 for v in on['ranks'].values())
      and (on.get('min_fraction') or 0) >= 0.95 and len(off.get('ranks', {})) >= 4)
print('PASS' if ok else 'FAIL', f\"on min {on.get('min_fraction')} off min {off.get('min_fraction')} off max {off.get('max_fraction')} layers on/off {on.get('layers')}/{off.get('layers')}\")
" "$OUT/order.json" 2>&1)
log "N1 pair: $pair"; log "N1 order: $order_ok"; log "N1 gsm8k: $q1"; log "N1 flag ranks on/off: $on_ranks/$off_ranks"
line="MEASURED ${pair#PAIR MEASURED }; CUPTI order ${order_ok}; gsm8k ${q1}; flag ranks on/off ${on_ranks}/${off_ranks}"
case "$pair" in "PAIR MEASURED"*) ;; *) verdict "FAIL: $line" 1 ;; esac
case "$order_ok" in PASS*) ;; *) verdict "FAIL: $line" 1 ;; esac
case "$q1" in *"Q1-GATE PASS"*) ;; *) verdict "FAIL: $line" 1 ;; esac
[ "$on_ranks" = 4 ] && [ "$off_ranks" = 0 ] || verdict "FAIL: $line" 1
verdict "PASS $line" 0
