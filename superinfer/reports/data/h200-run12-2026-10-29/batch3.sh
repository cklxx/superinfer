#!/usr/bin/env bash
# batch3.sh: run 12 rest, after batch2.sh was stopped during P1: job 18 indexer crossover, J8b 6d side, variance (if it leaves the post-batch 1-GPU jobs room).
set -u
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1
SP=/usr/local/lib/python3.12/dist-packages
MODEL=deepseek-ai/DeepSeek-V4.1-Flash
CAP_END=${CAP_END:?epoch when the instance is destroyed}
mkdir -p /workspace/out /workspace/tmp
log() { echo "$(date +%T) $*"; }
left() { echo $(( (CAP_END - $(date +%s)) / 60 )); }
[ -d /workspace/vllm-orig ] || cp -a $SP/vllm /workspace/vllm-orig
[ -d /workspace/vllm-dist-orig ] || cp -a $SP/vllm-0.32.0.dist-info /workspace/vllm-dist-orig
restore() { rm -rf $SP/vllm && cp -a /workspace/vllm-orig $SP/vllm; }
unpack() { rm -rf /workspace/$1; mkdir -p /workspace/$1 /workspace/out/$1; tar xzf /root/b12/$2 -C /workspace/$1; }
private() {  # private JOB: pristine vllm copy for JOB, used through PYTHONPATH
  rm -rf /workspace/sp-$1; mkdir -p /workspace/sp-$1
  cp -a /workspace/vllm-orig /workspace/sp-$1/vllm; cp -a /workspace/vllm-dist-orig /workspace/sp-$1/vllm-0.32.0.dist-info
}
check() {  # check JOB [--overlay], with the caller's SITE_PACKAGES
  local j=$1; shift
  (cd /workspace/$j && bash superinfer/align/node_check.sh "$@") > /workspace/out/$j/node_check.log 2>&1
  grep -q '^ALIGN-NODE PASS' /workspace/out/$j/node_check.log || { log "$j ALIGN FAIL"; tail -2 /workspace/out/$j/node_check.log; return 1; }
}
run() {  # run JOB SECONDS NAME CMD...: from /workspace/JOB, rc + key lines logged
  local j=$1 s=$2 n=$3; shift 3
  (cd /workspace/$j && timeout --kill-after=20s "$s" "$@") > /workspace/out/$j/$n.log 2>&1; local rc=$?
  log "$j $n rc=$rc $(grep -ahE 'PASS|FAIL|^MEASURED|OUTPUT_COMPARE|GATE|STATE:' /workspace/out/$j/$n.log | grep -v FAIL_EXPECTED | tail -6 | tr '\n' ';' | cut -c1-600)"
}
gpu_clean() {  # kill leftover GPU processes by PID (a timed-out job can leave its server behind)
  local p
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null; done
  for _ in $(seq 24); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && return; sleep 5; done
}
secs() { local s=$(( ($(left) - 3) * 60 )); [ $s -lt $1 ] && echo $s || echo $1; }
serve_bench() {  # serve_bench JOB: pinned server + agentx conc1 900 s, with the caller's env (flags, PYTHONPATH)
  local j=$1 O=/workspace/out/$1
  while kill -0 $cpid 2>/dev/null; do sleep 5; done; grep -q CLIENT-OK /workspace/client.log || { log "$j client setup failed"; return 1; }
  export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
  (cd /workspace && exec setsid vllm serve $MODEL --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 --host 0.0.0.0 --port 8000 \
    --served-model-name $MODEL --tensor-parallel-size 4 --language-model-only \
    --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
    --reasoning-parser deepseek_v41 --engram-config '{"cpu_offload":true}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51,"enable_adaptive_verification":false}' \
    --max-model-len 1048576 --max-cudagraph-capture-size 64 --max-num-batched-tokens 4096 --max-num-seqs 16 \
    --safetensors-load-strategy prefetch --disable-uvicorn-access-log) > $O/serve.log 2>&1 &
  local spid=$!
  until curl -sf localhost:8000/health > /dev/null; do
    kill -0 $spid 2>/dev/null || { log "$j server died"; tail -5 $O/serve.log; return 1; }
    sleep 10
  done
  log "$j server ready ($(left) min to cap)"
  local p; for p in $(pgrep -s $spid); do grep -l -e attn_back_half -e superinfer_moe_gemm /proc/$p/maps 2>/dev/null; done > $O/maps.txt
  log "$j maps: back_half $(for p in $(pgrep -s $spid); do grep -l attn_back_half /proc/$p/maps 2>/dev/null; done | wc -l) moe_gemm $(for p in $(pgrep -s $spid); do grep -l superinfer_moe_gemm /proc/$p/maps 2>/dev/null; done | wc -l) mhc_log $(grep -c 'Lamport all-reduce fused with mHC' $O/serve.log)"
  /workspace/ax/bin/agentx profile --url http://localhost:8000 --model $MODEL --tokenizer $MODEL --concurrency 1 \
    --benchmark-duration 900 --tokenizer-trust-remote-code --server-metrics http://localhost:8000/metrics \
    --output-artifact-dir $O/aiperf_artifacts --public-dataset semianalysis_cc_traces_weka_062126 > $O/benchmark.log 2>&1
  log "$j agentx rc=$? $(grep -aiE 'tokens/sec/user|output token throughput per user' $O/benchmark.log | head -2 | tr -s ' ' | tr '\n' ';' | cut -c1-300)"
  grep -aE 'SpecDecoding metrics' $O/serve.log | tail -3 > $O/spec.txt
  kill -TERM -- -$spid; for i in $(seq 1 30); do kill -0 $spid 2>/dev/null || break; sleep 2; done; kill -9 -- -$spid 2>/dev/null
  gpu_clean; sleep 5
}
STACK="SUPERINFER_ATTN_LAYER=1 SUPERINFER_SHARE_MLA_PLAN=1 SUPERINFER_MOE_GEMM=1"
cpid=999999999
PPID1=${PPID1:?pid of the running P1 timeout}
log "BATCH3 START: waiting for P1 ($PPID1) ($(left) min to cap)"
while kill -0 $PPID1 2>/dev/null; do sleep 10; done
log "pf pf done $(grep -ahE 'LATENCY|PASS|FAIL|^==' /workspace/out/pf/pf.log | tail -6 | tr '\n' ';' | cut -c1-600)"
gpu_clean
# job 18: indexer crossover, layers 24/28, one launch timed below the 200K threshold
if [ "$(left)" -ge 30 ]; then
  restore; unpack xover xover.tgz
  if check xover --overlay; then
    for ctx in 196608 131072 262144; do
      [ "$(left)" -ge 22 ] || { log "xover $ctx SKIPPED: $(left) min to cap"; continue; }
      run xover $(secs 900) xover_$ctx env SUPERINFER_ATTN_BUILD=/workspace/attn-build-xover SUPERINFER_ATTN_INDEXER_MIN_LEN=0 PYTHONPATH=/workspace/xover \
        python3 superinfer/bench/attn_layer_check.py --context $ctx --layers 24,28 \
        --candidates vllm,superinfer.kernels.attn_layer.back_half:forward,superinfer.kernels.attn_layer.back_half:forward_layer_index \
        --samples 100 --out /workspace/out/xover/xover_$ctx.json
      gpu_clean
    done
  fi
else log "xover SKIPPED: $(left) min to cap"; fi

# J8b: whole-graph trace, 6b vs 6d (needs nsys from S1b/P1 and the client venv)
restore; unpack front front3.tgz; cp /root/b12/prof-flag2.sh /root/b12/graph_steps.py /workspace/
for side in "6d SUPERINFER_ATTN_LAYER=1 SUPERINFER_SHARE_MLA_PLAN=1"; do  # 6b side dropped for job 18
  set -- $side
  if [ "$(left)" -ge 26 ]; then
    restore
    (cd /workspace && TRACE=graph timeout --kill-after=20s $(secs 1800) bash prof-flag2.sh "$@") > /workspace/out/front/$1.log 2>&1
    log "front $1 rc=$? $(grep -aE 'PROF-FLAG-DONE|agentx rc|ALIGN|died|no nsys' /workspace/out/front/$1.log | tr '\n' ';' | cut -c1-300)"
    cp /workspace/prof-$1/graph_steps.txt /workspace/out/front/graph_steps-$1.txt 2>/dev/null
    cp /workspace/prof-$1/kern.csv* /workspace/out/front/ 2>/dev/null
    cp /workspace/out-$1/spec.txt /workspace/out/front/spec-$1.txt 2>/dev/null
    gpu_clean
  else log "front $1 SKIPPED: $(left) min to cap"; fi
done

# variance: the run 11 e2e stack again (MHC off), same node as 391.3
if [ "$(left)" -ge 40 ]; then
  restore; unpack var stack.tgz
  if check var --overlay; then
    ( export $STACK PYTHONPATH=/workspace/var SUPERINFER_ATTN_BUILD=/workspace/attn-build-var TORCH_EXTENSIONS_DIR=/workspace/tmp/ext-var
      serve_bench var )
  fi
else log "var SKIPPED: $(left) min to cap"; fi
restore
log "BATCH DONE ($(left) min to cap)"
