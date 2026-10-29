set -u
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1
SP=/usr/local/lib/python3.12/dist-packages
MODEL=deepseek-ai/DeepSeek-V4.1-Flash
CAP_END=${CAP_END:?epoch when the instance is destroyed}
mkdir -p /workspace/out /workspace/tmp
log() { echo "$(date +%T) $*"; }
left() { echo $(( (CAP_END - $(date +%s)) / 60 )); }
restore() { rm -rf $SP/vllm && cp -a /workspace/vllm-orig $SP/vllm; }
unpack() { rm -rf /workspace/$1; mkdir -p /workspace/$1 /workspace/out/$1; tar xzf /root/b10/$2 -C /workspace/$1; }
check() {  # check JOB [--overlay]: node_check in /workspace/JOB against $SITE_PACKAGES (default: system)
  local j=$1; shift
  (cd /workspace/$j && bash superinfer/align/node_check.sh "$@") > /workspace/out/$j/node_check.log 2>&1
  grep -q '^ALIGN-NODE PASS' /workspace/out/$j/node_check.log || { log "$j ALIGN FAIL"; tail -2 /workspace/out/$j/node_check.log; return 1; }
}
private() {  # private JOB: a pristine copy of the image's vllm for JOB, used through PYTHONPATH
  rm -rf /workspace/sp-$1; mkdir -p /workspace/sp-$1
  cp -a /workspace/vllm-orig /workspace/sp-$1/vllm; cp -a /workspace/vllm-dist-orig /workspace/sp-$1/vllm-0.32.0.dist-info
}
run() {  # run JOB SECONDS NAME CMD...: from /workspace/JOB, rc logged
  local j=$1 s=$2 n=$3; shift 3
  (cd /workspace/$j && timeout --kill-after=20s "$s" "$@") > /workspace/out/$j/$n.log 2>&1; local rc=$?
  log "$j $n rc=$rc $(grep -ahE 'PASS|FAIL|DONE|CHECKPOINT|STEP-DELTA|MEASURED_LAMPORT' /workspace/out/$j/$n.log | tail -3 | tr '\n' ' ' | cut -c1-300)"
}
serve_bench() {  # serve_bench JOB: pinned server + agentx conc1 900 s, with the caller's env (flags, PYTHONPATH)
  local j=$1 O=/workspace/out/$1
  while kill -0 $cpid 2>/dev/null; do sleep 5; done; grep -q CLIENT-OK /workspace/client.log || { log "$j client setup failed"; return 1; }
  export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
  (cd /workspace && exec vllm serve $MODEL --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 --host 0.0.0.0 --port 8000 \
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
  /workspace/ax/bin/agentx profile --url http://localhost:8000 --model $MODEL --tokenizer $MODEL --concurrency 1 \
    --benchmark-duration 900 --tokenizer-trust-remote-code --server-metrics http://localhost:8000/metrics \
    --output-artifact-dir $O/aiperf_artifacts --public-dataset semianalysis_cc_traces_weka_062126 > $O/benchmark.log 2>&1
  log "$j agentx rc=$?"
  grep -aE 'SpecDecoding metrics' $O/serve.log | tail -3 > $O/spec.txt
  kill $spid; for i in $(seq 1 30); do kill -0 $spid 2>/dev/null || break; sleep 2; done; kill -9 $spid 2>/dev/null
  sleep 10
}
cpid=999999999
until grep -q 'BATCH DONE' /workspace/batch.log; do sleep 15; done
log "EXTRA START ($(left) min to cap)"
if grep -q 'ATTN-CHECK superinfer.kernels.attn_layer.back_half:forward_layer PASS' /workspace/out/j7b/layer_4k.log 2>/dev/null \
   && grep -q 'forward_layer_fallback PASS' /workspace/out/j7b/layer_4k.log && [ "$(left)" -ge 30 ]; then
  restore; unpack j6c j7.tgz
  if SITE_PACKAGES=$SP check j6c --overlay; then
    ( export SUPERINFER_ATTN_LAYER=1 SUPERINFER_SHARE_MLA_PLAN=1 PYTHONPATH=/workspace/j6c SUPERINFER_ATTN_BUILD=/workspace/attn-build-6c
      serve_bench j6c )
  fi
else log "j6c SKIPPED: 7b not PASS or $(left) min to cap"; fi
if [ "$(left)" -ge 8 ]; then
  restore; unpack j7n j7n.tgz
  ( export CUDA_VISIBLE_DEVICES=0; check j7n --overlay && run j7n 600 front_check2 python3 superinfer/kernels/attn_layer/check_back_half.py --front --flashmla --timeline 20 --flush memset,none )
else log "j7n SKIPPED: $(left) min to cap"; fi
restore
log "EXTRA DONE ($(left) min to cap)"
