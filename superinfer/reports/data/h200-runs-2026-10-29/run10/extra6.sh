set -u
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1
SP=/usr/local/lib/python3.12/dist-packages
MODEL=deepseek-ai/DeepSeek-V4.1-Flash
CAP_END=${CAP_END:?epoch when the instance is destroyed}
mkdir -p /workspace/out /workspace/tmp
log() { echo "$(date +%T) $*"; }
left() { echo $(( (CAP_END - $(date +%s)) / 60 )); }
restore() { rm -rf $SP/vllm && cp -a /workspace/vllm-orig $SP/vllm; }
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
until grep -q 'EXTRA5 DONE' /workspace/batch.log; do sleep 15; done
log "EXTRA6 START ($(left) min to cap)"
if [ "$(left)" -ge 31 ]; then
  restore; rm -rf /workspace/j6d; mkdir -p /workspace/j6d /workspace/out/j6d; tar xzf /root/b10/front3.tgz -C /workspace/j6d
  if (cd /workspace/j6d && SITE_PACKAGES=$SP bash superinfer/align/node_check.sh --overlay) > /workspace/out/j6d/node_check.log 2>&1 \
     && grep -q '^ALIGN-NODE PASS' /workspace/out/j6d/node_check.log; then
    ( export SUPERINFER_ATTN_LAYER=1 SUPERINFER_SHARE_MLA_PLAN=1 PYTHONPATH=/workspace/j6d SUPERINFER_ATTN_BUILD=/workspace/attn-build-6d
      serve_bench j6d )
  else log "j6d ALIGN FAIL"; fi
else log "j6d SKIPPED: $(left) min to cap"; fi
restore
log "EXTRA6 DONE ($(left) min to cap)"
