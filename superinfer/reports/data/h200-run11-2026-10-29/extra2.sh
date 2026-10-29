set -u
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1
SP=/usr/local/lib/python3.12/dist-packages
SNAP=/workspace/hf/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6
CAP_END=${CAP_END:?epoch when the instance is destroyed}
mkdir -p /workspace/out /workspace/tmp
log() { echo "$(date +%T) $*"; }
left() { echo $(( (CAP_END - $(date +%s)) / 60 )); }
[ -d /workspace/vllm-orig ] || cp -a $SP/vllm /workspace/vllm-orig
[ -d /workspace/vllm-dist-orig ] || cp -a $SP/vllm-0.32.0.dist-info /workspace/vllm-dist-orig
restore() { rm -rf $SP/vllm && cp -a /workspace/vllm-orig $SP/vllm; }
unpack() { rm -rf /workspace/$1; mkdir -p /workspace/$1 /workspace/out/$1; tar xzf /root/b11/$2 -C /workspace/$1; }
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
  log "$j $n rc=$rc $(grep -ahE 'PASS|FAIL|^MEASURED|OUTPUT_COMPARE' /workspace/out/$j/$n.log | grep -v FAIL_EXPECTED | sed -E 's/ \| humming spread.*//' | tail -5 | tr '\n' ';' | cut -c1-500)"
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
MODEL=deepseek-ai/DeepSeek-V4.1-Flash
log "EXTRA2 START ($(left) min to cap)"
( pip install -q uv && uv venv -q /workspace/ax --python 3.12 \
  && uv pip install -q --python /workspace/ax/bin/python agentx-harness==1.0.12 'datasets>=4.7.0' 'huggingface_hub[hf_xet]' \
  && /workspace/ax/bin/hf download --repo-type dataset semianalysisai/cc-traces-weka-062126 \
       --revision 23f152f6f0f9399a85901b89a6458def0ef16729 > /workspace/ds.log 2>&1 && echo CLIENT-OK ) > /workspace/client.log 2>&1 &
cpid=$!
while pgrep -f 'superinfer/bench/attn_layer_check.py' > /dev/null; do sleep 5; done
log "c1ib 4K finished: $(grep -aE 'ATTN-CHECK|ATTN-PLANS' /workspace/out/c1ib/c1i_4k.log | tr '\n' ' ' | cut -c1-300)"
if [ "$(left)" -ge 26 ]; then
  restore; unpack e2e stack.tgz
  if check e2e --overlay; then
    ( export SUPERINFER_ATTN_LAYER=1 SUPERINFER_SHARE_MLA_PLAN=1 SUPERINFER_MOE_GEMM=1 PYTHONPATH=/workspace/e2e SUPERINFER_ATTN_BUILD=/workspace/attn-build-e2e TORCH_EXTENSIONS_DIR=/workspace/tmp/ext-e2e
      serve_bench e2e )
  fi
else log "e2e SKIPPED: $(left) min to cap"; fi
restore
if [ "$(left)" -ge 6 ]; then
  unpack ds stream.tgz
  ( export CUDA_VISIBLE_DEVICES=0 SITE_PACKAGES=/workspace/sp-ds; private ds && check ds --overlay || exit 1
    export PYTHONPATH=/workspace/sp-ds:superinfer/kernels/moe_gemm:superinfer/bench TORCH_EXTENSIONS_DIR=/workspace/tmp/ext-ds
    run ds 240 s1 python3 superinfer/bench/moe_gemm_bench.py --ours moe_gemm:make_ours_stream --out /workspace/out/ds/stream_minb2.h200.json
    [ "$(left)" -ge 4 ] && run ds 150 s2 env SI_MOE_DIAG=SI_STAMPS python3 si_gemm_stamps.py 36:21
    true )
else log "ds SKIPPED: $(left) min to cap"; fi
log "EXTRA2 DONE ($(left) min to cap)"
