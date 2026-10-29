#!/usr/bin/env bash
# profile-ix.sh: baseline per-kernel profile of the pinned vLLM v0.32.0 server (TP4, DSpark k5 synthetic 3.51) under
# nsys with node-level CUDA-graph tracing, on the AgentX coding traces at concurrency 1.
# Same server command as the 315 tok/s baseline plus --profiler-config cuda (vLLM calls cudaProfilerStart/Stop on
# /start_profile, bounded to MAX_IT engine iterations); nsys records only that window.
MAX_IT=${MAX_IT:-300} WARM=${WARM:-300} BENCH=${BENCH:-600}
export HF_HOME=/workspace/hf
cd /workspace || exit 1
log() { echo "$(date +%T) $*"; }

log "align"
bash /workspace/si/superinfer/align/node_check.sh > /workspace/align.log 2>&1; tail -3 /workspace/align.log
grep -q '^ALIGN-NODE PASS' /workspace/align.log || { log "ALIGN FAILED"; cat /workspace/align.log; exit 1; }

log "nsys install"
( apt-get update -qq && pkg=$(apt-cache search --names-only '^nsight-systems-20' | awk '{print $1}' | sort -V | tail -1) \
  && echo "pkg $pkg" && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "$pkg" ) > nsys-install.log 2>&1
NSYS=$(ls /opt/nvidia/nsight-systems*/bin/nsys /usr/local/bin/nsys /usr/bin/nsys 2>/dev/null | head -1)
[ -x "$NSYS" ] || { log "nsys install failed"; tail -5 nsys-install.log; exit 1; }
log "nsys $($NSYS --version)"

log "client venv"
( pip install -q uv && uv venv -q /workspace/ax --python 3.12 \
  && uv pip install -q --python /workspace/ax/bin/python agentx-harness==1.0.12 'datasets>=4.7.0' 'huggingface_hub[hf_xet]' \
  && /workspace/ax/bin/hf download --repo-type dataset semianalysisai/cc-traces-weka-062126 --revision 23f152f6f0f9399a85901b89a6458def0ef16729 > ds.log 2>&1 \
  && echo CLIENT-OK ) > client.log 2>&1 &
cpid=$!

log "waiting for weights"
until grep -q '^DL-RC=' dl.log 2>/dev/null; do sleep 15; done
grep -q '^DL-RC=0' dl.log || { log "weights download failed"; tail -5 dl.log; exit 1; }

export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
mkdir -p prof
nohup "$NSYS" profile -o /workspace/prof/base --force-overwrite true -t cuda,nvtx --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop --trace-fork-before-exec=true --sample=none --cpuctxsw=none \
  vllm serve deepseek-ai/DeepSeek-V4.1-Flash --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 --host 0.0.0.0 --port 8000 \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash --tensor-parallel-size 4 --language-model-only \
  --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 --engram-config '{"cpu_offload":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51,"enable_adaptive_verification":false}' \
  --max-model-len 1048576 --max-cudagraph-capture-size 64 --max-num-batched-tokens 4096 --max-num-seqs 16 \
  --safetensors-load-strategy prefetch --disable-uvicorn-access-log \
  --profiler-config "{\"profiler\":\"cuda\",\"max_iterations\":$MAX_IT}" > serve.log 2>&1 &
spid=$!
log "serve pid $spid"
until curl -sf localhost:8000/health > /dev/null; do
  kill -0 $spid 2>/dev/null || { log "server died"; tail -30 serve.log; exit 1; }
  sleep 10
done
log "server ready"

wait $cpid; grep -q CLIENT-OK client.log || { log "client setup failed"; tail -20 client.log; exit 1; }
mkdir -p out
log "agentx conc1 $BENCH s (unsafe-override: shorter than 900 s)"
/workspace/ax/bin/agentx profile --url http://localhost:8000 --model deepseek-ai/DeepSeek-V4.1-Flash \
  --tokenizer deepseek-ai/DeepSeek-V4.1-Flash --concurrency 1 --benchmark-duration "$BENCH" \
  --tokenizer-trust-remote-code --server-metrics http://localhost:8000/metrics \
  --output-artifact-dir /workspace/out/aiperf_artifacts --public-dataset semianalysis_cc_traces_weka_062126 \
  --unsafe-override > out/benchmark.log 2>&1 &
apid=$!
sleep "$WARM"
log "start_profile ($MAX_IT iterations)"
curl -s -X POST localhost:8000/start_profile -w ' http %{http_code}\n'
sleep 120
curl -s -X POST localhost:8000/stop_profile -w ' http %{http_code}\n'
log "profile window closed"
wait $apid; log "agentx rc=$?"
grep -aE 'SpecDecoding metrics' serve.log | tail -3 > out/spec.txt
log "stopping server so nsys writes the report"
kill -INT $spid; for i in $(seq 1 120); do kill -0 $spid 2>/dev/null || break; sleep 5; done
ls -la prof/
rep=$(ls prof/*.nsys-rep 2>/dev/null | head -1)
[ -n "$rep" ] || { log "no nsys report"; exit 1; }
"$NSYS" stats --report cuda_gpu_kern_sum --format csv -o prof/kern "$rep" > /dev/null 2>&1
"$NSYS" export --type sqlite --force-overwrite true -o prof/base.sqlite "$rep" > /dev/null 2>&1
ls -la prof/
log "PROFILE-DONE"
