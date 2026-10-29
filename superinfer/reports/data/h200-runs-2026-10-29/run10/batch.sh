#!/usr/bin/env bash
# batch.sh: 4xH200 batch run10 (2026-10-29). Phase A: three 1-GPU jobs side by side (S1 on the system site-packages
# because its bench runs python3 -I; 7a and G1 on private copies of the image's vllm via PYTHONPATH), plus the client
# venv, while the weights download. Phase B: 4-GPU jobs in order M1, 6b (serving with our attention flags), 7b, each only
# if the hard cap leaves room. Results in /workspace/out/<job>/; one line per step in /workspace/batch.log.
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
nvidia-smi topo -m > /workspace/out/topo.txt 2>&1
log "BATCH START ($(left) min to cap)"

# --- phase A
( pip install -q uv && uv venv -q /workspace/ax --python 3.12 \
  && uv pip install -q --python /workspace/ax/bin/python agentx-harness==1.0.12 'datasets>=4.7.0' 'huggingface_hub[hf_xet]' \
  && /workspace/ax/bin/hf download --repo-type dataset semianalysisai/cc-traces-weka-062126 \
       --revision 23f152f6f0f9399a85901b89a6458def0ef16729 > /workspace/ds.log 2>&1 && echo CLIENT-OK ) > /workspace/client.log 2>&1 &
cpid=$!
restore
unpack s1 s1.tgz; unpack j7 j7.tgz; unpack g1 g1.tgz
( export CUDA_VISIBLE_DEVICES=0 BUDGET=900
  run s1 1000 timing bash superinfer/spec_graph/h200_timing.sh /workspace/out/s1/res ) &
a1=$!
( export CUDA_VISIBLE_DEVICES=1 SITE_PACKAGES=/workspace/sp-j7 PYTHONPATH=/workspace/sp-j7 SUPERINFER_ATTN_BUILD=/workspace/attn-build-7a
  private j7 && check j7 --overlay \
  && run j7 1500 front_check python3 superinfer/kernels/attn_layer/check_back_half.py --front --humming --flashmla \
       --timeline 30 --flush memset,read,none ) &
a2=$!
( export CUDA_VISIBLE_DEVICES=2 SITE_PACKAGES=/workspace/sp-g1 PYTHONPATH=/workspace/sp-g1 MAX_JOBS=8
  private g1 && check g1 || exit 1
  export PYTHONPATH=/workspace/sp-g1:superinfer/bench:superinfer/kernels/moe_gemm TORCH_EXTENSIONS_DIR=/workspace/tmp/si-moe-ext
  B=superinfer/bench/moe_gemm_bench.py O=/workspace/out/g1
  run g1 900 v1 python3 $B --ours moe_gemm:make_ours --out $O/v1.h200.json
  for st in 4 8; do run g1 900 v2_s$st env SI_MOE_STAGES=$st python3 $B --ours moe_gemm:make_ours_v2 --out $O/v2_s$st.h200.json; done
  run g1 900 v2_s4_nocompute env SI_MOE_STAGES=4 SI_MOE_NOCOMPUTE=1 python3 $B --ours moe_gemm:make_ours_v2 --out $O/v2_s4_nocompute.h200.json
  for st in 4 8; do run g1 900 v2_s${st}_stamps env SI_MOE_STAGES=$st SI_MOE_STAMPS=1 python3 superinfer/kernels/moe_gemm/v2_stamps.py; done ) &
a3=$!
wait $a1 $a2 $a3
log "PHASE A DONE ($(left) min to cap)"

# --- phase B
until grep -q '^DL-RC=' /workspace/dl.log 2>/dev/null; do sleep 15; done
grep -q '^DL-RC=0' /workspace/dl.log || { log "WEIGHTS FAIL"; tail -5 /workspace/dl.log; log "BATCH DONE"; exit 1; }
log "weights done: $(du -sh /workspace/hf | cut -f1)"

restore; unpack m1 m1.tgz
run m1 300 lamport bash /workspace/m1/superinfer/bench/run_peer_physical.sh /workspace/out/m1/results lamport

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
if [ "$(left)" -ge 40 ]; then
  restore; unpack j6b j6b.tgz
  if SITE_PACKAGES=$SP check j6b --overlay; then
    ( export SUPERINFER_ATTN_BACK_HALF=1 SUPERINFER_SHARE_MLA_PLAN=1 PYTHONPATH=/workspace/j6b SUPERINFER_ATTN_BUILD=/workspace/attn-build-6b
      serve_bench j6b )
  fi
else log "j6b SKIPPED: $(left) min to cap"; fi
if [ "$(left)" -ge 35 ]; then
  restore; unpack j7b j7.tgz
  if check j7b --overlay; then
    run j7b 2400 layer_4k env SUPERINFER_ATTN_BUILD=/workspace/attn-build-7b python3 superinfer/bench/attn_layer_check.py --context 4096 \
      --candidates vllm,superinfer.kernels.attn_layer.back_half:forward_layer,superinfer.kernels.attn_layer.back_half:forward_layer_fallback \
      --samples 100 --out /workspace/out/j7b/layer_4k.json
  fi
else log "j7b SKIPPED: $(left) min to cap"; fi
restore
log "BATCH DONE ($(left) min to cap)"
