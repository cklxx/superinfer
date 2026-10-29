#!/usr/bin/env bash
# batch.sh: 4xH200 run 12 (2026-10-29), credit-capped. Phase A, during the weight download, 1 GPU each on private
# vllm copies: S1a spec-graph dummy (GPU 0, 40 min cap), J15 attention tail variants incl. J13's 16 (GPU 1), 14a indexer select fix (GPU 2).
# Phase B on weights, gated on minutes left: Q1 gsm8k gate (stack + MHC), Z' e2e (stack + MHC), 14b 4K, 14c 300K,
# S1b TP4 prep timeline, P1 prefill A/B, J8b graph trace 6b/6d, variance repeat of the run 11 stack.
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
nvidia-smi topo -m > /workspace/out/topo.txt 2>&1
log "BATCH START ($(left) min to cap)"
( pip install -q uv && uv venv -q /workspace/ax --python 3.12 \
  && uv pip install -q --python /workspace/ax/bin/python agentx-harness==1.0.12 'datasets>=4.7.0' 'huggingface_hub[hf_xet]' \
  && /workspace/ax/bin/hf download --repo-type dataset semianalysisai/cc-traces-weka-062126 \
       --revision 23f152f6f0f9399a85901b89a6458def0ef16729 > /workspace/ds.log 2>&1 && echo CLIENT-OK ) > /workspace/client.log 2>&1 &
cpid=$!
restore; unpack s1 s1.tgz; unpack j15 i3z.tgz; unpack c1i2a c1i2.tgz
( export CUDA_VISIBLE_DEVICES=0  # system site-packages: h200_dummy.sh runs python3 -I; the other phase-A jobs use private copies
  run s1 2400 s1a bash superinfer/spec_graph/h200_dummy.sh /workspace/out/s1/s1a ) &
a1=$!
( export CUDA_VISIBLE_DEVICES=1 SITE_PACKAGES=/workspace/sp-j15 SUPERINFER_ATTN_BUILD=/workspace/attn-build-j15; private j15 && check j15 --overlay || exit 1
  export PYTHONPATH=/workspace/sp-j15:/workspace/j15
  run j15 1500 i3z_check python3 superinfer/kernels/attn_layer/check_back_half.py --front --flashmla --variants 16,32,48,56 --timeline 30 --flush memset,none ) &
a2=$!
( export CUDA_VISIBLE_DEVICES=2 SITE_PACKAGES=/workspace/sp-c1i2a SUPERINFER_ATTN_BUILD=/workspace/attn-build-c1i2a; private c1i2a && check c1i2a --overlay || exit 1
  export PYTHONPATH=/workspace/sp-c1i2a:/workspace/c1i2a
  run c1i2a 900 c1i2_ix python3 superinfer/kernels/attn_layer/check_indexer.py
  run c1i2a 1200 c1i2_bh python3 superinfer/kernels/attn_layer/check_back_half.py --front --index ) &
a3=$!
until grep -q '^DL-RC=' /workspace/dl.log 2>/dev/null; do sleep 15; done
grep -q '^DL-RC=0' /workspace/dl.log && log "weights done: $(du -sh /workspace/hf | cut -f1) ($(left) min to cap)" || { log "WEIGHTS FAIL"; tail -3 /workspace/dl.log; }
wait $a1 $a2 $a3
log "phase A done ($(left) min to cap)"
gpu_clean
grep -q '^DL-RC=0' /workspace/dl.log || { log "BATCH DONE (no weights)"; exit 1; }

# Q1: gsm8k accuracy gate, flags off / stack + MHC / off; the script overlays the system site-packages itself
if [ "$(left)" -ge 45 ]; then
  restore; unpack q1 stack.tgz
  run q1 $(secs 5400) q1 bash superinfer/bench/q1_gsm8k.sh /workspace/out/q1/r \
    "$STACK SUPERINFER_MHC_SM90=1 PYTHONPATH=/workspace/q1 SUPERINFER_ATTN_BUILD=/workspace/attn-build-q1 TORCH_EXTENSIONS_DIR=/workspace/tmp/ext-q1"
  log "q1: $(grep -aE 'MARK|accuracy|GATE' /workspace/out/q1/r/q1.log 2>/dev/null | tail -6 | tr '\n' ';' | cut -c1-600)"
  gpu_clean
else log "q1 SKIPPED: $(left) min to cap"; fi

# Z': e2e, run 11 stack + fused AllReduceMHC, vs 391.3
if [ "$(left)" -ge 28 ]; then
  restore; unpack e2e stack.tgz
  if check e2e --overlay; then
    ( export $STACK SUPERINFER_MHC_SM90=1 PYTHONPATH=/workspace/e2e SUPERINFER_ATTN_BUILD=/workspace/attn-build-e2e TORCH_EXTENSIONS_DIR=/workspace/tmp/ext-e2e
      serve_bench e2e )
  fi
else log "e2e SKIPPED: $(left) min to cap"; fi

# job 14b/14c: fixed indexer select, 4K layers 20/24, then 300K layers 20/24/28
if [ "$(left)" -ge 18 ] && grep -q 'c1i2a c1i2_bh rc=0.*BACK-HALF-CHECK PASS' /workspace/batch.log && grep -q 'c1i2a c1i2_ix rc=0.*INDEXER-CHECK PASS' /workspace/batch.log; then
  restore; unpack c1i2 c1i2.tgz
  if check c1i2 --overlay; then
    export SUPERINFER_ATTN_BUILD=/workspace/attn-build-c1i2
    run c1i2 $(secs 1800) c1i2_4k env PYTHONPATH=/workspace/c1i2 python3 superinfer/bench/attn_layer_check.py --context 4096 --layers 20,24 \
      --candidates vllm,superinfer.kernels.attn_layer.indexer:forward_attn,superinfer.kernels.attn_layer.back_half:forward_layer_index \
      --samples 100 --out /workspace/out/c1i2/c1i2_4k.json
    gpu_clean
    if [ "$(left)" -ge 40 ]; then
      run c1i2 $(secs 3000) c1i2_300k env PYTHONPATH=/workspace/c1i2 python3 superinfer/bench/attn_layer_check.py --context 308930 --layers 20,24,28 \
        --candidates vllm,superinfer.kernels.attn_layer.indexer:forward_attn,superinfer.kernels.attn_layer.back_half:forward_layer_index \
        --samples 100 --out /workspace/out/c1i2/c1i2_300k.json
      gpu_clean
    else log "c1i2_300k SKIPPED: $(left) min to cap"; fi
    unset SUPERINFER_ATTN_BUILD
  fi
else log "c1i2 SKIPPED: $(left) min to cap or 14a not PASS"; fi

# S1b: TP4 timeline, graph + next-step preparation, with fallback counts
if [ "$(left)" -ge 25 ]; then
  restore; unpack s1b s1.tgz
  run s1b $(secs 1800) s1b env SIDES=prep AB_STEPS=8 bash superinfer/spec_graph/h200_tp4_timeline.sh /workspace/out/s1b/tl
  gpu_clean
else log "s1b SKIPPED: $(left) min to cap"; fi

# P1: prefill A/B for the TTFT regression (the script overlays and builds itself)
if [ "$(left)" -ge 25 ]; then
  restore; unpack pf pf.tgz
  run pf $(secs 2700) pf env BUDGET=$(secs 2400) bash superinfer/bench/h200_prefill_ab.sh /workspace/out/pf/ab
  gpu_clean
else log "pf SKIPPED: $(left) min to cap"; fi

# J8b: whole-graph trace, 6b vs 6d (needs nsys from S1b/P1 and the client venv)
restore; unpack front front3.tgz; cp /root/b12/prof-flag2.sh /root/b12/graph_steps.py /workspace/
for side in "6b SUPERINFER_ATTN_BACK_HALF=1 SUPERINFER_SHARE_MLA_PLAN=1" "6d SUPERINFER_ATTN_LAYER=1 SUPERINFER_SHARE_MLA_PLAN=1"; do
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
if [ "$(left)" -ge 28 ]; then
  restore; unpack var stack.tgz
  if check var --overlay; then
    ( export $STACK PYTHONPATH=/workspace/var SUPERINFER_ATTN_BUILD=/workspace/attn-build-var TORCH_EXTENSIONS_DIR=/workspace/tmp/ext-var
      serve_bench var )
  fi
else log "var SKIPPED: $(left) min to cap"; fi
restore
log "BATCH DONE ($(left) min to cap)"
