#!/usr/bin/env bash
# batch.sh: 4xH200 run 11 (2026-10-29), short credit-capped batch. Phase A, during the weight download, 1 GPU each on
# private vllm copies: D1' #460 bench (GPU 0), J11a in-launch indexer check (GPU 1), J10 front prefetch check (GPU 2).
# Phase B on weights: D3' moe_layer_check, J11b attn_layer_check 4K all layers, J11c 300K layers 20/24/28 if time.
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
nvidia-smi topo -m > /workspace/out/topo.txt 2>&1
log "BATCH START ($(left) min to cap)"
restore; unpack dk dock.tgz; unpack c1i c1i.tgz; unpack fp fp.tgz
( export CUDA_VISIBLE_DEVICES=0 SITE_PACKAGES=/workspace/sp-dk; private dk && check dk --overlay || exit 1
  export PYTHONPATH=/workspace/sp-dk:superinfer/kernels/moe_gemm:superinfer/bench TORCH_EXTENSIONS_DIR=/workspace/tmp/ext-dk
  run dk 600 d1 python3 superinfer/bench/moe_gemm_bench.py --ours moe_gemm:make_ours --out /workspace/out/dk/ours_inplace2.h200.json ) &
a1=$!
( export CUDA_VISIBLE_DEVICES=1 SITE_PACKAGES=/workspace/sp-c1i SUPERINFER_ATTN_BUILD=/workspace/attn-build-c1i; private c1i && check c1i --overlay || exit 1
  export PYTHONPATH=/workspace/sp-c1i:/workspace/c1i
  run c1i 1200 c1i_check python3 superinfer/kernels/attn_layer/check_back_half.py --front --index ) &
a2=$!
( export CUDA_VISIBLE_DEVICES=2 SITE_PACKAGES=/workspace/sp-fp SUPERINFER_ATTN_BUILD=/workspace/attn-build-fp; private fp && check fp --overlay || exit 1
  export PYTHONPATH=/workspace/sp-fp:/workspace/fp
  run fp 1500 fp_check python3 superinfer/kernels/attn_layer/check_back_half.py --front --humming --flashmla --timeline 30 --flush memset,read,none ) &
a3=$!
until grep -q '^DL-RC=' /workspace/dl.log 2>/dev/null; do sleep 15; done
grep -q '^DL-RC=0' /workspace/dl.log && log "weights done: $(du -sh /workspace/hf | cut -f1) ($(left) min to cap)" || { log "WEIGHTS FAIL"; tail -3 /workspace/dl.log; }
wait $a1
# D3' needs the system site-packages: wait for nothing else, other phase-A jobs use private copies
if [ "$(left)" -ge 6 ] && grep -q '^DL-RC=0' /workspace/dl.log; then
  restore; unpack dk3 dock.tgz
  if check dk3 --overlay; then
    run dk3 $(( ($(left) - 2) * 60 < 600 ? ($(left) - 2) * 60 : 600 )) d3 env PYTHONPATH=/workspace/dk3 python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
      superinfer/bench/moe_layer_check.py --model $SNAP --layer 3 --rows 1 2 3 4 5 6 8 12 \
      --candidate superinfer.kernels.moe_gemm.dock:layer_check_candidate --atol 0 --rtol 1e-2 --output /workspace/out/dk3/moe_dock2_layer3.h200.json
  fi
else log "dk3 SKIPPED: $(left) min to cap"; fi
wait $a2 $a3
if [ "$(left)" -ge 8 ] && grep -q 'c1i c1i_check rc=0.*BACK-HALF-CHECK PASS' /workspace/batch.log; then
  restore; unpack c1ib c1i.tgz
  if check c1ib --overlay; then
    export SUPERINFER_ATTN_BUILD=/workspace/attn-build-c1ib
    run c1ib $(( ($(left) - 2) * 60 )) c1i_4k env PYTHONPATH=/workspace/c1ib python3 superinfer/bench/attn_layer_check.py --context 4096 \
      --candidates vllm,superinfer.kernels.attn_layer.indexer:forward_attn,superinfer.kernels.attn_layer.indexer:forward_back_half,superinfer.kernels.attn_layer.back_half:forward_layer_index \
      --samples 100 --out /workspace/out/c1ib/c1i_4k.json
    if [ "$(left)" -ge 10 ] && grep -q 'c1ib c1i_4k rc=0' /workspace/batch.log; then
      run c1ib $(( ($(left) - 2) * 60 )) c1i_300k env PYTHONPATH=/workspace/c1ib python3 superinfer/bench/attn_layer_check.py --context 308930 --layers 20,24,28 \
        --candidates vllm,superinfer.kernels.attn_layer.indexer:forward_attn,superinfer.kernels.attn_layer.back_half:forward_layer_index \
        --samples 100 --out /workspace/out/c1ib/c1i_300k.json
    else log "c1i_300k SKIPPED: $(left) min to cap"; fi
  fi
else log "c1ib SKIPPED: $(left) min to cap or 11a not PASS"; fi
restore
log "BATCH DONE ($(left) min to cap)"
