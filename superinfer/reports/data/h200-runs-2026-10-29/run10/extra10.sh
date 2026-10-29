set -u
# extra10.sh: si-gemm #460 dock 11184a048 on the last minutes of the cap: D1 bench (GPU 0) + D2 check_dock (GPU 1)
# side by side on a private vllm copy, then D3 moe_layer_check on 4 GPUs (system site-packages) if >= 9 min remain
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1
SP=/usr/local/lib/python3.12/dist-packages
SNAP=/workspace/hf/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6
CAP_END=${CAP_END:?epoch when the instance is destroyed}
log() { echo "$(date +%T) $*"; }
left() { echo $(( (CAP_END - $(date +%s)) / 60 )); }
restore() { rm -rf $SP/vllm && cp -a /workspace/vllm-orig $SP/vllm; }
log "EXTRA10 START ($(left) min to cap)"
restore; rm -rf /workspace/dk /workspace/sp-dk; mkdir -p /workspace/dk /workspace/out/dk /workspace/sp-dk; tar xzf /root/b10/dock.tgz -C /workspace/dk
cp -a /workspace/vllm-orig /workspace/sp-dk/vllm; cp -a /workspace/vllm-dist-orig /workspace/sp-dk/vllm-0.32.0.dist-info
cd /workspace/dk
O=/workspace/out/dk
if SITE_PACKAGES=/workspace/sp-dk bash superinfer/align/node_check.sh --overlay > $O/node_check_private.log 2>&1 && grep -q '^ALIGN-NODE PASS' $O/node_check_private.log; then
  ( export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/workspace/sp-dk:superinfer/kernels/moe_gemm:superinfer/bench TORCH_EXTENSIONS_DIR=/workspace/tmp/dk-ext0
    timeout --kill-after=20s 420 python3 superinfer/bench/moe_gemm_bench.py --ours moe_gemm:make_ours --out $O/ours_inplace.h200.json > $O/ours_inplace.h200.log 2>&1
    log "dk D1 rc=$? $(grep -a '^MEASURED' $O/ours_inplace.h200.log | sed -E 's/ \| humming spread.*//' | tr '\n' ';' | cut -c1-400)" ) &
  a=$!
  ( export CUDA_VISIBLE_DEVICES=1 SUPERINFER_MOE_GEMM=1 PYTHONPATH=/workspace/sp-dk:/workspace/dk TORCH_EXTENSIONS_DIR=/workspace/tmp/dk-ext1
    timeout --kill-after=20s 420 python3 superinfer/kernels/moe_gemm/check_dock.py > $O/check_dock.h200.log 2>&1
    log "dk D2 rc=$? $(grep -aE 'PASS|FAIL' $O/check_dock.h200.log | tail -2 | tr '\n' ' ' | cut -c1-200)" ) &
  b=$!
  wait $a $b
else log "dk private ALIGN FAIL"; fi
if [ "$(left)" -ge 9 ] && grep -q 'D2 rc=0' /workspace/batch.log; then
  if bash superinfer/align/node_check.sh --overlay > $O/node_check.log 2>&1 && grep -q '^ALIGN-NODE PASS' $O/node_check.log; then
    ( export PYTHONPATH=/workspace/dk
      timeout --kill-after=20s $(( ($(left) - 1) * 60 )) python3 -m torch.distributed.run --standalone --nproc-per-node=4 superinfer/bench/moe_layer_check.py \
        --model $SNAP --layer 3 --rows 1 2 3 4 5 6 8 12 --candidate superinfer.kernels.moe_gemm.dock:layer_check_candidate \
        --atol 0 --rtol 1e-2 --output $O/moe_dock_layer3.h200.json > $O/moe_dock_layer3.h200.log 2>&1
      log "dk D3 rc=$? $(grep -aE 'PASS|FAIL|MEASURED' $O/moe_dock_layer3.h200.log | tail -3 | tr '\n' ' ' | cut -c1-300)" )
  else log "dk ALIGN FAIL"; fi
else log "dk D3 SKIPPED: $(left) min to cap or D2 not rc=0"; fi
restore
log "EXTRA10 DONE ($(left) min to cap)"
