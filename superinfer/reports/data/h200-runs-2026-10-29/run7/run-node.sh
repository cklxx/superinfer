#!/usr/bin/env bash
# run-node.sh: si-gemm D3 bench (4 variants), then si-attn back-half 1-GPU check. Logs in /workspace/out.
set -u
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1
mkdir -p /workspace/out /workspace/tmp
O=/workspace/out
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,memory.total --format=csv > $O/gpu.txt 2>&1
cd /workspace/gemm
bash superinfer/align/node_check.sh > $O/gemm_node_check.log 2>&1; tail -1 $O/gemm_node_check.log
grep -q 'ALIGN-NODE PASS' $O/gemm_node_check.log || { echo GEMM-ALIGN-FAIL; exit 1; }
export PYTHONPATH=superinfer/kernels/moe_gemm TORCH_EXTENSIONS_DIR=/workspace/tmp/si-moe-ext MAX_JOBS=8
for v in "1280 2 2 2 1" "1280 2 2 2 0" "640 1 3 3 1" "640 2 3 2 1"; do set -- $v; tag=$1_$2_$3_$4_pdl$5
  SI_MOE_CHUNK13=$1 SI_MOE_TILES2=$2 SI_MOE_W13_MINB=$3 SI_MOE_W2_MINB=$4 SI_MOE_PDL=$5 \
  timeout 900 python3 superinfer/bench/moe_gemm_bench.py --ours moe_gemm:make_ours --out $O/ours_$tag.h200.json 2>&1 \
    | grep -v USDT > $O/ours_$tag.h200.log; echo "gemm $tag rc=${PIPESTATUS[0]}"
done
unset PYTHONPATH TORCH_EXTENSIONS_DIR
cd /workspace/attn
bash superinfer/align/node_check.sh --overlay > $O/attn_node_check.log 2>&1; tail -1 $O/attn_node_check.log
grep -q 'ALIGN-NODE PASS' $O/attn_node_check.log || { echo ATTN-ALIGN-FAIL; exit 1; }
CUDA_VISIBLE_DEVICES=0 timeout 1200 python3 superinfer/kernels/attn_layer/check_back_half.py --humming --flashmla \
  > $O/bh_check.log 2>&1; echo "bh check rc=$?"; tail -3 $O/bh_check.log
echo RUN-NODE-DONE
