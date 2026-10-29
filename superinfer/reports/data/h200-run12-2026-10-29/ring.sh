set -u
CAP=1793300336
until grep -q 'BATCH DONE' /workspace/batch.log; do sleep 15; done
[ $(( CAP - $(date +%s) )) -ge 720 ] || { echo "$(date +%T) ring SKIPPED: $(( (CAP - $(date +%s)) / 60 )) min to destroy"; exit 0; }
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1 CUDA_VISIBLE_DEVICES=2 SITE_PACKAGES=/workspace/sp-ring
rm -rf /workspace/ring /workspace/sp-ring; mkdir -p /workspace/ring /workspace/out/ring /workspace/sp-ring /workspace/tmp
tar xzf /root/b12/ring.tgz -C /workspace/ring
cp -a /workspace/vllm-orig /workspace/sp-ring/vllm; cp -a /workspace/vllm-dist-orig /workspace/sp-ring/vllm-0.32.0.dist-info
cd /workspace/ring
bash superinfer/align/node_check.sh --overlay > /workspace/out/ring/node_check.log 2>&1
grep -q '^ALIGN-NODE PASS' /workspace/out/ring/node_check.log || { echo "ring ALIGN FAIL"; exit 1; }
export PYTHONPATH=/workspace/sp-ring:superinfer/kernels/moe_gemm:superinfer/bench TORCH_EXTENSIONS_DIR=/workspace/tmp/ext-ring
B="python3 superinfer/bench/moe_gemm_bench.py --ours"
SI_MOE_STAGES=5 SI_MOE_STAGES2=5 SI_MOE_MINB=3 timeout 240 $B moe_gemm:make_ours_stream --out /workspace/out/ring/ring_a.h200.json > /workspace/out/ring/r1.log 2>&1; echo "$(date +%T) r1 rc=$?"
timeout 180 $B moe_gemm:make_ours --out /workspace/out/ring/v1.h200.json > /workspace/out/ring/r2.log 2>&1; echo "$(date +%T) r2 rc=$?"
SI_MOE_STAGES=8 SI_MOE_STAGES2=7 SI_MOE_MINB=2 timeout 240 $B moe_gemm:make_ours_stream --out /workspace/out/ring/ring_b.h200.json > /workspace/out/ring/r3.log 2>&1; echo "$(date +%T) r3 rc=$?"
SI_MOE_STAGES=5 SI_MOE_STAGES2=5 SI_MOE_MINB=3 SI_MOE_DIAG=SI_STAMPS timeout 150 python3 superinfer/kernels/moe_gemm/stream_stamps.py 36:21 > /workspace/out/ring/r4.log 2>&1; echo "$(date +%T) r4 rc=$?"
SI_MOE_STAGES=5 SI_MOE_STAGES2=5 SI_MOE_MINB=3 SI_MOE_DIAG=SI_STAMPS,SI_NOCOMPUTE timeout 150 python3 superinfer/kernels/moe_gemm/stream_stamps.py 36:21 > /workspace/out/ring/r5.log 2>&1; echo "$(date +%T) r5 rc=$?"
echo "$(date +%T) RING DONE"
