set -u
CAP=1793300336
lft() { echo $(( CAP - $(date +%s) - 60 )); }
until grep -q 'BATCH DONE' /workspace/batch.log; do sleep 15; done
[ $(lft) -ge 540 ] || { echo "$(date +%T) topk SKIPPED"; exit 0; }
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1 CUDA_VISIBLE_DEVICES=3 SITE_PACKAGES=/workspace/sp-topk SUPERINFER_ATTN_BUILD=/workspace/attn-build-topk
rm -rf /workspace/topk /workspace/sp-topk; mkdir -p /workspace/topk /workspace/out/topk /workspace/sp-topk /workspace/tmp
tar xzf /root/b12/topk.tgz -C /workspace/topk
cp -a /workspace/vllm-orig /workspace/sp-topk/vllm; cp -a /workspace/vllm-dist-orig /workspace/sp-topk/vllm-0.32.0.dist-info
cd /workspace/topk
bash superinfer/align/node_check.sh --overlay > /workspace/out/topk/node_check.log 2>&1
grep -q '^ALIGN-NODE PASS' /workspace/out/topk/node_check.log || { echo "topk ALIGN FAIL"; exit 1; }
export PYTHONPATH=/workspace/sp-topk:/workspace/topk
L=/workspace/out/topk/topk_check.log
t() { local s=$(lft); [ $s -gt $1 ] && echo $1 || echo $s; }
timeout $(t 900) python3 superinfer/kernels/attn_layer/check_topk.py --time > $L 2>&1; echo "$(date +%T) topk rc=$?"
timeout $(t 900) python3 superinfer/kernels/attn_layer/check_indexer.py >> $L 2>&1; echo "$(date +%T) ix rc=$?"
timeout $(t 1200) python3 superinfer/kernels/attn_layer/check_back_half.py --front --index >> $L 2>&1; echo "$(date +%T) bh rc=$?"
echo "$(date +%T) TOPK DONE"
