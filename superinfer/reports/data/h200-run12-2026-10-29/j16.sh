set -u
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1 CUDA_VISIBLE_DEVICES=1
export SITE_PACKAGES=/workspace/sp-j16 SUPERINFER_ATTN_BUILD=/workspace/attn-build-j16
log() { echo "$(date +%T) $*"; }
rm -rf /workspace/j16 /workspace/sp-j16; mkdir -p /workspace/j16 /workspace/out/j16 /workspace/sp-j16
tar xzf /root/b12/sub.tgz -C /workspace/j16
cp -a /workspace/vllm-orig /workspace/sp-j16/vllm; cp -a /workspace/vllm-dist-orig /workspace/sp-j16/vllm-0.32.0.dist-info
cd /workspace/j16
bash superinfer/align/node_check.sh --overlay > /workspace/out/j16/node_check.log 2>&1
grep -q '^ALIGN-NODE PASS' /workspace/out/j16/node_check.log || { log "j16 ALIGN FAIL"; exit 1; }
export PYTHONPATH=/workspace/sp-j16:/workspace/j16
timeout --kill-after=20s 900 python3 superinfer/kernels/attn_layer/check_back_half.py --front --variants 16 --timeline 30 --flush memset,none > /workspace/out/j16/sub_check.log 2>&1
log "j16 sub_check rc=$? $(grep -aE 'variants|PASS|FAIL' /workspace/out/j16/sub_check.log | tail -4 | tr '\n' ';' | cut -c1-400)"
