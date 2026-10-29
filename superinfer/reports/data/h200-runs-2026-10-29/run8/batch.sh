#!/usr/bin/env bash
# batch.sh: 4xH200 batch run8 (2026-10-29). Each job runs from its own pack_overlay tarball in /workspace/jN, after
# restoring the image's vllm package and passing node_check. Phase A needs no weights and runs during the download.
# Results land in /workspace/out/<job>/; one line per job outcome in /workspace/batch.log.
set -u
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1
SP=/usr/local/lib/python3.12/dist-packages
MODEL=/workspace/hf/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6
mkdir -p /workspace/out /workspace/tmp
log() { echo "$(date +%T) $*"; }
[ -d /workspace/vllm-orig ] || cp -a $SP/vllm /workspace/vllm-orig
restore() { rm -rf $SP/vllm && cp -a /workspace/vllm-orig $SP/vllm; }
prep() {  # prep JOB TGZ [--overlay]: fresh dir, restored image, node_check
  local j=$1 t=$2; shift 2
  restore; rm -rf /workspace/$j; mkdir -p /workspace/$j /workspace/out/$j; tar xzf /root/$t -C /workspace/$j; cd /workspace/$j
  bash superinfer/align/node_check.sh "$@" > /workspace/out/$j/node_check.log 2>&1
  grep -q '^ALIGN-NODE PASS' /workspace/out/$j/node_check.log || { log "$j ALIGN FAIL"; tail -3 /workspace/out/$j/node_check.log; return 1; }
}
run() {  # run JOB SECONDS NAME CMD...: timed step, rc logged
  local j=$1 s=$2 n=$3; shift 3
  timeout --kill-after=20s "$s" "$@" > /workspace/out/$j/$n.log 2>&1; local rc=$?
  log "$j $n rc=$rc $(grep -hE 'PASS|FAIL' /workspace/out/$j/$n.log | tail -2 | tr '\n' ' ' | cut -c1-200)"
}
nvidia-smi topo -m > /workspace/out/topo.txt 2>&1
log "BATCH START"

# --- phase A: no weights
if prep j1b j1b-peer.tgz --overlay; then
  run j1b 300 peer bash /workspace/j1b/superinfer/bench/run_peer_physical.sh /workspace/out/j1b/results
fi
if prep j5b j5b-tl.tgz --overlay; then
  run j5b 900 bh_timeline env CUDA_VISIBLE_DEVICES=0 python3 superinfer/kernels/attn_layer/check_back_half.py --repeat 1 --timeline 50
fi

# --- phase B: real weights
log "waiting for weights"
until grep -q '^DL-RC=' /workspace/dl.log 2>/dev/null; do sleep 15; done
grep -q '^DL-RC=0' /workspace/dl.log || { log "WEIGHTS FAIL"; tail -5 /workspace/dl.log; log "BATCH DONE"; exit 1; }
log "weights done: $(du -sh /workspace/hf | cut -f1)"

if prep j1 j1-main.tgz; then
  run j1 900 moe python3 -I -m torch.distributed.run --standalone --nproc-per-node=4 superinfer/bench/moe_layer_check.py \
    --model $MODEL --layer 3 --rows 1 6 48 --iterations 5 --warmup 3 --reference-only --output /workspace/out/j1/reference-noise-smoke.json
fi
if prep j5 j5-440.tgz --overlay; then
  run j5 1800 bh_4k python3 superinfer/bench/attn_layer_check.py --context 4096 \
    --candidates vllm,superinfer.kernels.attn_layer.back_half:forward --samples 100 --out /workspace/out/j5/bh_4k.json
fi
if prep j2 j2-435.tgz --overlay; then
  run j2 1200 4k_off python3 superinfer/bench/attn_layer_check.py --context 4096 --candidates vllm,mutants --out /workspace/out/j2/4k_off.json
  run j2 1200 4k_on env SUPERINFER_SHARE_MLA_PLAN=1 python3 superinfer/bench/attn_layer_check.py --context 4096 --candidates vllm,mutants --out /workspace/out/j2/4k_on.json
fi
if prep j5 j5-440.tgz --overlay; then
  run j5 2400 bh_300k python3 superinfer/bench/attn_layer_check.py --context 308930 --layers 0,2,3,20,21,24 \
    --candidates vllm,superinfer.kernels.attn_layer.back_half:forward --samples 100 --out /workspace/out/j5/bh_300k.json
fi
if prep j2 j2-435.tgz --overlay; then
  run j2 1800 300k python3 superinfer/bench/attn_layer_check.py --context 308930 --layers 0,2,3,20,21,24 --out /workspace/out/j2/300k.json
fi
restore
log "BATCH DONE"
