set -u
# extra7.sh: after EXTRA6, side by side: si-attn 9a (check_indexer, GPU 0, private vllm copy via PYTHONPATH) and
# si-moe X1 (mhc_check via run_peer_physical.sh mhc, GPU 1, system site-packages), if >= 11 min to the cap
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1
SP=/usr/local/lib/python3.12/dist-packages
CAP_END=${CAP_END:?epoch when the instance is destroyed}
log() { echo "$(date +%T) $*"; }
left() { echo $(( (CAP_END - $(date +%s)) / 60 )); }
restore() { rm -rf $SP/vllm && cp -a /workspace/vllm-orig $SP/vllm; }
until grep -q 'EXTRA6 DONE' /workspace/batch.log; do sleep 15; done
log "EXTRA7 START ($(left) min to cap)"
if [ "$(left)" -ge 11 ]; then
  restore
  rm -rf /workspace/ix /workspace/sp-ix /workspace/x1; mkdir -p /workspace/ix /workspace/out/ix /workspace/x1 /workspace/sp-ix
  tar xzf /root/b10/ix.tgz -C /workspace/ix; tar xzf /root/b10/x1.tgz -C /workspace/x1
  cp -a /workspace/vllm-orig /workspace/sp-ix/vllm; cp -a /workspace/vllm-dist-orig /workspace/sp-ix/vllm-0.32.0.dist-info
  ( cd /workspace/ix && export SITE_PACKAGES=/workspace/sp-ix PYTHONPATH=/workspace/sp-ix SUPERINFER_ATTN_BUILD=/workspace/attn-build-ix CUDA_VISIBLE_DEVICES=0
    bash superinfer/align/node_check.sh --overlay > /workspace/out/ix/node_check.log 2>&1 && grep -q '^ALIGN-NODE PASS' /workspace/out/ix/node_check.log \
      || { log "ix ALIGN FAIL"; exit 1; }
    timeout --kill-after=20s 540 python3 superinfer/kernels/attn_layer/check_indexer.py > /workspace/out/ix/ix_check.log 2>&1
    log "ix 9a rc=$? $(tail -1 /workspace/out/ix/ix_check.log | cut -c1-200)" ) &
  a=$!
  ( cd /workspace/x1 && export CUDA_VISIBLE_DEVICES=1
    timeout --kill-after=20s 590 bash superinfer/bench/run_peer_physical.sh /workspace/out/x1 mhc > /workspace/x1.log 2>&1
    log "x1 mhc rc=$? $(grep -aE 'MHC_CHECK_PASS|FAIL|MEASURED_MHC_US|LOCAL_STANDIN' /workspace/x1.log | grep -v FAIL_EXPECTED | tail -4 | tr '\n' ' ' | cut -c1-300)" ) &
  b=$!
  wait $a $b
else log "ix/x1 SKIPPED: $(left) min to cap"; fi
restore
log "EXTRA7 DONE ($(left) min to cap)"
