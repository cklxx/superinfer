set -u
# extra9.sh: si-moe Y1 (AllReduceMHC on SM90 feasibility, 4 GPUs, no weights) after EXTRA8, if >= 12 min to the cap
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1
SP=/usr/local/lib/python3.12/dist-packages
CAP_END=${CAP_END:?epoch when the instance is destroyed}
log() { echo "$(date +%T) $*"; }
left() { echo $(( (CAP_END - $(date +%s)) / 60 )); }
restore() { rm -rf $SP/vllm && cp -a /workspace/vllm-orig $SP/vllm; }
until grep -q 'EXTRA8 DONE' /workspace/batch.log; do sleep 15; done
log "EXTRA9 START ($(left) min to cap)"
if [ "$(left)" -ge 12 ]; then
  restore; rm -rf /workspace/y1 /workspace/out/y1; mkdir -p /workspace/y1; tar xzf /root/b10/y1.tgz -C /workspace/y1
  (cd /workspace/y1 && timeout --kill-after=20s 590 bash superinfer/bench/run_peer_physical.sh /workspace/out/y1 mhcar) > /workspace/y1.log 2>&1
  log "y1 mhcar rc=$? $(grep -aE 'MULTICAST|ALLREDUCE_MHC_BUILT|MEASURED_MHC_AR_US|_PASS|FAIL' /workspace/y1.log | grep -v FAIL_EXPECTED | tail -5 | tr '\n' ' ' | cut -c1-400)"
else log "y1 SKIPPED: $(left) min to cap"; fi
restore
log "EXTRA9 DONE ($(left) min to cap)"
