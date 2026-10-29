set -u
# extra5.sh: si-spec timeline job (b03015bd3, post-forward graph off vs on under nsys) after EXTRA4
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1
SP=/usr/local/lib/python3.12/dist-packages
CAP_END=${CAP_END:?epoch when the instance is destroyed}
log() { echo "$(date +%T) $*"; }
left() { echo $(( (CAP_END - $(date +%s)) / 60 )); }
restore() { rm -rf $SP/vllm && cp -a /workspace/vllm-orig $SP/vllm; }
until grep -q 'EXTRA4 DONE' /workspace/batch.log; do sleep 15; done
log "EXTRA5 START ($(left) min to cap)"
if [ "$(left)" -ge 36 ]; then
  restore; rm -rf /workspace/tl; mkdir -p /workspace/tl /workspace/out/tl; tar xzf /root/b10/tl.tgz -C /workspace/tl
  (cd /workspace/tl && timeout --kill-after=30s $(( ($(left) - 3) * 60 )) bash superinfer/spec_graph/h200_tp4_timeline.sh /workspace/out/tl/res) > /workspace/out/tl/timeline.log 2>&1
  log "tl timeline rc=$? $(tail -2 /workspace/out/tl/timeline.log | tr '\n' ' ' | cut -c1-250)"
else log "tl SKIPPED: $(left) min to cap"; fi
restore
log "EXTRA5 DONE ($(left) min to cap)"
