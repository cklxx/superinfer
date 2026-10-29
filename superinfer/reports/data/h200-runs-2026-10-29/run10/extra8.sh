set -u
# extra8.sh: si-spec T2 (#465 on #458, 67f52cee3): flag-on TP4 serve with the KV-less A/B, if >= 24 min to the cap
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1
SP=/usr/local/lib/python3.12/dist-packages
CAP_END=${CAP_END:?epoch when the instance is destroyed}
log() { echo "$(date +%T) $*"; }
left() { echo $(( (CAP_END - $(date +%s)) / 60 )); }
restore() { rm -rf $SP/vllm && cp -a /workspace/vllm-orig $SP/vllm; }
log "EXTRA8 START ($(left) min to cap)"
if [ "$(left)" -ge 24 ]; then
  restore; rm -rf /workspace/t2; mkdir -p /workspace/t2 /workspace/out/t2; tar xzf /root/b10/t2.tgz -C /workspace/t2
  (cd /workspace/t2 && timeout --kill-after=30s $(( ($(left) - 2) * 60 )) env SKIP_OFF=1 bash superinfer/spec_graph/h200_tp4_serve.sh /workspace/out/t2/res 900) > /workspace/out/t2/serve.log 2>&1
  log "t2 serve rc=$? $(grep -aE 'STATE|RESULT|TPUT' /workspace/out/t2/serve.log | tail -3 | tr '\n' ' ' | cut -c1-300)"
else log "t2 SKIPPED: $(left) min to cap"; fi
restore
log "EXTRA8 DONE ($(left) min to cap)"
