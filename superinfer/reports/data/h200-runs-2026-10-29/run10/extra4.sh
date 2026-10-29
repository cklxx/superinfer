set -u
# extra4.sh: si-attn job 8 (step-level nsys, 6b vs 6c flags on d6a46fa59) after EXTRA3, on the extended cap
export TMPDIR=/workspace/tmp
SP=/usr/local/lib/python3.12/dist-packages
CAP_END=${CAP_END:?epoch when the instance is destroyed}
log() { echo "$(date +%T) $*"; }
left() { echo $(( (CAP_END - $(date +%s)) / 60 )); }
restore() { rm -rf $SP/vllm && cp -a /workspace/vllm-orig $SP/vllm; }
run() {  # run JOB SECONDS NAME CMD...: from /workspace/JOB, rc logged
  local j=$1 s=$2 n=$3; shift 3
  (cd /workspace/$j && timeout --kill-after=20s "$s" "$@") > /workspace/out/$j/$n.log 2>&1; local rc=$?
  log "$j $n rc=$rc $(grep -ahE 'PASS|FAIL|DONE|MEASURED_ROUTER' /workspace/out/$j/$n.log | tail -4 | tr '\n' ' ' | cut -c1-400)"
}
NSYS=$(ls /opt/nvidia/nsight-systems*/bin/nsys /usr/local/bin/nsys /usr/bin/nsys 2>/dev/null | head -1)
log "EXTRA4 nsys: ${NSYS:-missing}"
until grep -q 'EXTRA3 DONE' /workspace/batch.log; do sleep 15; done
log "EXTRA4 START ($(left) min to cap)"
restore; rm -rf /workspace/r2; mkdir -p /workspace/r2 /workspace/out/r2; tar xzf /root/b10/r2.tgz -C /workspace/r2
run r2 290 router env MODEL=/workspace/hf/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6 \
  bash /workspace/r2/superinfer/bench/run_peer_physical.sh /workspace/out/r2/results router
restore; rm -rf /workspace/front; mkdir -p /workspace/front; tar xzf /root/b10/front3.tgz -C /workspace/front
cp /root/b10/prof-flag.sh /workspace/prof-flag.sh
for spec in "6b SUPERINFER_ATTN_BACK_HALF=1" "6c SUPERINFER_ATTN_LAYER=1"; do
  set -- $spec
  if [ "$(left)" -ge 40 ]; then
    (cd /workspace && timeout --kill-after=30s $(( ($(left) - 3) * 60 )) bash prof-flag.sh $1 $2 > pf-$1.log 2>&1); rc=$?
    log "j8 $1 rc=$rc $(tail -1 /workspace/pf-$1.log | cut -c1-250)"
  else log "j8 $1 SKIPPED: $(left) min to cap"; fi
done
restore
log "EXTRA4 DONE ($(left) min to cap)"
