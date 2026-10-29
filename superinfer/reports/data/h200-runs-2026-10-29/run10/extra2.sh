set -u
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1
SP=/usr/local/lib/python3.12/dist-packages
MODEL=deepseek-ai/DeepSeek-V4.1-Flash
CAP_END=${CAP_END:?epoch when the instance is destroyed}
mkdir -p /workspace/out /workspace/tmp
log() { echo "$(date +%T) $*"; }
left() { echo $(( (CAP_END - $(date +%s)) / 60 )); }
restore() { rm -rf $SP/vllm && cp -a /workspace/vllm-orig $SP/vllm; }
unpack() { rm -rf /workspace/$1; mkdir -p /workspace/$1 /workspace/out/$1; tar xzf /root/b10/$2 -C /workspace/$1; }
check() {  # check JOB [--overlay]: node_check in /workspace/JOB against $SITE_PACKAGES (default: system)
  local j=$1; shift
  (cd /workspace/$j && bash superinfer/align/node_check.sh "$@") > /workspace/out/$j/node_check.log 2>&1
  grep -q '^ALIGN-NODE PASS' /workspace/out/$j/node_check.log || { log "$j ALIGN FAIL"; tail -2 /workspace/out/$j/node_check.log; return 1; }
}
private() {  # private JOB: a pristine copy of the image's vllm for JOB, used through PYTHONPATH
  rm -rf /workspace/sp-$1; mkdir -p /workspace/sp-$1
  cp -a /workspace/vllm-orig /workspace/sp-$1/vllm; cp -a /workspace/vllm-dist-orig /workspace/sp-$1/vllm-0.32.0.dist-info
}
run() {  # run JOB SECONDS NAME CMD...: from /workspace/JOB, rc logged
  local j=$1 s=$2 n=$3; shift 3
  (cd /workspace/$j && timeout --kill-after=20s "$s" "$@") > /workspace/out/$j/$n.log 2>&1; local rc=$?
  log "$j $n rc=$rc $(grep -ahE 'PASS|FAIL|DONE|CHECKPOINT|STEP-DELTA|MEASURED_LAMPORT' /workspace/out/$j/$n.log | tail -3 | tr '\n' ' ' | cut -c1-300)"
}
until grep -q 'EXTRA DONE' /workspace/batch.log; do sleep 15; done
log "EXTRA2 START ($(left) min to cap)"
if [ "$(left)" -ge 7 ]; then
  restore; unpack r1 r1.tgz
  run r1 300 router env MODEL=/workspace/hf/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6 \
    bash /workspace/r1/superinfer/bench/run_peer_physical.sh /workspace/out/r1/results router
else log "r1 SKIPPED: $(left) min to cap"; fi
restore
log "EXTRA2 DONE ($(left) min to cap)"
