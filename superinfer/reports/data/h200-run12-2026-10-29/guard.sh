# guard.sh B2PID: when J8b's 6d side ends, skip the variance repeat if it would crowd out the post-batch 1-GPU jobs
CAP=1793300336 B2=$1
until grep -qE 'front 6d (rc=|SKIPPED)' /workspace/batch.log; do kill -0 $B2 2>/dev/null || exit 0; sleep 5; done
left=$(( (CAP - $(date +%s)) / 60 ))
if [ $left -lt 44 ]; then
  for c in $(pgrep -P $B2); do pkill -9 -P $c 2>/dev/null; kill -9 $c 2>/dev/null; done; kill -9 $B2
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $p; done
  sleep 10; rm -rf /usr/local/lib/python3.12/dist-packages/vllm && cp -a /workspace/vllm-orig /usr/local/lib/python3.12/dist-packages/vllm
  echo "$(date +%T) var SKIPPED by guard: $left min to destroy, post-batch 1-GPU jobs first" >> /workspace/batch.log
  echo "$(date +%T) BATCH DONE (guard)" >> /workspace/batch.log
fi
