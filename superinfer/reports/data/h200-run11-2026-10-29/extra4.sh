set -u
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1
SP=/usr/local/lib/python3.12/dist-packages
SNAP=/workspace/hf/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6
CAP_END=${CAP_END:?epoch when the instance is destroyed}
mkdir -p /workspace/out /workspace/tmp
log() { echo "$(date +%T) $*"; }
left() { echo $(( (CAP_END - $(date +%s)) / 60 )); }
[ -d /workspace/vllm-orig ] || cp -a $SP/vllm /workspace/vllm-orig
[ -d /workspace/vllm-dist-orig ] || cp -a $SP/vllm-0.32.0.dist-info /workspace/vllm-dist-orig
restore() { rm -rf $SP/vllm && cp -a /workspace/vllm-orig $SP/vllm; }
unpack() { rm -rf /workspace/$1; mkdir -p /workspace/$1 /workspace/out/$1; tar xzf /root/b11/$2 -C /workspace/$1; }
private() {  # private JOB: pristine vllm copy for JOB, used through PYTHONPATH
  rm -rf /workspace/sp-$1; mkdir -p /workspace/sp-$1
  cp -a /workspace/vllm-orig /workspace/sp-$1/vllm; cp -a /workspace/vllm-dist-orig /workspace/sp-$1/vllm-0.32.0.dist-info
}
check() {  # check JOB [--overlay], with the caller's SITE_PACKAGES
  local j=$1; shift
  (cd /workspace/$j && bash superinfer/align/node_check.sh "$@") > /workspace/out/$j/node_check.log 2>&1
  grep -q '^ALIGN-NODE PASS' /workspace/out/$j/node_check.log || { log "$j ALIGN FAIL"; tail -2 /workspace/out/$j/node_check.log; return 1; }
}
run() {  # run JOB SECONDS NAME CMD...: from /workspace/JOB, rc + key lines logged
  local j=$1 s=$2 n=$3; shift 3
  (cd /workspace/$j && timeout --kill-after=20s "$s" "$@") > /workspace/out/$j/$n.log 2>&1; local rc=$?
  log "$j $n rc=$rc $(grep -ahE 'PASS|FAIL|^MEASURED|OUTPUT_COMPARE' /workspace/out/$j/$n.log | grep -v FAIL_EXPECTED | sed -E 's/ \| humming spread.*//' | tail -5 | tr '\n' ';' | cut -c1-500)"
}
until grep -q 'e2e agentx rc=\|e2e SKIPPED\|e2e server died\|EXTRA2 DONE' /workspace/batch.log; do sleep 10; done
while pgrep -f 'vllm serve' > /dev/null; do sleep 5; done
log "EXTRA4 START ($(left) min to cap)"
if [ "$(left)" -ge 8 ]; then
  unpack i1 i1.tgz
  ( export CUDA_VISIBLE_DEVICES=2 SITE_PACKAGES=/workspace/sp-i1 SUPERINFER_ATTN_BUILD=/workspace/attn-build-i1; private i1 && check i1 --overlay || exit 1
    export PYTHONPATH=/workspace/sp-i1:/workspace/i1
    run i1 $(( ($(left) - 2) * 60 < 1200 ? ($(left) - 2) * 60 : 1200 )) i1_check python3 superinfer/kernels/attn_layer/check_back_half.py --front --flashmla --variants 1,2,4,5 --timeline 30 --flush memset,none )
else log "i1 SKIPPED: $(left) min to cap"; fi
log "EXTRA4 DONE ($(left) min to cap)"
