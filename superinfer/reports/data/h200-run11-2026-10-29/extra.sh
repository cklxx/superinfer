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
until grep -q 'BATCH DONE' /workspace/batch.log; do sleep 10; done
log "EXTRA START ($(left) min to cap)"
if [ "$(left)" -ge 6 ]; then
  unpack ds stream.tgz
  ( export CUDA_VISIBLE_DEVICES=0 SITE_PACKAGES=/workspace/sp-ds; private ds && check ds --overlay || exit 1
    export PYTHONPATH=/workspace/sp-ds:superinfer/kernels/moe_gemm:superinfer/bench TORCH_EXTENSIONS_DIR=/workspace/tmp/ext-ds
    run ds 240 s1 python3 superinfer/bench/moe_gemm_bench.py --ours moe_gemm:make_ours_stream --out /workspace/out/ds/stream_minb2.h200.json
    [ "$(left)" -ge 4 ] && run ds 150 s2 env SI_MOE_DIAG=SI_STAMPS python3 si_gemm_stamps.py 36:21
    [ "$(left)" -ge 4 ] && run ds 150 s3 env SI_MOE_DIAG=SI_STAMPS,SI_NOCOMPUTE python3 si_gemm_stamps.py 36:21
    [ "$(left)" -ge 5 ] && run ds 240 s4 env SI_MOE_MINB=1 python3 superinfer/bench/moe_gemm_bench.py --ours moe_gemm:make_ours_stream --out /workspace/out/ds/stream_minb1.h200.json
    true )
else log "ds SKIPPED: $(left) min to cap"; fi
log "EXTRA DONE ($(left) min to cap)"
