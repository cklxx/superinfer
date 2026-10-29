#!/usr/bin/env bash
# run-dense.sh: after run-node.sh finishes, si-gemm's dense W8A16 baseline (wq_b, wo_b).
set -u
export TMPDIR=/workspace/tmp HF_HOME=/workspace/hf PYTHONSAFEPATH=1
O=/workspace/out
until grep -q RUN-NODE-DONE /workspace/run.log || ! pgrep -f run-node.sh > /dev/null; do sleep 10; done
mkdir -p /workspace/dense && tar xzf /root/si-gemm-dense.tgz -C /workspace/dense && cd /workspace/dense
bash superinfer/align/node_check.sh --overlay > $O/dense_node_check.log 2>&1; tail -1 $O/dense_node_check.log
grep -q 'ALIGN-NODE PASS' $O/dense_node_check.log || { echo DENSE-ALIGN-FAIL; exit 1; }
for s in wq_b wo_b; do timeout 600 python3 superinfer/bench/dense_gemm_bench.py --shape $s --out $O/dense_$s.h200.json 2>&1 \
  | grep -v USDT > $O/dense_$s.h200.log; echo "dense $s rc=${PIPESTATUS[0]}"; done
echo RUN-DENSE-DONE
