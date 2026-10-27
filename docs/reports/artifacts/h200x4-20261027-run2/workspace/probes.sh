#!/usr/bin/env bash
# node: name the illegal memory access (si-world4's probes); rung a showed it without NVSHMEM and without hc
cd /workspace/superinfer || exit 1
source scripts/node-env.sh
export TMPDIR=/workspace/tmp CUDA_HOME=/usr/local/cuda MODEL_DIR=/workspace OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export W4A8_DROP_ENGRAM=1 W4A8_LOCAL_DIR=/workspace/DeepSeek-V4.1-Flash-1017 W4A8_EIGHT_MODEL_ROOT=/workspace/rank-cache/1bae0e1088993b9b82de08f59de5be5a34e42170 MPK_WATCHDOG_S=1 PYTHONUNBUFFERED=1
probe() {  # probe NAME PROMPT OUT [ENV=V ...]
  local D=/workspace/iam/$1 P=$2 O=$3; shift 3; rm -rf $D; mkdir -p $D
  echo "PROBE $(basename $D) start $(date +%T): prompt $P out $O $*"
  env "$@" W4A8_EIGHT_LOGS=$D timeout 20m .venv/bin/python -m superinfer.mpk.adapters.mirage.single_card bench --layout 4 --model /workspace/rank-cache/1bae0e1088993b9b82de08f59de5be5a34e42170/rank-0 --report $D/report.jsonl --prompt $P --out $O --warmup 0 --reps 1 > $D/console.txt 2>&1
  echo "== $D rc $? $(date +%T): $(tail -1 $D/console.txt | cut -c1-250)"
  grep -ah -m3 -E 'illegal|WATCHDOG|MPK-STEP|failed on PE' $D/rank-*.stdout 2>/dev/null | cut -c1-250
}
REAL=$(command -v mpirun); mkdir -p /workspace/san/bin
printf '#!/bin/bash\n# called as: mpirun -n N <python> -m ...\nn=$2; shift 2\nexec %s -n "$n" /usr/local/cuda/bin/compute-sanitizer --tool memcheck --print-limit 10 --log-file /workspace/san/rank-%%q{OMPI_COMM_WORLD_RANK}.log "$@"\n' "$REAL" > /workspace/san/bin/mpirun; chmod +x /workspace/san/bin/mpirun
probe A-L1-local-p16 16 4 W4A8_DIAG_LAYERS=1 W4A8_DIAG_LOCAL_ALLREDUCE=1 W4A8_DIAG_HC=0
PATH=/workspace/san/bin:$PATH probe B-san-L1-local-p16 16 4 W4A8_DIAG_LAYERS=1 W4A8_DIAG_LOCAL_ALLREDUCE=1 W4A8_DIAG_HC=0
echo "SAN rank-0:"; grep -a -m12 -E 'Invalid|out of bounds|at .*\+0x|ERROR SUMMARY|Address' /workspace/san/rank-0.log | cut -c1-250
grep -a 'ERROR SUMMARY' /workspace/san/rank-*.log
probe C-L1-local-p2048 2048 4 W4A8_DIAG_LAYERS=1 W4A8_DIAG_LOCAL_ALLREDUCE=1 W4A8_DIAG_HC=0
echo "PROBES done $(date +%T)"
