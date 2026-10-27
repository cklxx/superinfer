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
san() {  # san NAME: print the sanitizer verdict per rank, then clear the logs
  for f in /workspace/san/rank-*.log; do echo "SAN $1 $(basename $f): $(grep -a 'ERROR SUMMARY' $f)"; done
  grep -a -m6 -h -E 'Invalid|at .*\+0x| is out of bounds|nearest allocation' /workspace/san/rank-*.log | sort | uniq -c | cut -c1-250
  mkdir -p /workspace/san/$1 && mv /workspace/san/rank-*.log /workspace/san/$1/ 2>/dev/null
}
# node-local fix of the diagnostic: mpi_rank = shard.rank under W4A8_DIAG_LOCAL_ALLREDUCE (was 0 -> every rank on GPU 0)
PATH=/workspace/san/bin:$PATH probe P1-san-L1-local-p16 16 4 W4A8_DIAG_LAYERS=1 W4A8_DIAG_LOCAL_ALLREDUCE=1 W4A8_DIAG_HC=0; san P1
probe P2-L1-local-p16 16 4 W4A8_DIAG_LAYERS=1 W4A8_DIAG_LOCAL_ALLREDUCE=1 W4A8_DIAG_HC=0
PATH=/workspace/san/bin:$PATH probe P3-san-L1-nvshmem-p16 16 4 W4A8_DIAG_LAYERS=1 W4A8_DIAG_HC=0 NVSHMEM_DISABLE_CUDA_VMM=1; san P3
probe P4-L1-nvshmem-p16 16 4 W4A8_DIAG_LAYERS=1 W4A8_DIAG_HC=0
echo "PROBES2 done $(date +%T)"
