#!/usr/bin/env bash
# node: second start; bootstrap already done in the first (launch-e), whose setup looped on its own pgrep pattern
cd /workspace/superinfer || exit 1
export TMPDIR=/workspace/tmp CUDA_HOME=/usr/local/cuda MIRAGE_SRC=/workspace/mirage MODEL_DIR=/workspace
export REL=/workspace/DeepSeek-V4.1-Flash-1017 RANK_CACHE=/workspace/rank-cache
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
# logging only (si-manifest H1): NVSHMEM init, NVLS and team lines; not NVSHMEM_DISABLE_NVLS
export NVSHMEM_DEBUG=INFO NVSHMEM_INFO=1 NVSHMEM_VERSION=1 PYTHONUNBUFFERED=1
mkdir -p $TMPDIR
export NODE_RUN_SETUP='tail -c 120 /workspace/download.log; echo
bash scripts/node-preflight.sh "$REL" || exit 1
if [ -f scripts/nvshmem-selftest.sh ]; then SELFTEST_DIR=/workspace/selftest bash scripts/nvshmem-selftest.sh || echo "SELFTEST did not pass (informational)"; fi
true'
NODE_T0=1793092916 exec bash scripts/node-run.sh four
