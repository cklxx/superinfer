#!/usr/bin/env bash
# Shared defaults for bootstrap, native build and node preflight. Source this file.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PY="${PY:-$REPO/.venv/bin/python}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"
export MIRAGE_SRC="${MIRAGE_SRC:-$HOME/projects/mirage-mpk}"
# Some rented-node /data mounts cannot hold nvcc's temporary output. Keep
# compiler scratch on the node's local /tmp, including inherited /data values.
case "${TMPDIR:-/tmp}" in
  /data|/data/*) export TMPDIR=/tmp ;;
  *) export TMPDIR="${TMPDIR:-/tmp}" ;;
esac
export PATH="$CUDA_HOME/bin:$PATH:$HOME/.local/bin:$HOME/.cargo/bin"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Test the installed core's behavior; optimized ELF string layout is not an API.
packed_codegen_check() {
  (cd "$REPO" && MIRAGE_BACKEND_USE_CUDA=1 "$PY" - "$@" < "$REPO/scripts/check-mirage-packed.py")
}
