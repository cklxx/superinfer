#!/usr/bin/env bash
# Shared defaults for bootstrap, native build and node preflight. Source this file.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PY="${PY:-$REPO/.venv/bin/python}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"
export MIRAGE_SRC="${MIRAGE_SRC:-$HOME/projects/mirage-mpk}"
export TMPDIR="${TMPDIR:-/data/tmp}"
export PATH="$CUDA_HOME/bin:$PATH:$HOME/.local/bin:$HOME/.cargo/bin"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# These are codegen string literals in the host extension, not device ELF symbols.
PACKED_CODEGEN_SYMBOLS=(v41_linear_packed_hopper_impl v41_moe_packed_hopper_impl)
packed_missing_symbols() {
  local symbol
  for symbol in "${PACKED_CODEGEN_SYMBOLS[@]}"; do
    if [[ ! -f "$1" ]] || ! LC_ALL=C grep -aFq "$symbol" "$1"; then
      printf '%s\n' "$symbol"
    fi
  done
}
