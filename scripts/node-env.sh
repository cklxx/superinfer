#!/usr/bin/env bash
# Shared defaults for bootstrap, native build and node preflight. Source this file.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PY="${PY:-$REPO/.venv/bin/python}"
# CUDA_SEARCH_ROOT supports alternate installations; probe versioned roots newest-first, then cuda.
# A directory's name is not proof: cuda may point to 13.x, and an nvcc that fails --version is unusable.
node_cuda_version() {
  local output
  [[ -n "$1" && -x "$1/bin/nvcc" ]] || return 1
  output=$("$1/bin/nvcc" --version 2>/dev/null) || return 1
  [[ "$output" =~ release[[:space:]]+([0-9]+\.[0-9]+), ]] || return 1
  printf '%s\n' "${BASH_REMATCH[1]}"
}
if [[ ! ${CUDA_HOME+x} ]]; then
  CUDA_HOME=""
  while IFS= read -r candidate; do
    if [[ "$(node_cuda_version "$candidate")" == 12.* ]]; then CUDA_HOME=$candidate; break; fi
  done < <(printf '%s\n' "${CUDA_SEARCH_ROOT:-/usr/local}"/cuda-12.* | LC_ALL=C sort -Vr
           printf '%s\n' "${CUDA_SEARCH_ROOT:-/usr/local}/cuda")
  unset candidate
fi
# Preserve explicit values, including bad or empty ones: preflight reports them instead of silently falling back.
export CUDA_HOME
export MIRAGE_SRC="${MIRAGE_SRC:-$HOME/projects/mirage-mpk}"
# /data exists on the desktop only. On a node /data/tmp made nvcc fail with "Could not open output file", so the
# default follows the disk that exists; scripts/preflight-node.sh refuses a TMPDIR it cannot write.
if [[ -z "${TMPDIR:-}" ]]; then
  if [[ -d /data ]]; then TMPDIR=/data/tmp; elif [[ -d /workspace ]]; then TMPDIR=/workspace/tmp; else TMPDIR=/tmp; fi
fi
export TMPDIR
export PATH="${CUDA_HOME:+$CUDA_HOME/bin:}$PATH:$HOME/.local/bin:$HOME/.cargo/bin"
if [[ -n "$CUDA_HOME" ]]; then
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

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
