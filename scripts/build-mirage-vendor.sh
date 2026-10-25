#!/usr/bin/env bash
# Build the vendored Mirage tree behind superinfer/mpk/adapters/mirage/ (docs/CR-MPKRT-2.md).
#
#   scripts/build-mirage-vendor.sh --check-env   # refuse, with the measured reason, a toolchain the pinned build fails on
#   scripts/build-mirage-vendor.sh               # the build itself: not implemented yet (exit 2)
#
# The pinned toolchain is CUDA 12.x with a host gcc 12-14 (docker/Dockerfile). Both measured mismatches are checked
# before anything is compiled, instead of failing halfway:
#   CUDA 13.x  Mirage's vector_types.h collides with the toolkit's dim3 (dim3 redefined in every nvcc compile)
#   gcc > 14   CMake aborts: target_compile_features no known features for CXX compiler GNU <ver>
#
# Environment:
#   CUDA_HOME  toolkit root with bin/nvcc [default: the nvcc on PATH]
#   HOST_CXX   host C++ compiler CMake would use [default: $CXX, else g++]
#
# Exit codes: 0 environment OK; 1 refused (one line per mismatch); 2 usage or build not implemented.
set -uo pipefail

PINNED_CUDA_MAJOR=12
PINNED_GCC_MIN=12
PINNED_GCC_MAX=14

check_env() {
  local nvcc cuda_ver cuda_major cxx gcc_ver gcc_major bad=0 id
  if [[ -n "${CUDA_HOME:-}" ]]; then nvcc="$CUDA_HOME/bin/nvcc"; else nvcc=$(command -v nvcc || true); fi
  if [[ -z "$nvcc" || ! -x "$nvcc" ]]; then
    echo "REFUSED: no nvcc (set CUDA_HOME to a CUDA ${PINNED_CUDA_MAJOR}.x toolkit)"
    bad=1
  else
    cuda_ver=$("$nvcc" --version | sed -n 's/.*release \([0-9][0-9.]*\),.*/\1/p')
    cuda_major=${cuda_ver%%.*}
    if [[ -z "$cuda_ver" ]]; then
      echo "REFUSED: $nvcc --version names no release"
      bad=1
    elif [[ "$cuda_major" == 13 ]]; then
      echo "REFUSED: cuda $cuda_ver ($nvcc): CUDA 13.x, Mirage's vector_types.h collides with the toolkit's dim3" \
           "(dim3 redefined); the pinned build needs CUDA ${PINNED_CUDA_MAJOR}.x"
      bad=1
    elif [[ "$cuda_major" != "$PINNED_CUDA_MAJOR" ]]; then
      echo "REFUSED: cuda $cuda_ver ($nvcc): the pinned build needs CUDA ${PINNED_CUDA_MAJOR}.x"
      bad=1
    fi
  fi

  cxx="${HOST_CXX:-${CXX:-g++}}"
  if ! command -v "$cxx" >/dev/null 2>&1; then
    echo "REFUSED: no host C++ compiler $cxx (set HOST_CXX to a gcc ${PINNED_GCC_MIN}-${PINNED_GCC_MAX} g++)"
    bad=1
  else
    id=$("$cxx" --version 2>/dev/null | head -1)
    gcc_ver=$("$cxx" -dumpfullversion 2>/dev/null || "$cxx" -dumpversion)
    gcc_major=${gcc_ver%%.*}
    if [[ "$id" != *GCC* && "$id" != *g++* ]]; then
      echo "REFUSED: host compiler $cxx is not GNU ($id); the pinned build needs gcc ${PINNED_GCC_MIN}-${PINNED_GCC_MAX}"
      bad=1
    elif (( gcc_major > PINNED_GCC_MAX )); then
      local hint=""
      command -v "g++-$PINNED_GCC_MAX" >/dev/null 2>&1 && hint="; g++-$PINNED_GCC_MAX is installed: HOST_CXX=g++-$PINNED_GCC_MAX"
      echo "REFUSED: gcc $gcc_ver ($cxx): gcc > $PINNED_GCC_MAX, CMake aborts with" \
           "\`target_compile_features no known features for CXX compiler GNU $gcc_ver\`$hint"
      bad=1
    elif (( gcc_major < PINNED_GCC_MIN )); then
      echo "REFUSED: gcc $gcc_ver ($cxx): the pinned build needs gcc ${PINNED_GCC_MIN}-${PINNED_GCC_MAX}"
      bad=1
    fi
  fi

  if (( bad )); then
    echo "ENV REFUSED: see docs/CR-MPKRT-2.md (pinned: CUDA ${PINNED_CUDA_MAJOR}.x, gcc ${PINNED_GCC_MIN}-${PINNED_GCC_MAX})"
    return 1
  fi
  echo "ENV OK: cuda $cuda_ver, gcc $gcc_ver"
}

case "${1:-}" in
  --check-env) [[ $# -eq 1 ]] || { echo "usage: $0 [--check-env]" >&2; exit 2; }; check_env; exit $? ;;
  "") echo "build not implemented tonight; see docs/CR-MPKRT-2.md" >&2; exit 2 ;;
  *) echo "usage: $0 [--check-env]" >&2; exit 2 ;;
esac
