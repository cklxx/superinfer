#!/bin/bash
# Build Mirage's native runtime for the vendored adapter, from a clean checkout, with the toolchain the
# project supports. Everything learned on the rented H200 is written down here so the node run is one command.
#
#   scripts/build-mirage-vendor.sh            build (idempotent)
#   scripts/build-mirage-vendor.sh --check-env   refuse early when the toolchain cannot work
#
# Verified toolchain: python 3.12, CUDA 12.4, gcc 11 (Ubuntu 22.04), cmake >= 3.22, libz3-dev, cargo.
set -uo pipefail

WORK=${WORK:-/workspace}
REPO=$(cd "$(dirname "$0")/.." && pwd)
MIRAGE_SRC=${MIRAGE_SRC:-$WORK/mirage}
PIN=${MIRAGE_PIN:-mpk}
if [ -z "${PY:-}" ]; then  # the node's 3.12 venv, else this checkout's own .venv (the recipe links one to the other)
  PY=$WORK/v312/bin/python
  [ -x "$PY" ] || PY=$REPO/.venv/bin/python
fi
DEST="$REPO/superinfer/mpk/adapters/mirage/runtime/_native"

refuse() { echo "REFUSED: $*"; MISSING=$((MISSING+1)); }
MISSING=0

check_env() {
  local nvcc cuda_ver gcc_major pyver
  nvcc=${CUDACXX:-$(command -v nvcc || true)}
  if [ -z "$nvcc" ] || [ ! -x "$nvcc" ]; then refuse "no nvcc (set CUDACXX or install CUDA 12.x)"
  else
    cuda_ver=$("$nvcc" --version | sed -n 's/.*release \([0-9][0-9.]*\),.*/\1/p')
    case "$cuda_ver" in 12.*) ;; *) refuse "CUDA $cuda_ver; Mirage's vector_types.h collides with 13.x (dim3 redefined)" ;; esac
  fi
  gcc_major=$(gcc -dumpversion 2>/dev/null | cut -d. -f1)
  case "${gcc_major:-0}" in
    0|16|17|18|19|20|21|22|23|24|25) refuse "gcc ${gcc_major:-missing}; CMake aborts on gcc >= 16 (target_compile_features) and this repo needs a C++17 toolchain" ;;
  esac
  [ -x "$PY" ] || refuse "no python at $PY (needs 3.12; the code uses PEP 695 generics, 3.11 fails at import)"
  if [ -x "$PY" ]; then
    pyver=$("$PY" -c 'import sys;print("%d.%d"%sys.version_info[:2])')
    [ "$pyver" = "3.12" ] || echo "WARN: python $pyver, verified on 3.12"
  fi
  [ -f /usr/lib/x86_64-linux-gnu/libz3.so ] || [ -f /usr/lib/libz3.so ] || refuse "no libz3.so (apt-get install libz3-dev; the core links -lz3)"
  command -v cmake >/dev/null || refuse "no cmake"
  # cargo is installed below when missing: a fresh CUDA image has no Rust, and refusing here would block the
  # very install that creates it.
  echo "---"
  if [ "$MISSING" -gt 0 ]; then
    echo "ENV REFUSED: $MISSING problem(s); see docs/CR-MPKRT-2.md (verified: python 3.12, CUDA 12.4, gcc 11, libz3-dev)"
    return 1
  fi
  echo "ENV OK: cuda $( "${CUDACXX:-nvcc}" --version | sed -n 's/.*release \([0-9][0-9.]*\),.*/\1/p') gcc $(gcc -dumpversion) python $("$PY" -V 2>&1 | cut -d' ' -f2)"
  return 0
}

if [ "${1:-}" = "--check-env" ]; then check_env; exit $?; fi
check_env || exit 1

echo "== upstream source (pin: $PIN)"
if [ ! -d "$MIRAGE_SRC/.git" ]; then
  git clone --depth 1 -b "$PIN" https://github.com/mirage-project/mirage.git "$MIRAGE_SRC" || exit 1
fi
cd "$MIRAGE_SRC" || exit 1

echo "== third-party sources CMake expects"
[ -f deps/cutlass/include/cutlass/cutlass.h ] || { rm -rf deps/cutlass; git clone --depth 1 https://github.com/NVIDIA/cutlass.git deps/cutlass >/dev/null 2>&1; }
# full repo, not just the single header: CMakeLists.txt:110 does add_subdirectory(deps/json)
[ -f deps/json/CMakeLists.txt ] || { rm -rf deps/json; git clone --depth 1 -b v3.11.3 https://github.com/nlohmann/json.git deps/json >/dev/null 2>&1; }
[ -d include/cutlass ] || ln -s ../deps/cutlass/include/cutlass include/cutlass
rm -f include/nlohmann/json.hpp   # the repo now provides it

echo "== rust (the two solver crates build with cargo; a fresh CUDA image has none)"
if ! command -v cargo >/dev/null; then
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > "$WORK/rustup.log" 2>&1 || { echo "rustup install failed"; tail -3 "$WORK/rustup.log"; exit 1; }
  . "$HOME/.cargo/env"
fi
cargo --version

echo "== rust crates + C++ runtime + cython core, via the project's own installer"
export PATH="$(dirname "$PY"):$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
export CUDACXX=${CUDACXX:-/usr/local/cuda/bin/nvcc} CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} MIRAGE_BACKEND_USE_CUDA=1
"$PY" -m pip install -e . -v > "$WORK/mirage-install.log" 2>&1 || {
  echo "BUILD FAILED; last errors:"; grep -nE "CMake Error|error:|FAILED" "$WORK/mirage-install.log" | tail -5; exit 1; }

echo "== collect the artefacts into the vendored runtime"
mkdir -p "$DEST/lib"
core=$(find "$MIRAGE_SRC" -name "core.cpython-312-*.so" | head -1)
runtime_lib=$(find "$MIRAGE_SRC" /usr -name "libmirage_runtime*.so" 2>/dev/null | head -1)
for so in libabstract_subexpr.so libformal_verifier.so; do
  f=$(find "$MIRAGE_SRC" -name "$so" | head -1); [ -n "$f" ] && cp "$f" "$DEST/lib/" && echo "copied $so"
done
[ -n "${runtime_lib:-}" ] && cp "$runtime_lib" "$DEST/lib/" && echo "copied $(basename "$runtime_lib")"
[ -n "${core:-}" ] && cp "$core" "$DEST/" && echo "copied $(basename "$core")" || { echo "no core.so produced"; exit 1; }

echo "== gate"
cd "$REPO" && "$PY" -c "
import pathlib, superinfer.mpk.adapters.mirage.runtime as rt
from superinfer.mpk.adapters.mirage import bind
print('gate:', bind._mirage_unavailable(pathlib.Path(rt.RUNTIME_ROOT)))
"
