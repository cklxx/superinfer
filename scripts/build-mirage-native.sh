#!/usr/bin/env bash
# Build and install the native artefacts the copied Mirage runtime (superinfer/mpk/adapters/mirage/runtime/) needs:
#   1. _native/lib/libabstract_subexpr.so     cargo build --release
#   2. _native/lib/libformal_verifier.so      cargo build --release
#   3. deps/{cutlass,json,z3}                 headers from Mirage's submodules at the recorded commits
#   4. _native/core.cpython-312-x86_64-linux-gnu.so   the cython extension, against CUDA 12.x (13.x fails on dim3)
#   5. _native/lib/libcudart.so.12        the selected toolkit's shared runtime, found through core's $ORIGIN/lib
# The Mirage tree is the pinned commit plus scripts/mirage-native-patches/*.patch (superinfer native task
# registrations). Replaces the manual recipe of docs/mpk-v41-run.md section 2. Idempotent: a second run rebuilds and
# copies nothing, and says so per artefact. Exits non-zero naming the first missing prerequisite.
#
# Usage:
#   CUDA_HOME=/path/to/cuda-12.x scripts/build-mirage-native.sh
#   scripts/build-mirage-native.sh --fetch-cuda12 DIR   # assemble a no-root CUDA 12.8 toolkit from NVIDIA's
#                                                       # redistributable tarballs into DIR, then exit
# Environment (defaults in brackets):
#   CUDA_HOME    a CUDA 12.x toolkit root with bin/nvcc [/usr/local/cuda-12.4]
#   MIRAGE_SRC   a local Mirage clone containing commit $MIRAGE_COMMIT [~/projects/mirage-mpk]; cloned if absent
#   PY           node interpreter, also used to select the build ABI [repo .venv/bin/python]
#   BUILD_ROOT   scratch: source checkout, build tree, build-only venv [~/.cache/superinfer/mirage-native]
#   HOST_CXX     host compiler; CUDA 12.8 nvcc accepts gcc <= 14 [g++-14 if present, else g++]
#   CMAKE CARGO UV JOBS                                [cmake, cargo, uv on PATH or ~/.local/bin; nproc]
# Build-only Python deps (Cython, setuptools, z3-solver) go into BUILD_ROOT/venv, never into the repo .venv.
set -euo pipefail

MIRAGE_COMMIT=63af900000d8928a885f7af7889a3448621e18a9
Z3_SOLVER=z3-solver==4.16.0.0
CUDA12_REDIST=12.8.1
CUDA12_COMPONENTS=(cuda_nvcc cuda_cudart cuda_cccl libcublas libcurand cuda_nvrtc cuda_profiler_api cuda_nvtx)

source "$(dirname "${BASH_SOURCE[0]}")/node-env.sh"
RUNTIME="$REPO/superinfer/mpk/adapters/mirage/runtime"
PYABI=cpython-312-x86_64-linux-gnu
CORE_SO="core.$PYABI.so"

die() { echo "build-mirage-native: missing prerequisite: $*" >&2; exit 1; }
say() { echo "build-mirage-native: $*"; }
need_cmd() { command -v "$1" >/dev/null 2>&1 || die "$1 ($2)"; }

# glibc >= 2.41 declares sinpi/cospi/rsqrt(f) noexcept (C23); CUDA 12.8 and 12.9 crt/math_functions.h declare them
# without, and every nvcc compile (even cmake's compiler probe) fails "exception specification is incompatible".
# The fix NVIDIA shipped later and distributions apply: add noexcept (true) to those six declarations.
GLIBC_FNS='(rsqrt|rsqrtf|sinpi|sinpif|cospi|cospif)'
glibc_needs_patch() { [[ "$(printf '%s\n2.41\n' "$(ldd --version | head -1 | awk '{print $NF}')" | sort -V | head -1)" == 2.41 ]]; }
math_unpatched() { grep -qE "^extern .*\b$GLIBC_FNS\((float|double) x\);" "$1/include/crt/math_functions.h"; }
patch_glibc241() {  # DIR
  if glibc_needs_patch && math_unpatched "$1"; then
    sed -i -E "s/^(extern .*\b$GLIBC_FNS\((float|double) x\));/\1 noexcept (true);/" "$1/include/crt/math_functions.h"
    say "patched $1/include/crt/math_functions.h: 6 declarations noexcept for glibc >= 2.41"
  fi
}

# ---------------------------------------------------------------------------------------------------------------
fetch_cuda12() {  # DIR: unpack the redist components into one toolkit tree (bin/ include/ lib/), sha256-checked
  local dest="$1" base="https://developer.download.nvidia.com/compute/cuda/redist"
  need_cmd curl "download the CUDA redist tarballs"; need_cmd python3 "read the redist manifest"
  if [[ -x "$dest/bin/nvcc" && -f "$dest/.redist-$CUDA12_REDIST" ]]; then
    say "CUDA $CUDA12_REDIST at $dest: already assembled, nothing fetched"; patch_glibc241 "$dest"; return 0
  fi
  local dl="$dest/.download"; mkdir -p "$dl"
  curl -fsSL -o "$dl/manifest.json" "$base/redistrib_$CUDA12_REDIST.json"
  local comp line rel sha
  for comp in "${CUDA12_COMPONENTS[@]}"; do
    line=$(python3 -I -c 'import json,sys; x=json.load(open(sys.argv[1]))[sys.argv[2]]["linux-x86_64"]; print(x["relative_path"], x["sha256"])' \
      "$dl/manifest.json" "$comp")
    rel=${line% *}; sha=${line#* }
    if ! echo "$sha  $dl/${rel##*/}" | sha256sum -c --status 2>/dev/null; then
      say "fetch $rel"; curl -fsSL -o "$dl/${rel##*/}" "$base/$rel"
      echo "$sha  $dl/${rel##*/}" | sha256sum -c --status || { echo "sha256 mismatch: $rel" >&2; exit 1; }
    fi
    tar -xJf "$dl/${rel##*/}" -C "$dest" --strip-components=1
  done
  [[ -e "$dest/lib64" ]] || ln -s lib "$dest/lib64"
  patch_glibc241 "$dest"
  touch "$dest/.redist-$CUDA12_REDIST"; rm -rf "$dl"
  "$dest/bin/nvcc" --version | tail -2
  say "CUDA $CUDA12_REDIST assembled at $dest; now run: CUDA_HOME=$dest $0"
}

if [[ "${1:-}" == "--fetch-cuda12" ]]; then
  [[ -n "${2:-}" ]] || { echo "usage: $0 --fetch-cuda12 DIR" >&2; exit 2; }
  mkdir -p "$2"; fetch_cuda12 "$(cd "$2" && pwd)"; exit 0
fi
[[ $# -eq 0 ]] || { echo "usage: CUDA_HOME=... $0 | $0 --fetch-cuda12 DIR" >&2; exit 2; }

# --- prerequisites, in order; the first missing one stops the script ------------------------------------------
BUILD_ROOT="${BUILD_ROOT:-$HOME/.cache/superinfer/mirage-native}"
CMAKE="${CMAKE:-cmake}" CARGO="${CARGO:-cargo}" UV="${UV:-uv}" JOBS="${JOBS:-$(nproc)}"
if [[ -z "${HOST_CXX:-}" ]]; then command -v g++-14 >/dev/null 2>&1 && HOST_CXX=g++-14 || HOST_CXX=g++; fi
HOST_CC="${HOST_CXX/g++/gcc}"

need_cmd git "clone Mirage and its submodules"
# A fresh CUDA image has no Rust. Install it rather than refusing: the two solver crates are part of this build.
if ! command -v "$CARGO" >/dev/null 2>&1; then
  say "installing rust (cargo builds libabstract_subexpr.so and libformal_verifier.so)"
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > "${TMPDIR:-/tmp}/rustup.log" 2>&1 \
    || { tail -3 "${TMPDIR:-/tmp}/rustup.log"; die "rustup install failed"; }
  . "$HOME/.cargo/env"
fi
need_cmd "$CARGO" "cargo builds libabstract_subexpr.so and libformal_verifier.so"
need_cmd rustc "Mirage's CMakeLists checks rustc --version"
need_cmd "$CMAKE" "cmake >= 3.24 configures libmirage_runtime"
cmake_ver=$("$CMAKE" --version | head -1 | awk '{print $3}')
[[ "$(printf '%s\n3.24\n' "$cmake_ver" | sort -V | head -1)" == 3.24 ]] || die "cmake >= 3.24 (found $cmake_ver)"
need_cmd make "the cmake Makefile generator"
need_cmd "$HOST_CXX" "host C++ compiler"; need_cmd "$HOST_CC" "host C compiler"
host_major=$("$HOST_CXX" -dumpversion | cut -d. -f1)
(( host_major <= 14 )) || die "a host g++ <= 14 for CUDA 12 nvcc (HOST_CXX=$HOST_CXX is $host_major; install gcc-14)"
need_cmd "$UV" "uv creates the build-only venv"
[[ -x "$PY" ]] || die "PY=$PY (run bash scripts/node-bootstrap.sh to create the repo venv)"
"$PY" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' \
  || die "python 3.12 at PY=$PY (the artefact is $CORE_SO)"
[[ -n "${CUDA_HOME:-}" ]] || die "CUDA_HOME (a CUDA 12.x toolkit; get one with: $0 --fetch-cuda12 DIR)"
[[ -x "$CUDA_HOME/bin/nvcc" ]] || die "$CUDA_HOME/bin/nvcc (CUDA_HOME must hold a full nvcc, not only ptxas)"
cuda_ver=$("$CUDA_HOME/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\),.*/\1/p')
[[ "$cuda_ver" == 12.* ]] || die "CUDA 12.x at CUDA_HOME (found $cuda_ver; 13.x redefines dim3 against Mirage's vector_types.h)"
for h in cuda_runtime.h cublas_v2.h curand_kernel.h cub/cub.cuh; do
  [[ -f "$CUDA_HOME/include/$h" ]] || die "$CUDA_HOME/include/$h"
done
CUDART_SO="$CUDA_HOME/lib64/libcudart.so.12"
[[ -f "$CUDART_SO" ]] || CUDART_SO="$CUDA_HOME/lib/libcudart.so.12"
[[ -f "$CUDART_SO" ]] || die "libcudart.so.12 in $CUDA_HOME/lib64 or $CUDA_HOME/lib"
if glibc_needs_patch && math_unpatched "$CUDA_HOME"; then
  die "a glibc-2.41-compatible $CUDA_HOME/include/crt/math_functions.h (sinpi/cospi/rsqrt lack noexcept; $0 --fetch-cuda12 $CUDA_HOME patches it)"
fi
if [[ ! -e "$MIRAGE_SRC" ]]; then
  say "cloning Mirage into $MIRAGE_SRC"
  mkdir -p "$(dirname "$MIRAGE_SRC")"
  git clone --quiet --no-checkout --branch mpk https://github.com/mirage-project/mirage.git "$MIRAGE_SRC"
fi
git -C "$MIRAGE_SRC" cat-file -e "$MIRAGE_COMMIT^{commit}" 2>/dev/null \
  || die "Mirage commit $MIRAGE_COMMIT in MIRAGE_SRC=$MIRAGE_SRC (git clone -b mpk https://github.com/mirage-project/mirage $MIRAGE_SRC)"
[[ -f "$RUNTIME/persistent_kernel.py" && -d "$RUNTIME/_native" ]] || die "the copied runtime at $RUNTIME"
say "prerequisites ok: PY=$PY, CUDA $cuda_ver ($CUDA_HOME), $HOST_CXX $host_major, cmake $cmake_ver, $("$CARGO" --version)"

SRC="$BUILD_ROOT/src" VENV="$BUILD_ROOT/venv"
export PATH="$CUDA_HOME/bin:$PATH" CUDA_HOME CC="$HOST_CC" CXX="$HOST_CXX" CUDACXX="$CUDA_HOME/bin/nvcc"
mkdir -p "$BUILD_ROOT"

# --- source tree at the pinned commit, submodules at the recorded commits ---------------------------------------
if [[ ! -d "$SRC/.git" ]]; then
  git clone --quiet --no-checkout "$MIRAGE_SRC" "$SRC"
fi
# The tree is the pinned commit plus scripts/mirage-native-patches/*.patch in name order (native task registrations
# superinfer adds, e.g. the V4.1 SM90 glue tasks). The stamp records the series and the diff it produced, so an
# unchanged series leaves the tree, its mtimes and every artefact alone; anything else is reset and re-patched.
PATCHES=("$REPO"/scripts/mirage-native-patches/*.patch)
[[ -e "${PATCHES[0]}" ]] || PATCHES=()
series=$(cat /dev/null "${PATCHES[@]}" | sha256sum | cut -d' ' -f1)
tree_diff() { git -C "$SRC" diff --ignore-submodules=all | sha256sum | cut -d' ' -f1; }
STAMP="$SRC/.superinfer-patches"
if [[ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null)" != "$MIRAGE_COMMIT" \
      || "$(cat "$STAMP" 2>/dev/null)" != "$series $(tree_diff)" ]]; then
  git -C "$SRC" -c advice.detachedHead=false checkout --force --quiet "$MIRAGE_COMMIT"
  for patch in "${PATCHES[@]}"; do
    git -C "$SRC" apply "$patch" || { echo "patch does not apply to $MIRAGE_COMMIT: $patch" >&2; exit 1; }
    say "applied ${patch#"$REPO"/}"
  done
  echo "$series $(tree_diff)" > "$STAMP"
else
  say "source: $MIRAGE_COMMIT + ${#PATCHES[@]} patch(es), unchanged"
fi
# submodule URLs come from .gitmodules (GitHub); MIRAGE_SRC's own deps/ are not trusted to be at the recorded commits
if [[ "$(git -C "$SRC" submodule status deps/cutlass deps/json deps/z3 | grep -c '^ ')" != 3 ]]; then
  say "submodules: fetching recorded commits (depth 1)"
  git -C "$SRC" submodule update --init --depth 1 deps/cutlass deps/json deps/z3
else
  say "submodules: at the recorded commits, nothing fetched"
fi

# --- build-only venv --------------------------------------------------------------------------------------------
if [[ ! -x "$VENV/bin/python" ]]; then
  "$UV" venv --quiet --python "$PY" "$VENV"
fi
"$UV" pip install --quiet --python "$VENV/bin/python" "cython>=3" setuptools "$Z3_SOLVER"
Z3_PATH=$("$VENV/bin/python" -c 'import os, z3; print(os.path.dirname(z3.__file__))')

# change detection: an artefact counts as rebuilt only if its bytes changed
digest() { [[ -f "$1" ]] && sha256sum "$1" | cut -d' ' -f1 || echo none; }
report() {  # NAME BEFORE AFTER
  [[ "$2" == "$3" ]] && say "$1: up to date, nothing rebuilt" || say "$1: built"
}

# --- 1, 2: the two Rust libraries -------------------------------------------------------------------------------
build_rust() {  # NAME CRATE_DIR
  local so="$SRC/build/$1/release/lib$1.so" before
  before=$(digest "$so")
  (cd "$SRC/$2" && "$CARGO" build --release --target-dir "$SRC/build/$1") > "$BUILD_ROOT/cargo-$1.log" 2>&1 \
    || { tail -20 "$BUILD_ROOT/cargo-$1.log" >&2; exit 1; }
  [[ -f "$so" ]] || { echo "cargo did not produce $so" >&2; exit 1; }
  report "lib$1.so" "$before" "$(digest "$so")"
}
build_rust abstract_subexpr src/search/abstract_expr/abstract_subexpr
build_rust formal_verifier src/search/verification/formal_verifier_equiv

# --- libmirage_runtime.a (static; linked into the cython extension) ---------------------------------------------
LIBRT="$SRC/build/libmirage_runtime.a"
before=$(digest "$LIBRT")
# A copied build tree keeps its CMakeCache, and that cache names the tree it was configured for. cmake --build then
# compiles THAT tree, not $SRC: one BUILD_ROOT cloned from another (cp -a) silently builds the donor's sources. Refuse
# it rather than reconfigure, so the copy is fixed deliberately instead of papered over.
if [[ -f "$SRC/build/CMakeCache.txt" ]]; then
  cached=$(sed -n 's/^CMAKE_HOME_DIRECTORY:[^=]*=//p' "$SRC/build/CMakeCache.txt")
  if [[ "$cached" != "$SRC" ]]; then
    echo "build-mirage-native: $SRC/build/CMakeCache.txt was configured for ${cached:-<nothing>}, not $SRC" >&2
    echo "build-mirage-native: a copied build tree builds the tree it came from; rm -rf $SRC/build and rerun" >&2
    exit 1
  fi
fi
if [[ ! -f "$SRC/build/Makefile" ]]; then
  rm -f "$SRC/build/CMakeCache.txt"; rm -rf "$SRC/build/CMakeFiles"
  "$CMAKE" -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$HOST_CC" -DCMAKE_CXX_COMPILER="$HOST_CXX" \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$HOST_CXX" \
    -DCUDAToolkit_ROOT="$CUDA_HOME" -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME" \
    -DZ3_CXX_INCLUDE_DIRS="$Z3_PATH/include/" -DZ3_LIBRARIES="$Z3_PATH/lib/libz3.so" \
    -DABSTRACT_SUBEXPR_LIB="$SRC/build/abstract_subexpr/release" \
    -DABSTRACT_SUBEXPR_LIBRARIES="$SRC/build/abstract_subexpr/release/libabstract_subexpr.so" \
    -DFORMAL_VERIFIER_LIB="$SRC/build/formal_verifier/release" \
    -DFORMAL_VERIFIER_LIBRARIES="$SRC/build/formal_verifier/release/libformal_verifier.so" \
    > "$BUILD_ROOT/cmake-configure.log" 2>&1 || { tail -30 "$BUILD_ROOT/cmake-configure.log" >&2; exit 1; }
fi
cmake_build_flags=()
if [[ -f "$LIBRT" && -n "$(packed_missing_symbols "$LIBRT")" ]]; then
  say "rebuilding stale archive: missing codegen symbol(s): $(packed_missing_symbols "$LIBRT" | tr '\n' ' ')"
  cmake_build_flags+=(--clean-first)
fi
"$CMAKE" --build "$SRC/build" --target mirage_runtime "${cmake_build_flags[@]}" -j "$JOBS" > "$BUILD_ROOT/cmake-build.log" 2>&1 \
  || { grep -m5 -B2 -A5 'error' "$BUILD_ROOT/cmake-build.log" >&2; exit 1; }
report "libmirage_runtime.a" "$before" "$(digest "$LIBRT")"

# --- 4: the cython extension ------------------------------------------------------------------------------------
EXT="$SRC/python/mirage/$CORE_SO"
before=$(digest "$EXT")
stale=0
[[ -f "$EXT" ]] || stale=1
# A source stamp does not certify a cached extension. Check both its patch-series
# provenance and the actual codegen strings, even when mtimes suggest it is fresh.
EXT_STAMP="$BUILD_ROOT/.core-patches"
[[ "$(cat "$EXT_STAMP" 2>/dev/null)" == "$series $(digest "$EXT")" ]] || stale=1
missing_symbols=$(packed_missing_symbols "$EXT")
if [[ -n "$missing_symbols" ]]; then
  say "rebuilding $CORE_SO: missing codegen symbol(s): ${missing_symbols//$'\n'/, }"
  stale=1
fi
for dep in "$LIBRT" "$SRC"/python/mirage/_cython/core.pyx "$SRC"/python/mirage/_cython/CCore.pxd \
           "$SRC/build/abstract_subexpr/release/libabstract_subexpr.so" \
           "$SRC/build/formal_verifier/release/libformal_verifier.so"; do
  [[ "$dep" -nt "$EXT" ]] && stale=1
done
if (( stale )); then
  rm -f "$EXT"; rm -rf "$SRC/python/mirage/include"   # setup.py refuses a leftover include copy
  (cd "$SRC" && MIRAGE_SKIP_NATIVE_BUILD=1 "$VENV/bin/python" setup.py build_ext --inplace --force) \
    > "$BUILD_ROOT/cython-build.log" 2>&1 || { grep -m5 -B2 -A5 'error' "$BUILD_ROOT/cython-build.log" >&2; exit 1; }
  [[ -f "$EXT" ]] || { echo "setup.py build_ext did not produce $EXT (see $BUILD_ROOT/cython-build.log)" >&2; exit 1; }
fi
missing_symbols=$(packed_missing_symbols "$EXT")
# The packed names are emitted CUDA, not symbols in the extension: a byte search of this file can never find
# them, and it failed every build while `scripts/check-mirage-packed.py` proved the codegen was correct.
# Keep the search as a note, then let the honest test decide.
if [[ -n "$missing_symbols" ]]; then
  say "note: $CORE_SO has no byte copy of ${missing_symbols//$'\n'/, } (expected: they are emitted CUDA, checked next)"
fi

# --- install into the copied runtime ----------------------------------------------------------------------------
install_file() {  # SRC DEST
  if cmp -s "$1" "$2"; then say "install ${2#"$REPO"/}: unchanged"
  else mkdir -p "$(dirname "$2")"; cp -f "$1" "$2"; say "install ${2#"$REPO"/}: copied"; fi
}
install_file "$EXT" "$RUNTIME/_native/$CORE_SO"
# the series this core was built from, for scripts/gate.sh compile-sm90 (a core older than the tree's patches is skipped)
{ echo "series $series"; for patch in "${PATCHES[@]}"; do basename "$patch"; done; } > "$RUNTIME/_native/.superinfer-patches"
install_file "$SRC/build/abstract_subexpr/release/libabstract_subexpr.so" "$RUNTIME/_native/lib/libabstract_subexpr.so"
install_file "$SRC/build/formal_verifier/release/libformal_verifier.so" "$RUNTIME/_native/lib/libformal_verifier.so"
# The extension has a DT_NEEDED for CUDA 12 even for CPU plan emission. Its
# $ORIGIN/lib runpath must resolve that dependency without the caller sourcing
# node-env.sh (or a CUDA-enabled torch having loaded it first).
install_file "$CUDART_SO" "$RUNTIME/_native/lib/libcudart.so.12"
# The core is linked against the build venv's libz3.so.4.16. Ship it beside the core so $ORIGIN/lib resolves it,
# whatever z3-solver the node's own venv carries (a 4.15 there failed the import on the 8xH200 node).
for z3so in "$Z3_PATH"/lib/libz3.so.*; do install_file "$z3so" "$RUNTIME/_native/lib/$(basename "$z3so")"; done

# deps: persistent_kernel.py and kernel.get_key_paths read RUNTIME_ROOT/deps/{cutlass,json}; z3 rides along as in
# the manual recipe. A stamp of the three submodule commits makes the copy idempotent.
stamp=$(git -C "$SRC" submodule status deps/cutlass deps/json deps/z3 | awk '{print $1, $2}')
if [[ -f "$RUNTIME/deps/.submodules" && "$(cat "$RUNTIME/deps/.submodules")" == "$stamp" ]]; then
  say "install superinfer/mpk/adapters/mirage/runtime/deps: unchanged"
else
  rm -rf "$RUNTIME/deps"; mkdir -p "$RUNTIME/deps"
  for d in cutlass json z3; do
    mkdir -p "$RUNTIME/deps/$d"; git -C "$SRC/deps/$d" archive HEAD | tar -x -C "$RUNTIME/deps/$d"
  done
  echo "$stamp" > "$RUNTIME/deps/.submodules"
  say "install superinfer/mpk/adapters/mirage/runtime/deps: copied"
fi

# The honest test runs on the installed core, from the repo, with the node python (the build venv has no torch).
echo "== packed codegen, the honest test"
(cd "$REPO" && "$PY" - < "$REPO/scripts/check-mirage-packed.py") \
  || { echo "build-mirage-native: FAIL packed codegen did not emit the packed kernels (see the trace above)" >&2; exit 1; }
echo "$series $(digest "$EXT")" > "$EXT_STAMP"
report "$CORE_SO" "$before" "$(digest "$EXT")"

# --- the installed artefacts ------------------------------------------------------------------------------------
say "artefacts (bytes):"
printf '  %12d  %s\n' "$(stat -c %s "$RUNTIME/_native/lib/libabstract_subexpr.so")" "superinfer/mpk/adapters/mirage/runtime/_native/lib/libabstract_subexpr.so"
printf '  %12d  %s\n' "$(stat -c %s "$RUNTIME/_native/lib/libformal_verifier.so")" "superinfer/mpk/adapters/mirage/runtime/_native/lib/libformal_verifier.so"
printf '  %12d  %s\n' "$(stat -c %s "$RUNTIME/_native/lib/libcudart.so.12")" "superinfer/mpk/adapters/mirage/runtime/_native/lib/libcudart.so.12"
printf '  %12d  %s (%d headers: cutlass %s, json %s, z3 %s)\n' "$(du -sb "$RUNTIME/deps" | cut -f1)" "superinfer/mpk/adapters/mirage/runtime/deps/" \
  "$(find "$RUNTIME/deps" -name '*.h' -o -name '*.hpp' -o -name '*.cuh' | wc -l)" \
  $(git -C "$SRC" submodule status deps/cutlass deps/json deps/z3 | awk '{print substr($1, 1, 7)}' | tr -d '+-')
printf '  %12d  %s (CUDA %s)\n' "$(stat -c %s "$RUNTIME/_native/$CORE_SO")" "superinfer/mpk/adapters/mirage/runtime/_native/$CORE_SO" "$cuda_ver"
