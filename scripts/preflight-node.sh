#!/usr/bin/env bash
# Node preflight, BEFORE the native build: the environment rows that cost 45 minutes of an 8xH200 on 2026-10-27
# (no uv, python 3.11, no OpenMPI/mpi4py/httpx/graphviz, z3 4.15 vs 4.16, TMPDIR=/data/tmp with no /data).
# One row per check, `OK <name>: ...` or `FAIL <name>: ... — <fix>`; every row runs; the last line is
# PREFLIGHT-NODE <stage>: PASS | FAIL. node-bootstrap.sh stops on FAIL before building anything.
#
#   MODEL_DIR=/workspace bash scripts/preflight-node.sh single|single-real|four|eight [--built]
#
# MODEL_DIR: where the checkpoint or the fixture goes (its filesystem is the disk row) [/workspace, else $HOME].
# four, eight: W4A8_LOCAL_DIR is the snapshot the bench links from, RANK_CACHE the --model it writes
# [$MODEL_DIR/rank-cache]. Both get the multi-rank rows: mpi, compile-paths, snapshot, fabric; four also host-memory
# (the Engram tables pinned in RAM).
# --built (after build-mirage-native.sh): the core row, core.so in the package and the libz3 it links.
# MPIRUN, MIRAGE_RT, PREFLIGHT_SCRIPTS and MEMINFO override mpirun, the runtime package dir, scripts/ and
# /proc/meminfo (tests use stubs).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/node-env.sh"
cd "$REPO" || exit 2
STAGE=${1:-}
BUILT=0
case "${2:-}" in --built) BUILT=1 ;; "") ;; *) echo "usage: $0 single|single-real|four|eight [--built]" >&2; exit 2 ;; esac
case "$STAGE" in
  single) CARDS=1 DISK_GB=80 ;;          # the 57.7 GiB fixture, the build, logs
  single-real) CARDS=1 DISK_GB=80 ;;     # one 64.8 GB rank slice
  four) CARDS=4 DISK_GB=540 ;;           # the same snapshot; links (0 B), or 4 x 127.15 GB = 508.6 GB with --copy
  eight) CARDS=8 DISK_GB=540 ;;          # the 510.3 GB snapshot; rank dirs are links (0 B)
  *) echo "usage: $0 single|single-real|four|eight [--built]" >&2; exit 2 ;;
esac
MODEL_DIR=${MODEL_DIR:-$([ -d /workspace ] && echo /workspace || echo "$HOME")}
RT=${MIRAGE_RT:-$REPO/superinfer/mpk/adapters/mirage/runtime}
MULTI=0
case "$STAGE" in four|eight) MULTI=1 ;; esac  # ranks under mpirun, one per card, NVSHMEM between them
FAIL=0
FAILED=()
row() { echo "$1 $2: $3"; [ "$1" = OK ] || { FAIL=1; FAILED+=("$2: $3"); }; }

# 1. the interpreter the core is built for
v=$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)
if [ "$v" = 3.12 ]; then row OK python "$PY is 3.12"
else row FAIL python "PY=$PY is '${v:-not runnable}', need 3.12 — uv venv --python 3.12 $REPO/.venv"; fi

# 2. tools the build and the run call
missing=()
for t in "${UV:-uv}" git make curl nvidia-smi; do command -v "$t" >/dev/null 2>&1 || missing+=("$t"); done
cmake_bin=${CMAKE:-cmake}
cmake_ver=$("$cmake_bin" --version 2>/dev/null | head -n1 | awk '{print $3}')
[[ -n "$cmake_ver" && "$(printf '%s\n3.24\n' "$cmake_ver" | sort -V | head -n1)" == 3.24 ]] || missing+=("cmake>=3.24(${cmake_ver:-none})")
cxx=$(command -v g++-14 || command -v g++ || true)
cxx_major=$([ -n "$cxx" ] && "$cxx" -dumpversion | cut -d. -f1)
[[ -n "$cxx_major" && "$cxx_major" -le 14 ]] || missing+=("g++<=14(${cxx_major:-none})")
nvcc_ver=$("$CUDA_HOME/bin/nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9.]*\),.*/\1/p')
[[ "$nvcc_ver" == 12.* ]] || missing+=("nvcc 12.x at CUDA_HOME=$CUDA_HOME(${nvcc_ver:-none})")
if [ ${#missing[@]} = 0 ]; then row OK tools "uv git make curl nvidia-smi, cmake $cmake_ver, $cxx $cxx_major, nvcc $nvcc_ver"
else row FAIL tools "missing ${missing[*]} — python3 -m pip install uv; CMAKE=.venv/bin/cmake; CUDA_HOME=/usr/local/cuda"; fi

# 3. TMPDIR: nvcc writes its temporaries there; a TMPDIR on a disk that does not exist failed every compile
probe=""
if [ -d "$(dirname "$TMPDIR")" ] && mkdir -p "$TMPDIR" 2>/dev/null; then probe=$(mktemp "$TMPDIR/preflight.XXXXXX" 2>/dev/null); fi
if [ -n "$probe" ] && echo ok > "$probe"; then
  free=$(df -B1G --output=avail "$TMPDIR" | tail -n1 | tr -d ' ')
  rm -f "$probe"
  if [ "$free" -ge 20 ]; then row OK tmpdir "TMPDIR=$TMPDIR writable, ${free} GB free"
  else row FAIL tmpdir "TMPDIR=$TMPDIR has ${free} GB free, need 20 — export TMPDIR=/workspace/tmp"; fi
else row FAIL tmpdir "TMPDIR=$TMPDIR is not writable (no $(dirname "$TMPDIR")?) — export TMPDIR=/workspace/tmp"; fi

# 3b. no stage script pins TMPDIR to the desktop's disk (bench-eight-w4a8.sh and bench-dspark.sh did, 2026-10-27)
pins=$(grep -HnE '^[[:space:]]*export TMPDIR=/data' "${PREFLIGHT_SCRIPTS:-$REPO/scripts}"/*.sh 2>/dev/null | head -n3 | tr '\n' ' ')
if [ -z "$pins" ]; then row OK tmpdir-pins "no script exports TMPDIR=/data unconditionally"
else row FAIL tmpdir-pins "${pins}— use: if [ -d /data ]; then export TMPDIR=/data/tmp; else export TMPDIR=\${TMPDIR:-/workspace/tmp}; fi"; fi

# 4. disk for the checkpoint. The bytes already in W4A8_LOCAL_DIR on the same disk count toward the need: a 700 GB
# disk holding (or still downloading) the 476 GB snapshot failed a flat 540 GB free on 2026-10-27.
if [ -d "$MODEL_DIR" ]; then
  free=$(df -B1G --output=avail "$MODEL_DIR" | tail -n1 | tr -d ' ')
  need=$DISK_GB held=""
  if [ -n "${W4A8_LOCAL_DIR:-}" ] && [ -d "$W4A8_LOCAL_DIR" ] \
     && [ "$(stat -c %d "$W4A8_LOCAL_DIR")" = "$(stat -c %d "$MODEL_DIR")" ]; then
    have=$(( $(du -sb --apparent-size "$W4A8_LOCAL_DIR" | cut -f1) / 1024 ** 3 ))
    need=$(( DISK_GB > have ? DISK_GB - have : 0 ))
    held=" ($have GB of it already in $W4A8_LOCAL_DIR, so $need more)"
  fi
  if [ "$free" -ge "$need" ]; then row OK disk "$MODEL_DIR has ${free} GB free, $STAGE needs $DISK_GB$held"
  else row FAIL disk "$MODEL_DIR has ${free} GB free, $STAGE needs $DISK_GB$held — rent a larger disk"; fi
else row FAIL disk "MODEL_DIR=$MODEL_DIR does not exist"; fi

# 5. python packages, and z3 at the 4.16 ABI the core links (libz3.so.4.16)
deps=$("$PY" - 2>&1 <<'PY' | tail -n1
import importlib
need = ["torch", "z3", "cuda.bindings.driver", "graphviz", "safetensors", "numpy", "httpx"]
bad = []
for name in need:
    try:
        importlib.import_module(name)
    except Exception as exc:
        bad.append(f"{name} ({type(exc).__name__})")
if bad:
    print("missing " + ", ".join(bad))
else:
    import torch, z3
    print(f"torch {torch.__version__} cuda {torch.version.cuda}; z3 {z3.get_version_string()}")
PY
)
if [[ "$deps" == torch\ * ]]; then
  why=()  # name every problem, so a CPU torch does not hide the z3 one behind it
  [[ "$deps" == *"cuda 12."* ]] || why+=("need a CUDA 12 torch — uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126")
  [[ "$deps" == *"z3 4.16."* ]] || why+=("the core links libz3.so.4.16 — uv pip install z3-solver==4.16.0.0")
  if [ ${#why[@]} = 0 ]; then row OK python-deps "$deps"
  else row FAIL python-deps "$deps: $(IFS=';'; echo "${why[*]}" | sed 's/;/; /g')"; fi
else row FAIL python-deps "${deps:-$PY did not run} — bash scripts/node-bootstrap.sh"; fi

# 6. MPI, the stage's ranks on one host
if (( MULTI )); then
  mpi=$("${MPIRUN:-mpirun}" --version 2>/dev/null | head -n1)
  m4p=$("$PY" -c 'from mpi4py import MPI; print(MPI.Get_library_version().splitlines()[0])' 2>/dev/null)
  if [[ "$mpi" == *"Open MPI"* && "$m4p" == *"Open MPI"* ]]; then row OK mpi "$mpi; mpi4py on $m4p"
  else row FAIL mpi "mpirun '${mpi:-missing}', mpi4py '${m4p:-missing}' — apt-get install -y openmpi-bin libopenmpi-dev; uv pip install mpi4py"; fi
fi

# 6a. the files a world > 1 megakernel compiles against: without them `eight` fetched, then died in compile with
# "Cannot find nvshmem.h" (63af900's default paths; found offline on the desktop, 2026-10-27)
if (( MULTI )); then
  paths=$(cd "$REPO" && "$PY" -m superinfer.mpk.adapters.mirage.compile_paths 2>&1 | tail -n1)
  if [ "$paths" = "COMPILE-PATHS: PASS" ]; then row OK compile-paths "nvshmem.h, libnvshmem_device.a, libnvshmem_host.so, mpi.h, libmpi.so, mpic++"
  else row FAIL compile-paths "${paths#COMPILE-PATHS: FAIL } — bash scripts/node-bootstrap.sh --stage $STAGE (NVSHMEM wheel), apt-get install -y libopenmpi-dev, or set MPK_NVSHMEM_INC/LIB, MPK_MPI_INC/LIB"; fi
fi

# 6b. the rank cache outside the snapshot: --model inside W4A8_LOCAL_DIR doubled /workspace/src (476 -> 968 GB)
if (( MULTI )); then
  cache=$(realpath -m "${RANK_CACHE:-$MODEL_DIR/rank-cache}")
  if [ -z "${W4A8_LOCAL_DIR:-}" ]; then row FAIL snapshot "W4A8_LOCAL_DIR unset: the stage links the snapshot — export W4A8_LOCAL_DIR=/workspace/src"
  else
    snap=$(realpath -m "$W4A8_LOCAL_DIR")
    if [[ "$cache" == "$snap" || "$cache" == "$snap"/* ]]; then
      row FAIL snapshot "RANK_CACHE $cache is inside W4A8_LOCAL_DIR $snap — RANK_CACHE=/workspace/rank-cache, the bench's --model"
    else row OK snapshot "rank cache $cache, snapshot $snap: apart"; fi
  fi
fi

# 6c. host memory for the Engram tables (four): one copy per node, page-locked for the device (engram_host,
# docs/reports/engram-host-resident.md), so it needs that much free RAM. Margin: 10% of the tables, for the rank
# processes and the page cache around them. Not ulimit -l: cudaHostRegister pins through the nvidia driver, and
# 2.5 GiB registered and read from the device under ulimit -l 8192 on the desktop's 4070 Ti (2026-10-27).
if [ "$STAGE" = four ]; then
  tables=$(cd "$REPO" && "$PY" -m superinfer.mpk.adapters.mirage.engram_host --world 4 \
             --config "$REPO/tests/server/models/checkpoints/deepseek_v4_1/config.json" 2>/dev/null \
           | sed -n 's/^ENGRAM-TABLES [0-9]* layers, world [0-9]*: \([0-9,]*\) B .*/\1/p' | tr -d ,)
  if [ -z "$tables" ]; then row FAIL host-memory "engram_host printed no ENGRAM-TABLES line — bash scripts/node-bootstrap.sh"
  else
    need=$(( tables + tables / 10 ))
    avail=$(( $(awk '/^MemAvailable:/ {printf "%.0f\n", $2}' "${MEMINFO:-/proc/meminfo}") * 1024 ))
    nums="Engram tables $tables B + 10% = $need B pinned; MemAvailable $avail B"
    if (( avail >= need )); then row OK host-memory "$nums"
    else row FAIL host-memory "$nums — a node with >= $(( need / 1000000000 + 1 )) GB free RAM"; fi
  fi
fi

# 7. the cards: count, SM90, HBM (and the all-to-all NVLink fabric for four and eight)
gpus=$(nvidia-smi --query-gpu=compute_cap,memory.total --format=csv,noheader,nounits 2>/dev/null)
count=$(grep -c . <<< "$gpus")
bad=$(awk -F', *' '$1 != "9.0" || $2 < 133514 {print NR-1}' <<< "$gpus" | tr '\n' ' ')
if [ "$count" = "$CARDS" ] && [ -z "$bad" ]; then row OK gpus "$count x sm90, >= 133,514 MiB each"
else row FAIL gpus "$count visible (need $CARDS), not sm90/140 GB: ${bad:-none} — wrong instance, destroy it"; fi
if (( MULTI )); then
  # GPU rows and the first CARDS columns only: the columns after them are CPU/NUMA affinity
  topo=$(nvidia-smi topo -m 2>/dev/null)
  links=$(awk -v c="$CARDS" '/^GPU[0-9]+[ \t]/ {for (i = 2; i <= c + 1; i++) if ($i != "X" && $i !~ /^NV[0-9]+$/) bad++; n++} END {print n + 0, bad + 0}' <<< "$topo")
  # the GPU-to-GPU block of the matrix on one line, so a summary that keeps only the verdict shows the host's fabric
  matrix=$(awk -v c="$CARDS" '/^GPU[0-9]+[ \t]/ {printf "%s%s", sep, $1; for (i = 2; i <= c + 1; i++) printf " %s", $i; sep = " | "}' <<< "$topo")
  if [ "$links" = "$CARDS 0" ]; then row OK fabric "all $((CARDS * (CARDS - 1))) peer links NVLink"
  else row FAIL fabric "${links% *} GPU rows, ${links#* } peer links not NVLink: ${matrix:-no topo matrix} — wrong instance, destroy it"; fi
fi

# 8. the source revision the report will carry
sha=$(head -n1 SOURCE_REVISION 2>/dev/null || git rev-parse HEAD 2>/dev/null)
if [[ "$sha" =~ ^[0-9a-f]{40}$ ]]; then row OK source "$sha"
else row FAIL source "no SOURCE_REVISION and no git HEAD — ship scripts/package-source.sh's archive"; fi

# 9. after the build: core.so is in the package, and the libz3 it links is shipped beside it and imported by python
if (( BUILT )); then
  core=$(ls "$RT"/_native/core.cpython-*.so 2>/dev/null | head -n1)
  z3v=$("$PY" -c 'import z3; print(z3.get_version_string())' 2>/dev/null)
  if [ -z "$core" ]; then row FAIL core "no $RT/_native/core.cpython-*.so — bash scripts/build-mirage-native.sh, then check its install step ran"
  else
    linked=$(LC_ALL=C grep -aoE 'libz3\.so\.[0-9]+\.[0-9]+' "$core" | head -n1)
    if [ -z "$linked" ]; then row FAIL core "$core names no libz3.so.X.Y — rebuild: bash scripts/build-mirage-native.sh"
    elif [ ! -e "$RT/_native/lib/$linked" ]; then row FAIL core "$core links $linked, absent from $RT/_native/lib — bash scripts/build-mirage-native.sh"
    elif [[ "${z3v:-none}" != "${linked#libz3.so.}".* ]]; then
      row FAIL core "$core links $linked, python imports z3 ${z3v:-none} — uv pip install z3-solver==${linked#libz3.so.}.0.0"
    else row OK core "$(basename "$core") links $linked, shipped in _native/lib; python z3 $z3v"; fi
  fi
fi

if [ "$FAIL" = 0 ]; then echo "PREFLIGHT-NODE $STAGE: PASS"; exit 0; fi
echo "PREFLIGHT-NODE $STAGE: FAIL $(printf '%s; ' "${FAILED[@]}" | sed 's/; $//')"
exit 1
