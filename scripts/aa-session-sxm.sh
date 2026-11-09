#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One command for the AA session on 4x H200 SXM: rent, set up, serve, run the task
# suite, the AA sweep and the agentic replay, pull evidence, and guarantee the
# instance is destroyed.
#
# The session is PLAN.md's A + B on one node. Steps, in order:
#   0. offer: 4x H200 SXM, SM90, driver >= 580, not CN, disk >= --disk
#   1. setup: base packages, runtime_venv.sh, node_check.sh --overlay -> ALIGN-NODE PASS,
#      pandas, weight download + sha256 check against the Hub's LFS oids
#   2. serve (production recipe: standard rejection)
#   3. benchsuite: run_suite.py on the integration suite
#   4. sweep: tools/sweep/run_plan.py (it starts its own servers on port 8000)
#   5. replay: tools/benchsuite/replay_traces.py
# Every step's exit code is checked; a failure stops the session and still pulls
# evidence.
#
# Cleanup is guaranteed on success, failure, timeout and interruption:
#   - a local watchdog destroys the instance at --max-min;
#   - trap EXIT/INT/TERM destroys it and then checks `vastai show instances`;
#   - on the box, `timeout` bounds the run and the instance-scoped
#     CONTAINER_API_KEY stops compute billing as the backstop;
#   - the last line is CLEANUP: DESTROYED or CLEANUP: LEAKED, and LEAKED exits 5.
#
# CPU only until --yes: without it, and always with --dry-run, this script prints
# the exact vastai commands and the cost estimate and exits without calling vastai.

set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
DEFAULT_IMAGE="nvidia/cuda:12.8.1-base-ubuntu24.04"

DRY_RUN=0
CONFIRM=0
PRINT_REMOTE=0
MAX_MIN=360
ASSUME_DPH=29.39
DISK_GB=700
IMAGE=$DEFAULT_IMAGE
SSH_KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519.pub}
OUT_ROOT=${SUPERINFER_LOGS:-$HOME/superinfer-logs}
NOTIFY=0
PACK=
RUN_ID=""
TOKENIZER=${AA_TOKENIZER:-$HOME/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json}
SUITE_CONCURRENCY=1
SUITE_AA_SPEED=""
REPLAY_CONCURRENCY=8
REPLAY_DEADLINE_MIN=45

usage() {
  cat <<'EOF'
usage: scripts/aa-session-sxm.sh [options]

  --dry-run             print every command and the cost; never call vastai
  --print-remote        print only the generated remote script; never call vastai
  --yes                 actually rent (offers search, create, run, destroy)
  --max-min N           hard destroy after N minutes (default 360)
  --assume-dph N        $/h for the up-front estimate (default 29.39; the search
                        price replaces it when --yes runs)
  --disk GB             instance disk (default 700; weights are 475 GiB)
  --image REF           container image (default nvidia/cuda:12.8.1-base-ubuntu24.04)
  --run-id ID           run directory name (default aa-session-<UTC timestamp>)
  --out-dir DIR         where evidence is pulled (default ~/superinfer-logs)
  --ssh-key PATH        public key to attach (default ~/.ssh/id_ed25519.pub)
  --tokenizer PATH      replay tokenizer to upload (default
                        ~/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json)
  --suite-concurrency N task-suite concurrency (default 1)
  --suite-aa-speed N    pass --aa-output-speed N to run_suite.py (default unset:
                        the derived time prints NOT-AA)
  --replay-concurrency N  replay session concurrency (default 8)
  --replay-deadline-min N whole-run replay deadline (default 45)
  --notify              start the progress notifier even without a webhook (stdout)
  --pack PATH           upload a prebuilt pack_overlay.sh tarball instead of packing
                        here (pack_overlay.sh needs GNU tools; build it in Linux)
EOF
}

die() {
  echo "AA-SESSION FAIL: $*" >&2
  exit 1
}

while (($#)); do
  case $1 in
    --dry-run) DRY_RUN=1 ;;
    --print-remote) PRINT_REMOTE=1 ;;
    --yes) CONFIRM=1 ;;
    --max-min) MAX_MIN=${2:?}; shift ;;
    --assume-dph) ASSUME_DPH=${2:?}; shift ;;
    --disk) DISK_GB=${2:?}; shift ;;
    --image) IMAGE=${2:?}; shift ;;
    --run-id) RUN_ID=${2:?}; shift ;;
    --out-dir) OUT_ROOT=${2:?}; shift ;;
    --ssh-key) SSH_KEY=${2:?}; shift ;;
    --tokenizer) TOKENIZER=${2:?}; shift ;;
    --suite-concurrency) SUITE_CONCURRENCY=${2:?}; shift ;;
    --suite-aa-speed) SUITE_AA_SPEED=${2:?}; shift ;;
    --replay-concurrency) REPLAY_CONCURRENCY=${2:?}; shift ;;
    --replay-deadline-min) REPLAY_DEADLINE_MIN=${2:?}; shift ;;
    --notify) NOTIFY=1 ;;
    --pack) PACK=${2:?}; shift ;;
    -h | --help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
[ -z "$PACK" ] || [ -f "$PACK" ] || { echo "no such pack: $PACK" >&2; exit 2; }

case $MAX_MIN in '' | *[!0-9]*) die "--max-min must be a positive integer" ;; esac
[ "$MAX_MIN" -ge 20 ] || die "--max-min must be at least 20"
case $DISK_GB in '' | *[!0-9]*) die "--disk must be a positive integer" ;; esac
python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)' "$ASSUME_DPH" ||
  die "--assume-dph must be positive"
[ -z "$SUITE_AA_SPEED" ] ||
  python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)' "$SUITE_AA_SPEED" ||
  die "--suite-aa-speed must be positive"
python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)' "$REPLAY_DEADLINE_MIN" ||
  die "--replay-deadline-min must be positive"

# The model identity comes from the pin, not from this script.
pin() { grep -m1 -E "^[[:space:]]*$1:" "$ROOT/superinfer/pins.yaml" |
  sed -E "s/^[[:space:]]*$1:[[:space:]]*//; s/[[:space:]]*#.*//; s/[[:space:]]+$//"; }
MODEL_ID=$(pin id)
MODEL_REV=$(pin revision)
[ -n "$MODEL_ID" ] && [ -n "$MODEL_REV" ] || die "cannot read the model id/revision from superinfer/pins.yaml"

if [ -z "$RUN_ID" ]; then
  RUN_ID="aa-session-$(date -u +%Y%m%d-%H%M%S)"
fi
OUT="$OUT_ROOT/$RUN_ID"
GIT_SHA=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo HEAD)
RUN_STARTED_AT="$(date +%s)"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/aa-session.XXXXXX")
REMOTE_SCRIPT="$TMP/run-remote.sh"
FILTER_PY="$TMP/filter-offers.py"

CREATED=0
DESTROYED=0
WATCHDOG_PID=""
NOTIFY_PID=""
INSTANCE_ID=""

# Test seams: all are ignored unless set, and none change the default schedule.
POLL_SECONDS=${AA_POLL_SECONDS:-20}
WATCHDOG_SECONDS=${AA_WATCHDOG_SECONDS:-$((MAX_MIN * 60))}
DEADLINE_SECONDS=${AA_DEADLINE_SECONDS:-$(((MAX_MIN - 2) * 60))}
SSH_URL_RETRIES=${AA_SSH_URL_RETRIES:-90}
SSH_URL_WAIT=${AA_SSH_URL_WAIT:-10}
SSH_READY_RETRIES=${AA_SSH_READY_RETRIES:-60}
SSH_READY_WAIT=${AA_SSH_READY_WAIT:-10}

still_listed() {
  vastai show instances --raw 2>/dev/null | python3 -c '
import json
import sys

try:
    rows = json.load(sys.stdin)
except Exception:
    sys.exit(2)
print("yes" if any(str(row.get("id")) == sys.argv[1] for row in rows) else "no")
' "$INSTANCE_ID"
}

check_gone() {
  local listed i
  for i in 1 2 3; do
    listed=$(still_listed || true)
    if [ "$listed" = "no" ]; then
      DESTROYED=1
            echo "CLEANUP: DESTROYED instance=$INSTANCE_ID"
      return 0
    fi
    sleep 2
  done
  DESTROYED=0
  echo "CLEANUP: LEAKED instance=$INSTANCE_ID (still listed: ${listed:-unknown})" >&2
  return 1
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  set +e
  if [ -n "$NOTIFY_PID" ]; then
    kill "$NOTIFY_PID" 2>/dev/null || true
    wait "$NOTIFY_PID" 2>/dev/null || true
  fi
  # Dry-run and --print-remote never rent, so they must not print a CLEANUP line
  # (stdout may be redirected to the remote-script file).
  if [ "$CONFIRM" = 1 ] || [ "$CREATED" = 1 ]; then
    if [ "$CREATED" = 1 ] && [ "$DESTROYED" = 0 ]; then
      printf '+ vastai destroy instance %s -y (cleanup)\n' "$INSTANCE_ID"
      if vastai destroy instance "$INSTANCE_ID" -y; then
        : # the show-instances check below decides DESTROYED vs LEAKED
      else
        echo "DESTROY: command failed; checking the listing" >&2
      fi
      check_gone || rc=5
    elif [ "$CREATED" = 1 ] && [ "$DESTROYED" = 1 ]; then
      echo "CLEANUP: DESTROYED instance=$INSTANCE_ID"
    else
      echo "CLEANUP: NO-INSTANCE"
    fi
  fi
  if [ -n "$WATCHDOG_PID" ] && { [ "$DESTROYED" = 1 ] || [ "$CREATED" = 0 ]; }; then
    kill "$WATCHDOG_PID" 2>/dev/null || true
  fi
  rm -rf "$TMP"
  exit "$rc"
}
trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

note() {
  mkdir -p "$OUT"
  printf 'RUN: %s at %s\n' "$*" "$(date -u +%FT%TZ)" >>"$OUT/progress.log"
}

cost_line() {
  python3 - "$1" "$MAX_MIN" <<'PY'
import sys

dph, minutes = float(sys.argv[1]), float(sys.argv[2])
print(
    f"COST-ESTIMATE: ${dph:.2f}/h x {minutes / 60:.2f}h (hard cap {minutes:.0f}m) "
    f"= ${dph * minutes / 60:.2f}; the planned session is ~292 min"
)
PY
}

cat >"$FILTER_PY" <<'PY'
import json
import sys

disk_gb = float(sys.argv[2])


def major(value):
    try:
        return int(str(value).split(".")[0])
    except (TypeError, ValueError):
        return -1


def compute_cap(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number / 100.0 if number > 100 else number


with open(sys.argv[1]) as handle:
    rows = json.load(handle)

ok = [
    row
    for row in rows
    if int(row.get("num_gpus", 0)) == 4
    and "H200" in str(row.get("gpu_name", "")).upper()
    and "SXM" in str(row.get("gpu_name", "")).upper()
    and "NVL" not in str(row.get("gpu_name", "")).upper()
    and major(row.get("driver_version")) >= 580
    and compute_cap(row.get("compute_cap")) >= 9.0
    and str(row.get("geolocation", "")).strip().upper() != "CN"
    and row.get("rentable", True)
    and float(row.get("disk_space", 0) or 0) >= disk_gb
]
ok.sort(key=lambda row: float(row["dph_total"]))
if not ok:
    sys.exit(1)
offer = ok[0]
print(
    "|".join(
        [
            str(offer.get("id", offer.get("offer_id"))),
            f'{float(offer["dph_total"]):.4f}',
            str(offer.get("gpu_name")),
            f'driver={offer.get("driver_version")}',
            f'disk={offer.get("disk_space")}',
        ]
    )
)
PY

# --------------------------------------------------------------------------
# The remote script. It is generated here so --dry-run can print the exact text.
cat >"$REMOTE_SCRIPT" <<REMOTE
#!/usr/bin/env bash
# Runs on the 4x H200 node. Everything except the setup commands is pinned in the
# uploaded pack. AA_SKIP_SETUP/AA_SKIP_WEIGHTS/AA_SERVE_CMD are rehearsal seams.
set -euo pipefail
RUN_ID=\${1:?run id}
GIT_SHA=\${2:?git sha}
MODEL_ID=\${AA_MODEL_ID:?}
MODEL_REV=\${AA_MODEL_REV:?}
REPO=\${AA_REPO:-/data/repo}
OUTROOT=\${AA_OUT:-/data/tmp}
EVIDENCE=\${AA_EVIDENCE:-/data/evidence}
PORT=\${AA_PORT:-8000}
HF_HOME_DIR=\${AA_HF_HOME:-/data/hf}
SUITE_CONCURRENCY=\${AA_SUITE_CONCURRENCY:-1}
SUITE_AA_SPEED=\${AA_SUITE_AA_SPEED:-}
REPLAY_CONCURRENCY=\${AA_REPLAY_CONCURRENCY:-8}
REPLAY_DEADLINE_MIN=\${AA_REPLAY_DEADLINE_MIN:-45}
TOKENIZER_FILE=\${AA_TOKENIZER_FILE:-/data/tokenizer.json}
export TMPDIR=\${AA_TMPDIR:-/data/tmp}
export DEBIAN_FRONTEND=noninteractive
export HF_HOME="\$HF_HOME_DIR"
mkdir -p "\$TMPDIR" "\$OUTROOT" "\$EVIDENCE"
cd "\$REPO"

# The on-box backstop uses Vast's instance-scoped key, never the account key.
stop_onbox() {
  local cid ckey
  cid=\${CONTAINER_ID:-}
  if [ -z "\$cid" ] && [ -r /root/.vast_containerlabel ]; then
    cid=\$(sed 's/^C\.//' /root/.vast_containerlabel)
  fi
  ckey=\${CONTAINER_API_KEY:-\${VAST_CONTAINER_API_KEY:-}}
  if [ -z "\$ckey" ] && [ -r /proc/1/environ ]; then
    ckey=\$(tr '\0' '\n' </proc/1/environ |
      sed -n -e 's/^CONTAINER_API_KEY=//p' -e 's/^VAST_CONTAINER_API_KEY=//p' |
      head -1)
  fi
  if [ -z "\$cid" ] || [ -z "\$ckey" ]; then
    echo "SELF-STOP: SKIP cid=\${cid:-missing} key=\$([ -n "\$ckey" ] && echo present || echo missing)"
    return
  fi
  if [ ! -x /data/venv.dl/uv/uv ]; then
    echo "SELF-STOP: SKIP no uv"
    return
  fi
  if VAST_API_KEY=\$ckey /data/venv.dl/uv/uv tool run vastai stop instance "\$cid"; then
    echo "SELF-STOP: PASS instance=\$cid (compute billing stops; storage continues)"
  else
    echo "SELF-STOP: FAIL instance=\$cid"
  fi
}

SERVE_PID=""
stop_serving() {
  if [ -n "\$SERVE_PID" ]; then
    kill "\$SERVE_PID" 2>/dev/null || true
    for _ in \$(seq 1 20); do
      kill -0 "\$SERVE_PID" 2>/dev/null || break
      sleep 0.5
    done
    kill -9 "\$SERVE_PID" 2>/dev/null || true
    wait "\$SERVE_PID" 2>/dev/null || true
    SERVE_PID=""
  fi
  pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
  pkill -f "vllm serve" 2>/dev/null || true
  for _ in \$(seq 1 60); do
    if ! curl -sf -o /dev/null --max-time 2 "http://127.0.0.1:\$PORT/health" 2>/dev/null; then
      return 0
    fi
    sleep 1
  done
  echo "SERVER: WARN port \$PORT still answering after stop"
}

collect() {
  local rc=\$?
  trap - EXIT TERM INT
  set +e
  stop_serving
  mkdir -p "\$EVIDENCE"
  cp /data/run.log "\$EVIDENCE/run.log" 2>/dev/null
  nvidia-smi >"\$EVIDENCE/nvidia-smi.txt" 2>/dev/null
  cp "\$REPO/superinfer/pins.yaml" "\$EVIDENCE/" 2>/dev/null
  printf '%s\n' "\$GIT_SHA" >"\$EVIDENCE/git-sha.txt"
  for d in suite sweep agentic-replay; do
    [ -d "\$OUTROOT/\$d" ] && cp -r "\$OUTROOT/\$d" "\$EVIDENCE/" 2>/dev/null
  done
  (
    cd "\$EVIDENCE" || exit 1
    sha256sum ./* >sha256.txt 2>/dev/null
  )
  tar czf /data/evidence.tgz -C "\$EVIDENCE" . 2>/dev/null
  sha256sum /data/evidence.tgz >/data/evidence.tgz.sha256 2>/dev/null
  printf '%s\n' "\$rc" >/data/STATUS
  for _ in \$(seq 1 "\${AA_PULLED_TRIES:-60}"); do
    [ -f /data/PULLED ] && break
    sleep "\${AA_PULLED_WAIT:-5}"
  done
  stop_onbox
  exit "\$rc"
}
trap 'exit 143' TERM INT
trap collect EXIT

echo "REMOTE: run=\$RUN_ID git=\$GIT_SHA model=\$MODEL_ID@\$MODEL_REV start \$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python3 --version

if [ "\${AA_SKIP_SETUP:-0}" != 1 ]; then
  apt-get update -qq
  apt-get install -y -qq python3 python3.12-dev gcc libc6-dev curl ca-certificates git
  if [ ! -x /data/venv.dl/uv/uv ]; then
    curl -LsSf https://astral.sh/uv/install.sh |
      env UV_INSTALL_DIR=/data/venv.dl/uv UV_NO_MODIFY_PATH=1 sh
  fi
  superinfer/align/runtime_venv.sh /data/venv
  /data/venv.dl/uv/uv pip install -q --python /data/venv/bin/python pandas
  if /data/venv.dl/uv/uv tool install --quiet vastai 2>/dev/null; then
    :
  else
    echo "SELF-STOP: vastai install failed (local destroy remains)"
  fi
fi
VENV_PY=\${VENV_PY:-/data/venv/bin/python}
[ -x "\$VENV_PY" ] || VENV_PY=\$(command -v python3)
VENV_BIN=\$(dirname "\$VENV_PY")
export VENV_PY
export PATH="\$VENV_BIN:\$PATH"

run_step() {
  local name=\$1 rc=0
  shift
  echo "STEP: \$name start \$(date -u +%FT%TZ)"
  "\$@" 2>&1 | tee "\$EVIDENCE/\$name.log" || rc=\$?
  if [ "\$rc" -ne 0 ]; then
    echo "STEP: \$name FAIL rc=\$rc"
    return "\$rc"
  fi
  echo "STEP: \$name PASS"
}

start_serving() {
  if [ -n "\${AA_SERVE_CMD:-}" ]; then
    bash -c "\$AA_SERVE_CMD" >"\$EVIDENCE/serve.log" 2>&1 &
  else
    HF_HUB_OFFLINE=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 \
      PYTHONUNBUFFERED=1 "\$VENV_BIN/vllm" serve "\$MODEL_ID" \\
      --revision "\$MODEL_REV" --host 0.0.0.0 --port "\$PORT" \\
      --served-model-name "\$MODEL_ID" --tensor-parallel-size 4 --language-model-only \\
      --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \\
      --reasoning-parser deepseek_v41 --engram-config '{"cpu_offload":true}' \\
      --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"standard","enable_adaptive_verification":false}' \\
      --max-model-len 1048576 --max-cudagraph-capture-size 64 --max-num-batched-tokens 4096 \\
      --max-num-seqs 16 --safetensors-load-strategy prefetch --disable-uvicorn-access-log \\
      --additional-config '{"decode_backend":"latency_specialized"}' \\
      >>"\$EVIDENCE/serve.log" 2>&1 &
  fi
  SERVE_PID=\$!
  for _ in \$(seq 1 \${AA_HEALTH_TRIES:-720}); do
    if curl -sf -o /dev/null --max-time 2 "http://127.0.0.1:\$PORT/health" 2>/dev/null; then
      echo "serve: ready pid=\$SERVE_PID"
      return 0
    fi
    if ! kill -0 "\$SERVE_PID" 2>/dev/null; then
      echo "serve: died; see \$EVIDENCE/serve.log"
      return 1
    fi
    sleep 5
  done
  echo "serve: health timeout"
  return 1
}

# Direct (non-pipeline) execution: a function's variables such as SERVE_PID must
# survive, so this must not run inside a subshell.
start_or_die() {
  local name=\$1 rc=0
  shift
  echo "STEP: \$name start \$(date -u +%FT%TZ)"
  "\$@" || rc=\$?
  if [ "\$rc" -ne 0 ]; then
    echo "STEP: \$name FAIL rc=\$rc"
    tail -n 40 "\$EVIDENCE/serve.log" 2>/dev/null
    exit "\$rc"
  fi
  echo "STEP: \$name PASS"
}

run_step node_check bash superinfer/align/node_check.sh --overlay
grep -q '^ALIGN-NODE PASS' "\$EVIDENCE/node_check.log" ||
  { echo "STEP: node_check FAIL reason=no-align-node-pass"; exit 1; }

if [ "\${AA_SKIP_WEIGHTS:-0}" = 1 ]; then
  echo "WEIGHTS-HASH: SKIPPED (rehearsal)"
else
  cat >/data/weights_check.py <<'PY'
import hashlib
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

repo, revision, home = sys.argv[1], sys.argv[2], sys.argv[3]
os.environ.setdefault("HF_HOME", home)
path = Path(snapshot_download(repo_id=repo, revision=revision, max_workers=32))
info = HfApi().model_info(repo, revision=revision, files_metadata=True)
expected = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs is not None}
if not expected:
    print("WEIGHTS-HASH: FAIL reason=no-lfs-metadata")
    sys.exit(1)
bad = []
checked = 0
for rel, want in sorted(expected.items()):
    target = path / rel
    if not target.is_file():
        bad.append((rel, "missing"))
        continue
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    checked += 1
    if digest.hexdigest() != want:
        bad.append((rel, "mismatch"))
print(f"WEIGHTS-HASH: path={path} lfs_files={len(expected)} checked={checked} bad={len(bad)}")
for rel, why in bad[:10]:
    print(f"WEIGHTS-HASH: BAD {rel} {why}")
if bad:
    print("WEIGHTS-HASH: FAIL")
    sys.exit(1)
Path("/data/model-path").write_text(str(path) + "\n")
print("WEIGHTS-HASH: PASS")
PY
  run_step weights "\$VENV_PY" /data/weights_check.py "\$MODEL_ID" "\$MODEL_REV" "\$HF_HOME_DIR"
  grep -q '^WEIGHTS-HASH: PASS' "\$EVIDENCE/weights.log" ||
    { echo "STEP: weights FAIL reason=no-pass"; exit 1; }
fi

start_or_die serve start_serving

AA_SUITE_SPEED_ARGS=""
[ -z "\$SUITE_AA_SPEED" ] || AA_SUITE_SPEED_ARGS="--aa-output-speed \$SUITE_AA_SPEED"
# TODO(aa/metrics, superinfer-45): when run_suite.py lands --profile aa,
# --concurrency 1,10 and --price-profile deepseek-v4.1-flash-1017, replace the
# flags below with those; the suite minutes are then priced per concurrency 1
# and 10. Until then this runs the current single-concurrency interface.
run_step suite "\$VENV_PY" tools/benchsuite/run_suite.py \\
  --suite tools/benchsuite/suite.json --url "http://127.0.0.1:\$PORT" \\
  --model "\$MODEL_ID" --out "\$OUTROOT/suite" --concurrency "\$SUITE_CONCURRENCY" \\
  \$AA_SUITE_SPEED_ARGS
grep -q '^SUITE: ' "\$EVIDENCE/suite.log" ||
  { echo "STEP: suite FAIL reason=no-SUITE-line"; exit 1; }

# Teardown ownership: the launcher owns destroy. The sweep's own self_destruct
# is an instance-scoped stop, so it is disabled in a plan copy for this run;
# no VAST_INSTANCE_ID filtering is needed. The sweep starts and stops its own
# servers on port 8000, so ours must be down first.
stop_serving
"\$VENV_PY" - "\$REPO/tools/sweep/plan.json" "\$OUTROOT/sweep-plan.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    plan = json.load(handle)
plan["self_destruct"] = False
with open(sys.argv[2], "w") as handle:
    json.dump(plan, handle, indent=2)
print("SWEEP-PLAN: self_destruct=false (launcher owns teardown)")
PY
run_step sweep "\$VENV_PY" tools/sweep/run_plan.py \\
  --plan "\$OUTROOT/sweep-plan.json" --out "\$OUTROOT/sweep"
# The exit code above is the primary gate: the driver exits nonzero on a sweep
# failure, a FAIL/NOT-AA cell, an extra failure, a budget stop, a stale result
# dir or a failed self-destruct. The line checks are secondary evidence.
grep -q '^SWEEP-RUN: PASS' "\$EVIDENCE/sweep.log" ||
  { echo "STEP: sweep FAIL reason=no-SWEEP-RUN-PASS"; exit 1; }
grep -q '^AA-CELL: ' "\$EVIDENCE/sweep.log" ||
  { echo "STEP: sweep FAIL reason=no-AA-CELL"; exit 1; }

stop_serving
start_or_die serve2 start_serving
REPLAY_VERIFY_ARGS=""
if [ -f "\$TOKENIZER_FILE" ]; then
  REPLAY_VERIFY_ARGS="--tokenizer \$TOKENIZER_FILE"
else
  REPLAY_VERIFY_ARGS="--no-verify"
  echo "REPLAY-VERIFY: SKIPPED reason=no-tokenizer-file"
fi
run_step replay "\$VENV_PY" tools/benchsuite/replay_traces.py \\
  --mode closed-loop --deadline-min "\$REPLAY_DEADLINE_MIN" \\
  --price-profile deepseek-v4.1-flash-1017 \\
  --url "http://127.0.0.1:\$PORT" --model "\$MODEL_ID" \\
  --out "\$OUTROOT/agentic-replay" --concurrency "\$REPLAY_CONCURRENCY" \\
  \$REPLAY_VERIFY_ARGS
grep -q '^AA-V3: ' "\$EVIDENCE/replay.log" ||
  { echo "STEP: replay FAIL reason=no-AA-V3-line"; exit 1; }
if ! "\$VENV_PY" - "\$OUTROOT/agentic-replay/summary.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    summary = json.load(handle)
rate = summary.get("endpoint_error_rate")
print(
    f"REPLAY-GATE: endpoint_error_rate={rate} "
    f"failed_sessions={summary.get('failed_sessions')}"
)
sys.exit(0 if rate is not None and rate <= 0.01 else 1)
PY
then
  echo "STEP: replay FAIL reason=endpoint_error_rate"
  exit 1
fi

stop_serving
echo "REMOTE: DONE \$(date -u +%FT%TZ)"
REMOTE
chmod +x "$REMOTE_SCRIPT"

print_plan() {
  local dph=$1
  printf 'PLAN: run=%s out=%s model=%s@%s max_min=%s disk=%sGB image=%s\n' \
    "$RUN_ID" "$OUT" "$MODEL_ID" "$MODEL_REV" "$MAX_MIN" "$DISK_GB" "$IMAGE"
  printf 'NOTIFIER: hourly + start/exit (SUPERINFER_NOTIFY_WEBHOOK or --notify); SUPERINFER_RUN_STARTED_AT=%s\n' "$RUN_STARTED_AT"
  printf 'RESIDUAL-RISK: if this host dies mid-run, the box self-stops after the evidence grace (GPU billing stops; storage keeps billing until you destroy it). If CONTAINER_API_KEY/CONTAINER_ID are unavailable, destroy it by hand.\n'
  cost_line "$dph"
  cat <<EOF
+ vastai search offers 'gpu_name=H200 SXM rentable=true driver_version>=580.0.0' -o dph_total --raw >$TMP/offers.json
+ python3 $FILTER_PY $TMP/offers.json $DISK_GB   # 4 GPUs, SXM, SM90, driver >= 580, not CN, disk >= $DISK_GB GB
+ vastai show user --raw   # credit must cover dph x hard cap
+ vastai create instance "\$OFFER_ID" --image $IMAGE --disk $DISK_GB --ssh --direct --label $RUN_ID --raw
+ vastai attach ssh "\$INSTANCE_ID" "\$(cat $SSH_KEY)"
+ vastai ssh-url "\$INSTANCE_ID"   # -> ssh://root@HOST:PORT
+ (notifier) SUPERINFER_RUN_STARTED_AT=$RUN_STARTED_AT python3 $ROOT/tools/notify/run_notify.py --run-dir $OUT --price-per-hour \$OFFER_DPH --budget-min $MAX_MIN --ready-file $OUT/notify.ready &
+ (background) sleep $MAX_MIN*60; vastai destroy instance "\$INSTANCE_ID" -y   # local watchdog
+ bash $ROOT/superinfer/align/pack_overlay.sh HEAD $TMP/pack.tgz   # or --pack
+ git archive HEAD tools/benchsuite tools/sweep tools/notify -> $TMP/tools.tgz
+ ssh -p \$PORT root@\$HOST 'mkdir -p /data/repo /data/hf /data/tmp /data/evidence'
+ scp -P \$PORT $TMP/pack.tgz $TMP/tools.tgz $TOKENIZER root@\$HOST:/data/
+ ssh -p \$PORT root@\$HOST 'tar -xzf /data/pack.tgz -C /data/repo; tar -xzf /data/tools.tgz -C /data/repo'
+ scp -P \$PORT $REMOTE_SCRIPT root@\$HOST:/data/run-remote.sh
+ ssh -p \$PORT root@\$HOST "nohup timeout $((MAX_MIN - 5))m bash /data/run-remote.sh $RUN_ID $GIT_SHA </dev/null >/data/run.log 2>&1 &"
+ (poll) ssh -p \$PORT root@\$HOST 'cat /data/STATUS'; tail -n 200 /data/run.log
+ scp -P \$PORT root@\$HOST:/data/evidence.tgz $OUT/evidence.tgz; scp -r ...:/data/evidence $OUT/evidence
+ ssh -p \$PORT root@\$HOST 'touch /data/PULLED'
+ (on box) VAST_API_KEY=\$CONTAINER_API_KEY uv tool run vastai stop instance \$CONTAINER_ID   # after PULLED or a 5m grace; the launcher owns destroy and disables the sweep self_destruct
+ vastai destroy instance "\$INSTANCE_ID" -y
+ vastai show instances --raw   # -> CLEANUP: DESTROYED | LEAKED
EOF
  printf 'FILTER-SCRIPT-BEGIN\n'
  cat "$FILTER_PY"
  printf 'FILTER-SCRIPT-END\nREMOTE-SCRIPT-BEGIN\n'
  cat "$REMOTE_SCRIPT"
  printf 'REMOTE-SCRIPT-END\n'
}

if [ "$PRINT_REMOTE" = 1 ]; then
  cat "$REMOTE_SCRIPT"
  exit 0
fi

print_plan "$ASSUME_DPH"
if [ "$DRY_RUN" = 1 ]; then
  echo "DRY-RUN: no vastai call, no instance, no spend"
  exit 0
fi
if [ "$CONFIRM" != 1 ]; then
  echo "REFUSED: pass --yes to rent (cost estimate above); nothing was called"
  exit 0
fi

# ---------------------------------------------------------------- real run (--yes)
for tool in vastai ssh scp git python3 tar; do
  command -v "$tool" >/dev/null || die "missing tool: $tool"
done
[ -f "$SSH_KEY" ] || die "SSH public key not found: $SSH_KEY"
[ -f "$TOKENIZER" ] || echo "WARN: no tokenizer at $TOKENIZER; the replay will run with --no-verify"
mkdir -p "$OUT"

printf '+ vastai search offers ...\n'
vastai search offers 'gpu_name=H200 SXM rentable=true driver_version>=580.0.0' \
  -o dph_total --raw >"$TMP/offers.json"
FILTERED=$(python3 "$FILTER_PY" "$TMP/offers.json" "$DISK_GB") ||
  die "no 4x H200 SXM offer with driver >= 580, disk >= ${DISK_GB} GB outside CN"
IFS='|' read -r OFFER_ID OFFER_DPH OFFER_NAME OFFER_DRIVER OFFER_DISK <<<"$FILTERED"
echo "OFFER: id=$OFFER_ID dph=\$$OFFER_DPH/h gpu=$OFFER_NAME $OFFER_DRIVER $OFFER_DISK"
cost_line "$OFFER_DPH" | tee "$OUT/cost.txt"
note "offer id=$OFFER_ID dph=$OFFER_DPH"

CREDIT=$(vastai show user --raw |
  python3 -c 'import json,sys; print(float(json.load(sys.stdin).get("credit") or 0))')
python3 - "$CREDIT" "$OFFER_DPH" "$MAX_MIN" <<'PY' || die "credit too low for the cap"
import sys

credit, dph, minutes = map(float, sys.argv[1:])
need = dph * minutes / 60
print(f"CREDIT: ${credit:.2f}; cap ${need:.2f}; " + ("OK" if credit >= need else "INSUFFICIENT"))
sys.exit(0 if credit >= need else 1)
PY

if [ -n "${SUPERINFER_NOTIFY_WEBHOOK:-}" ] || [ "$NOTIFY" = 1 ]; then
  rm -f "$OUT/notify.ready"
  printf '+ notifier run-dir=%s price=%s/h budget=%sm\n' "$OUT" "$OFFER_DPH" "$MAX_MIN"
  SUPERINFER_RUN_STARTED_AT="$RUN_STARTED_AT" \
    python3 "$ROOT/tools/notify/run_notify.py" --run-dir "$OUT" \
    --instance "$RUN_ID" --sku "$OFFER_NAME" \
    --price-per-hour "$OFFER_DPH" --budget-min "$MAX_MIN" \
    --ready-file "$OUT/notify.ready" >>"$OUT/notify.out" 2>&1 &
  NOTIFY_PID=$!
  for ((i = 0; i < 100; i++)); do
    [ -f "$OUT/notify.ready" ] && break
    sleep 0.05
  done
fi

printf '+ vastai create instance %s --image %s --disk %s --ssh --direct\n' \
  "$OFFER_ID" "$IMAGE" "$DISK_GB"
CREATE_JSON=$(vastai create instance "$OFFER_ID" --image "$IMAGE" --disk "$DISK_GB" \
  --ssh --direct --label "$RUN_ID" --raw)
printf '%s\n' "$CREATE_JSON" >"$OUT/create.json"
read -r CREATE_OK CREATE_ID <<<"$(python3 -c '
import json
import sys

data = json.load(sys.stdin)
ok = "true" if data.get("success", True) else "false"
print(ok, data.get("new_contract") or data.get("instance_id") or "")
' <<<"$CREATE_JSON")"
# success:false can still bill storage; keep the id so cleanup destroys it.
if [ -n "$CREATE_ID" ]; then
  INSTANCE_ID=$CREATE_ID
  CREATED=1
fi
if [ "$CREATE_OK" != "true" ] || [ -z "$CREATE_ID" ]; then
  die "create failed (success=$CREATE_OK); cleanup destroys any instance"
fi
echo "INSTANCE: id=$INSTANCE_ID"
note "instance=$INSTANCE_ID created"

(
  sleep "$WATCHDOG_SECONDS"
  printf 'WATCHDOG: destroy instance=%s at %s\n' "$INSTANCE_ID" "$(date -u +%FT%TZ)"
  vastai destroy instance "$INSTANCE_ID" -y
) >>"$OUT/local.log" 2>&1 &
WATCHDOG_PID=$!
disown "$WATCHDOG_PID" 2>/dev/null || true
echo "WATCHDOG: pid=$WATCHDOG_PID hard destroy at ${MAX_MIN}m"

printf '+ vastai attach ssh %s <public key>\n' "$INSTANCE_ID"
vastai attach ssh "$INSTANCE_ID" "$(cat "$SSH_KEY")"

SSH_OPTS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
  -o ConnectTimeout=10 -o ServerAliveInterval=30)
SCP_OPTS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
  -o ConnectTimeout=10)

URL=""
for ((i = 0; i < SSH_URL_RETRIES; i++)); do
  URL=$(vastai ssh-url "$INSTANCE_ID" 2>/dev/null || true)
  case "$URL" in
    ssh://*) break ;;
    *) URL="" ;;
  esac
  sleep "$SSH_URL_WAIT"
done
[ -n "$URL" ] || die "no ssh url after the retry budget"
read -r HOST PORT <<<"$(python3 -c \
  'import sys,urllib.parse as u; p=u.urlparse(sys.stdin.read().strip()); print(p.hostname or "", p.port or "")' \
  <<<"$URL")"
PORT=${PORT:-22}
[ -n "$HOST" ] || die "ssh-url returned no host: $URL"
echo "SSH: root@$HOST:$PORT"

ready=0
for ((i = 0; i < SSH_READY_RETRIES; i++)); do
  if ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" true 2>/dev/null; then
    ready=1
    break
  fi
  sleep "$SSH_READY_WAIT"
done
[ "$ready" = 1 ] || die "ssh did not come up"

# The box uses Vast's instance-scoped CONTAINER_API_KEY/CONTAINER_ID; the account
# key never leaves this machine. pack_overlay.sh needs GNU tools, so --pack can
# upload a tarball built in Linux before renting.
if [ -n "$PACK" ]; then
  cp "$PACK" "$TMP/pack.tgz"
else
  bash "$ROOT/superinfer/align/pack_overlay.sh" HEAD "$TMP/pack.tgz"
fi
git -C "$ROOT" archive --format=tar.gz -o "$TMP/tools.tgz" HEAD \
  tools/benchsuite tools/sweep tools/notify
printf '+ scp packs, tokenizer and remote script\n'
ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
  'mkdir -p /data/repo /data/hf /data/tmp /data/evidence'
scp "${SCP_OPTS[@]}" -P "$PORT" "$TMP/pack.tgz" "$TMP/tools.tgz" \
  root@"$HOST":/data/
if [ -f "$TOKENIZER" ]; then
  scp "${SCP_OPTS[@]}" -P "$PORT" "$TOKENIZER" root@"$HOST":/data/tokenizer.json
fi
scp "${SCP_OPTS[@]}" -P "$PORT" "$REMOTE_SCRIPT" root@"$HOST":/data/run-remote.sh
ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
  'tar -xzf /data/pack.tgz -C /data/repo && tar -xzf /data/tools.tgz -C /data/repo'

printf '+ ssh launch (nohup, timeout %sm)\n' "$((MAX_MIN - 5))"
ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
  "AA_MODEL_ID='$MODEL_ID' AA_MODEL_REV='$MODEL_REV' AA_SUITE_CONCURRENCY='$SUITE_CONCURRENCY' AA_SUITE_AA_SPEED='$SUITE_AA_SPEED' AA_REPLAY_CONCURRENCY='$REPLAY_CONCURRENCY' AA_REPLAY_DEADLINE_MIN='$REPLAY_DEADLINE_MIN' nohup timeout $((MAX_MIN - 5))m bash /data/run-remote.sh '$RUN_ID' '$GIT_SHA' </dev/null >/data/run.log 2>&1 & echo STARTED"
note "remote launched"

DEADLINE=$(($(date +%s) + DEADLINE_SECONDS))
STATUS=""
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  STATUS=$(ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
    'cat /data/STATUS 2>/dev/null || true' 2>/dev/null || true)
  ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
    'tail -n 200 /data/run.log 2>/dev/null' >"$OUT/remote.log" 2>/dev/null || true
  [ -n "$STATUS" ] && break
  sleep "$POLL_SECONDS"
done
echo "REMOTE: status=${STATUS:-timeout}"

mkdir -p "$OUT"
if ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" 'test -f /data/evidence.tgz'; then
  scp "${SCP_OPTS[@]}" -P "$PORT" root@"$HOST":/data/evidence.tgz "$OUT/evidence.tgz"
  scp "${SCP_OPTS[@]}" -P "$PORT" root@"$HOST":/data/evidence.tgz.sha256 \
    "$OUT/evidence.tgz.sha256"
  rm -rf "$OUT/evidence"
  scp "${SCP_OPTS[@]}" -r -P "$PORT" root@"$HOST":/data/evidence "$OUT/evidence"
  REMOTE_SHA=$(cut -d' ' -f1 "$OUT/evidence.tgz.sha256")
  LOCAL_SHA=$(python3 - "$OUT/evidence.tgz" <<'PY'
import hashlib
import sys

digest = hashlib.sha256()
with open(sys.argv[1], "rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
        digest.update(chunk)
print(digest.hexdigest())
PY
)
  if [ "$REMOTE_SHA" = "$LOCAL_SHA" ]; then
    echo "EVIDENCE: $OUT/evidence.tgz sha256=$LOCAL_SHA OK"
  else
    echo "EVIDENCE: sha256 MISMATCH remote=$REMOTE_SHA local=$LOCAL_SHA"
  fi
else
  echo "EVIDENCE: missing (remote produced none)"
fi
ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" 'touch /data/PULLED' 2>/dev/null || true

if [ -f "$OUT/evidence/run.log" ]; then
  cp "$OUT/evidence/run.log" "$OUT/remote.log"
fi
note "remote status=${STATUS:-timeout}"
[ "$STATUS" = "0" ] || die "remote rc=${STATUS:-timeout}; evidence in $OUT"
echo "AA-SESSION-DONE: out=$OUT"
