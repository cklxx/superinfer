#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Prepare the 1x H200 re-time of the Markov shard claim (CLAIMS.md record 2).
#
# One command: find a 1x H200 (driver >= 580, SM90, not CN), build the pinned runtime
# venv, check the bitwise arm (temperatures 0/0.7/1.0/mixed, ties, tail) and that the
# mutant fails, then time rows=1, cold L2, 10 blocks x 20 replays, stock vs
# shard-cublas vs shard-fused. It prints one verdict line:
#
#   MARKOV-RETIME: saving=<us> ci=[<lo>,<hi>] gate=90 -> INCLUDE|EXCLUDE
#
# The saving is record 2 (shard-cublas) minus the 5 x 3.9 us exchange MODEL; the
# post-exchange number is already net (run 25: gross +118.14, net +98.64 us). The
# instance is destroyed at exit; a local watchdog destroys it at --max-min (default 75)
# if this script hangs. The box also stops itself with Vast's instance-scoped
# CONTAINER_API_KEY (docs FAQ: `vastai stop instance $CONTAINER_ID`) after the evidence
# is pulled or after a 5-minute grace, so host death stops GPU billing; storage keeps
# billing until someone destroys the instance by hand. Evidence (logs, nvidia-smi,
# pins, kernel sources, git sha) is tarred remotely, pulled, and checked against its
# sha256.
#
# CPU only until --yes: without it, and always with --dry-run, this script prints the
# exact vastai commands and the cost estimate and exits without calling vastai.

set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# The proven path: a base image where runtime_venv.sh builds the pinned stack. The
# vllm image is opt-in (--pinned-image); memory records it failing to start a
# container while still billing storage.
DEFAULT_IMAGE="nvidia/cuda:12.8.1-base-ubuntu24.04"
PINNED_IMAGE="vllm/vllm-openai:v0.32.0@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34"

DRY_RUN=0
CONFIRM=0
GATE_US=90
MAX_MIN=75
ASSUME_DPH=4.28
IMAGE=$DEFAULT_IMAGE
DISK_GB=40
SSH_KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519.pub}
OUT_ROOT=${SUPERINFER_LOGS:-$HOME/superinfer-logs}
NOTIFY=0
PACK=
RUN_ID=""

usage() {
  cat <<'EOF'
usage: scripts/markov-retime-h200.sh [options]

  --dry-run          print every command and the cost; never call vastai
  --yes              actually rent (offers search, create, run, destroy)
  --gate-us N        INCLUDE when the net saving is >= N us (default 90)
  --max-min N        hard self-destruct after N minutes (default 75)
  --assume-dph N     $/h for the up-front estimate (default 4.28; the search price
                     replaces it when --yes runs)
  --run-id ID        run directory name (default markov-retime-<UTC timestamp>)
  --out-dir DIR      where evidence is pulled (default ~/superinfer-logs)
  --image REF        container image (default nvidia/cuda:12.8.1-base-ubuntu24.04)
  --pinned-image     use the superinfer/pins.yaml vllm image instead (opt-in)
  --disk GB          instance disk (default 40)
  --ssh-key PATH     public key to attach (default ~/.ssh/id_ed25519.pub)
  --notify           start the progress notifier even without a webhook (stdout)
  --pack PATH        upload a prebuilt pack_overlay.sh tarball instead of packing here
                     (pack_overlay.sh needs GNU tools; build it in Linux before renting)
EOF
}

die() {
  echo "MARKOV-RETIME FAIL: $*" >&2
  exit 1
}

while (($#)); do
  case $1 in
    --dry-run) DRY_RUN=1 ;;
    --yes) CONFIRM=1 ;;
    --gate-us) GATE_US=${2:?}; shift ;;
    --max-min) MAX_MIN=${2:?}; shift ;;
    --assume-dph) ASSUME_DPH=${2:?}; shift ;;
    --run-id) RUN_ID=${2:?}; shift ;;
    --out-dir) OUT_ROOT=${2:?}; shift ;;
    --image) IMAGE=${2:?}; shift ;;
    --pinned-image) IMAGE=$PINNED_IMAGE ;;
    --disk) DISK_GB=${2:?}; shift ;;
    --ssh-key) SSH_KEY=${2:?}; shift ;;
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
python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)' "$GATE_US" ||
  die "--gate-us must be positive"
python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)' "$ASSUME_DPH" ||
  die "--assume-dph must be positive"

if [ -z "$RUN_ID" ]; then
  RUN_ID="markov-retime-$(date -u +%Y%m%d-%H%M%S)"
fi
OUT="$OUT_ROOT/$RUN_ID"
GIT_SHA=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo HEAD)

TMP=$(mktemp -d "${TMPDIR:-/tmp}/markov-retime.XXXXXX")
REMOTE_SCRIPT="$TMP/run-remote.sh"
FILTER_PY="$TMP/filter-offers.py"

CREATED=0
DESTROYED=0
WATCHDOG_PID=""
NOTIFY_PID=""
INSTANCE_ID=""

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

cleanup() {
  local rc=$? listed
  trap - EXIT INT TERM
  set +e
  if [ -n "$NOTIFY_PID" ]; then
    kill "$NOTIFY_PID" 2>/dev/null || true
    wait "$NOTIFY_PID" 2>/dev/null || true
  fi
  if [ "$CREATED" = 1 ] && [ "$DESTROYED" = 0 ]; then
    printf '+ vastai destroy instance %s -y (cleanup)\n' "$INSTANCE_ID"
    if vastai destroy instance "$INSTANCE_ID" -y; then
      DESTROYED=1
    else
      listed=$(still_listed || true)
      if [ "$listed" = "no" ]; then
        DESTROYED=1
      else
        echo "DESTROY: FAIL instance=$INSTANCE_ID still_listed=$listed" >&2
      fi
    fi
  fi
  # Leave the watchdog armed if the instance may still exist: it retries at MAX_MIN.
  if [ -n "$WATCHDOG_PID" ] && { [ "$DESTROYED" = 1 ] || [ "$CREATED" = 0 ]; }; then
    kill "$WATCHDOG_PID" 2>/dev/null || true
  fi
  rm -rf "$TMP"
  exit "$rc"
}
trap cleanup EXIT INT TERM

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
    f"= ${dph * minutes / 60:.2f}; setup is inside the cap"
)
PY
}

# The offer query filters customer-side: `num_gpus=1` in q-syntax returned [] while
# the same card had offers, so shape filters are applied to the raw JSON.
cat >"$FILTER_PY" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    rows = json.load(handle)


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


ok = [
    row
    for row in rows
    if int(row.get("num_gpus", 0)) == 1
    and major(row.get("driver_version")) >= 580
    and compute_cap(row.get("compute_cap")) >= 9.0
    and "H200" in str(row.get("gpu_name", ""))
    and str(row.get("geolocation", "")).strip().upper() != "CN"
    and row.get("rentable", True)
]
ok.sort(key=lambda row: float(row["dph_total"]))
if not ok:
    sys.exit(1)
offer = ok[0]
print(f'{offer.get("id", offer.get("offer_id"))} {float(offer["dph_total"]):.4f}')
PY

cat >"$REMOTE_SCRIPT" <<'REMOTE'
#!/usr/bin/env bash
# Runs on the H200 node. Everything except the venv path is pinned in the pack.
set -euo pipefail
RUN_ID=${1:?run id}
GIT_SHA=${2:?git sha}
export TMPDIR=/data/tmp
export DEBIAN_FRONTEND=noninteractive
mkdir -p "$TMPDIR" /data/evidence
cd /data/repo



# On-box backstop: Vast pre-installs an instance-scoped key in the container. The
# official FAQ "How do I stop an instance from within itself?"
# (https://docs.vast.ai/guides/reference/faq/instances) documents
# `vastai stop instance $CONTAINER_ID`; the key can affect only this instance
# (ray-vast security model), so no account key is ever placed on the host.
stop_onbox() {
  local cid ckey
  cid=${CONTAINER_ID:-}
  if [ -z "$cid" ] && [ -r /root/.vast_containerlabel ]; then
    cid=$(sed 's/^C\.//' /root/.vast_containerlabel)
  fi
  ckey=${CONTAINER_API_KEY:-${VAST_CONTAINER_API_KEY:-}}
  if [ -z "$ckey" ] && [ -r /proc/1/environ ]; then
    ckey=$(tr '\0' '\n' </proc/1/environ |
      sed -n -e 's/^CONTAINER_API_KEY=//p' -e 's/^VAST_CONTAINER_API_KEY=//p' |
      head -1)
  fi
  if [ -z "$cid" ] || [ -z "$ckey" ]; then
    echo "SELF-STOP: SKIP cid=${cid:-missing} key=$([ -n "$ckey" ] && echo present || echo missing)"
    return
  fi
  if [ ! -x /data/venv.dl/uv/uv ]; then
    echo "SELF-STOP: SKIP no uv"
    return
  fi
  if VAST_API_KEY=$ckey /data/venv.dl/uv/uv tool run vastai stop instance "$cid"; then
    echo "SELF-STOP: PASS instance=$cid (compute billing stops; storage continues)"
  else
    echo "SELF-STOP: FAIL instance=$cid"
  fi
}

collect() {
  local rc=$?
  trap - EXIT TERM INT
  set +e
  mkdir -p /data/evidence
  cp /data/run.log /data/evidence/run.log 2>/dev/null
  nvidia-smi >/data/evidence/nvidia-smi.txt 2>/dev/null
  cp superinfer/pins.yaml superinfer/align/runtime.lock.txt /data/evidence/ 2>/dev/null
  cp superinfer/kernels/draft_markov/time_markov_shard.py \
    superinfer/kernels/draft_markov/check_markov_shard.py \
    superinfer/kernels/draft_markov/markov_shard.py \
    superinfer/kernels/draft_markov/CLAIMS.md /data/evidence/ 2>/dev/null
  printf '%s\n' "$GIT_SHA" >/data/evidence/git-sha.txt
  (
    cd /data/evidence || exit 1
    sha256sum ./* >sha256.txt 2>/dev/null
  )
  tar czf /data/evidence.tgz -C /data/evidence . 2>/dev/null
  sha256sum /data/evidence.tgz >/data/evidence.tgz.sha256 2>/dev/null
  printf '%s\n' "$rc" >/data/STATUS
  for _ in $(seq 1 60); do
    [ -f /data/PULLED ] && break
    sleep 5
  done
  stop_onbox
  exit "$rc"
}
trap 'exit 143' TERM INT
trap collect EXIT
# The plain CUDA image has no python3 or curl; install them before anything uses them.
apt-get update -qq
apt-get install -y -qq python3 python3.12-dev gcc libc6-dev curl ca-certificates

# The backstop must work even when the run dies before runtime_venv.sh; get uv early.
if [ ! -x /data/venv.dl/uv/uv ]; then
  curl -LsSf https://astral.sh/uv/install.sh |
    env UV_INSTALL_DIR=/data/venv.dl/uv UV_NO_MODIFY_PATH=1 sh >/dev/null 2>&1 || true
fi

echo "REMOTE: run=$RUN_ID git=$GIT_SHA start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python3 --version

# The pinned runtime venv (wheel + hashes), then overlay this branch's vllm files.
superinfer/align/runtime_venv.sh /data/venv
VENV_PY=/data/venv/bin/python
export VENV_PY
if [ -x /data/venv.dl/uv/uv ]; then
  /data/venv.dl/uv/uv tool install --quiet vastai ||
    echo "SELF-STOP: vastai install failed (local destroy remains)"
fi
superinfer/align/node_check.sh --overlay | tee /data/evidence/node_check.log

echo "CHECK: bitwise, temperatures 0/0.7/1.0/mixed, ties, tail"
"$VENV_PY" superinfer/kernels/draft_markov/check_markov_shard.py --tp 4 |
  tee /data/evidence/check.log
if "$VENV_PY" superinfer/kernels/draft_markov/check_markov_shard.py --tp 4 --mutant \
  >/data/evidence/mutant.log 2>&1; then
  echo "MUTANT: PASS (unexpected; the mutant must fail)"
  exit 3
fi
echo "MUTANT: FAIL as required"

echo "TIME: rows 1, cold L2, 10 blocks x 20 replays, stock vs cublas vs fused"
"$VENV_PY" superinfer/kernels/draft_markov/time_markov_shard.py \
  --rows 1 --tp 4 --blocks 10 --replays 20 --exchange-us 3.9 |
  tee /data/evidence/time.log
echo "REMOTE: DONE $(date -u +%FT%TZ)"
REMOTE
chmod +x "$REMOTE_SCRIPT"

print_plan() {
  local dph=$1
  printf 'PLAN: run=%s out=%s gate=%sus max_min=%s image=%s\n' \
    "$RUN_ID" "$OUT" "$GATE_US" "$MAX_MIN" "$IMAGE"
  printf 'NOTIFIER: hourly + start/exit when SUPERINFER_NOTIFY_WEBHOOK is set or --notify\n'
  printf 'RESIDUAL-RISK: if this host dies mid-run, the box self-stops after the evidence grace (GPU billing stops; storage keeps billing until you destroy the instance). If CONTAINER_API_KEY/CONTAINER_ID are unavailable on the box, destroy it by hand.\n'
  cost_line "$dph"
  cat <<EOF
+ vastai search offers 'gpu_name=H200 rentable=true driver_version>=580.0.0' -o dph_total --raw >$TMP/offers.json
+ python3 $FILTER_PY $TMP/offers.json   # 1 GPU, SM90, driver >= 580, not CN, cheapest dph
+ vastai show user --raw   # credit must cover dph x hard cap
+ vastai create instance "\$OFFER_ID" --image $IMAGE --disk $DISK_GB --ssh --direct --label $RUN_ID --raw
+ vastai attach ssh "\$INSTANCE_ID" "\$(cat $SSH_KEY)"
+ vastai ssh-url "\$INSTANCE_ID"   # -> ssh://root@HOST:PORT
+ python3 $ROOT/tools/notify/run_notify.py --run-dir $OUT --price-per-hour \$OFFER_DPH --budget-min $MAX_MIN --ready-file $OUT/notify.ready &
+ ssh -p \$PORT root@\$HOST 'tail -n 200 /data/run.log' > $OUT/remote.log   # each poll
+ bash $ROOT/superinfer/align/pack_overlay.sh HEAD $TMP/pack.tgz
+ scp -P \$PORT $TMP/pack.tgz root@\$HOST:/data/pack.tgz
+ ssh -p \$PORT root@\$HOST 'mkdir -p /data/repo && tar -xzf /data/pack.tgz -C /data/repo'
+ scp -P \$PORT $REMOTE_SCRIPT root@\$HOST:/data/run-remote.sh
+ ssh -p \$PORT root@\$HOST "nohup timeout $((MAX_MIN - 5))m bash /data/run-remote.sh $RUN_ID $GIT_SHA </dev/null >/data/run.log 2>&1 &"
+ ssh -p \$PORT root@\$HOST 'cat /data/STATUS'
+ scp -P \$PORT root@\$HOST:/data/evidence.tgz $OUT/evidence.tgz
+ scp -P \$PORT -r root@\$HOST:/data/evidence $OUT/evidence
+ ssh -p \$PORT root@\$HOST 'touch /data/PULLED'   # lets the box stop itself
+ python3 $ROOT/scripts/markov_retime_verdict.py $OUT/time.log --gate-us $GATE_US
+ (on box) VAST_API_KEY=\$CONTAINER_API_KEY uv tool run vastai stop instance \$CONTAINER_ID   # after PULLED or a 5m grace
+ vastai destroy instance "\$INSTANCE_ID" -y
EOF
  printf 'FILTER-SCRIPT-BEGIN\n'
  cat "$FILTER_PY"
  printf 'FILTER-SCRIPT-END\nREMOTE-SCRIPT-BEGIN\n'
  cat "$REMOTE_SCRIPT"
  printf 'REMOTE-SCRIPT-END\n'
}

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
mkdir -p "$OUT"

printf '+ vastai search offers ...\n'
vastai search offers 'gpu_name=H200 rentable=true driver_version>=580.0.0' \
  -o dph_total --raw >"$TMP/offers.json"
FILTERED=$(python3 "$FILTER_PY" "$TMP/offers.json") ||
  die "no 1x H200 offer with driver >= 580 outside CN"
read -r OFFER_ID OFFER_DPH <<<"$FILTERED"
echo "OFFER: id=$OFFER_ID dph=\$$OFFER_DPH/h"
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

# Hourly + start/exit progress posts; the remote log is fetched into remote.log.
if [ -n "${SUPERINFER_NOTIFY_WEBHOOK:-}" ] || [ "$NOTIFY" = 1 ]; then
  rm -f "$OUT/notify.ready"
  printf '+ notifier run-dir=%s price=%s/h budget=%sm\n' "$OUT" "$OFFER_DPH" "$MAX_MIN"
  python3 "$ROOT/tools/notify/run_notify.py" --run-dir "$OUT" \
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

# Hard cap: even if this script hangs, the instance is destroyed at MAX_MIN.
(
  sleep "$((MAX_MIN * 60))"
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
for ((i = 0; i < 90; i++)); do
  URL=$(vastai ssh-url "$INSTANCE_ID" 2>/dev/null || true)
  case "$URL" in
    ssh://*) break ;;
    *) URL="" ;;
  esac
  sleep 10
done
[ -n "$URL" ] || die "no ssh url after 15 minutes"
read -r HOST PORT <<<"$(python3 -c \
  'import sys,urllib.parse as u; p=u.urlparse(sys.stdin.read().strip()); print(p.hostname or "", p.port or "")' \
  <<<"$URL")"
PORT=${PORT:-22}
[ -n "$HOST" ] || die "ssh-url returned no host: $URL"
echo "SSH: root@$HOST:$PORT"

ready=0
for ((i = 0; i < 60; i++)); do
  if ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" true 2>/dev/null; then
    ready=1
    break
  fi
  sleep 10
done
[ "$ready" = 1 ] || die "ssh did not come up"

# The box uses Vast's own instance-scoped CONTAINER_API_KEY/CONTAINER_ID; the
# account key never leaves this machine.
if [ -n "$PACK" ]; then
  cp "$PACK" "$TMP/pack.tgz"
else
  bash "$ROOT/superinfer/align/pack_overlay.sh" HEAD "$TMP/pack.tgz"
fi
printf '+ scp pack and remote script\n'
ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" 'mkdir -p /data'
scp "${SCP_OPTS[@]}" -P "$PORT" "$TMP/pack.tgz" root@"$HOST":/data/pack.tgz
scp "${SCP_OPTS[@]}" -P "$PORT" "$REMOTE_SCRIPT" root@"$HOST":/data/run-remote.sh
ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
  'mkdir -p /data/repo && tar -xzf /data/pack.tgz -C /data/repo'

printf '+ ssh launch (nohup, timeout %sm)\n' "$((MAX_MIN - 5))"
ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
  "nohup timeout $((MAX_MIN - 5))m bash /data/run-remote.sh '$RUN_ID' '$GIT_SHA' </dev/null >/data/run.log 2>&1 & echo STARTED"
note "remote launched"

DEADLINE=$(($(date +%s) + (MAX_MIN - 2) * 60))
STATUS=""
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  STATUS=$(ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
    'cat /data/STATUS 2>/dev/null || true' 2>/dev/null || true)
  ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
    'tail -n 200 /data/run.log 2>/dev/null' >"$OUT/remote.log" 2>/dev/null || true
  [ -n "$STATUS" ] && break
  sleep 20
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
# Tell the box the pull is done; it destroys itself, with a 5-minute grace if this
# host died before saying so.
ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" 'touch /data/PULLED' 2>/dev/null || true

if [ -f "$OUT/evidence/run.log" ]; then
  cp "$OUT/evidence/run.log" "$OUT/remote.log"
fi
if [ -f "$OUT/evidence/time.log" ]; then
  cp "$OUT/evidence/time.log" "$OUT/time.log"
fi
VERDICT_RC=0
python3 "$ROOT/scripts/markov_retime_verdict.py" "$OUT/time.log" \
  --gate-us "$GATE_US" | tee "$OUT/verdict.txt" || VERDICT_RC=$?

note "verdict $(cat "$OUT/verdict.txt" 2>/dev/null || echo n/a)"
[ "$STATUS" = "0" ] || die "remote rc=${STATUS:-timeout}; evidence in $OUT"
[ "$VERDICT_RC" = 0 ] || die "no shard-cublas SAVING line; evidence in $OUT"
echo "MARKOV-RETIME-DONE: out=$OUT"
