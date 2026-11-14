#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One command for the AA session on 4x H200 SXM: rent, set up, serve, run the task
# suite, the AA sweep and the agentic replay, pull evidence, and guarantee the
# instance is destroyed.
#
# The session is PLAN.md's A + B on one node. Setup failures abort; measurement
# steps record their own exit code and the session continues, so one failed
# measurement does not throw away the others' evidence. Steps, in order:
#   0. offer: 4x H200 SXM, SM90, driver >= 580, not CN, disk >= --disk, and
#      max_min x dph <= --max-usd
#   1. setup: base packages, runtime_venv.sh, node_check.sh --overlay -> ALIGN-NODE
#      PASS, pandas resolved from the runtime lock (the freeze must not change), a
#      separate hash-locked numpy==2.2.6 + pytest grader venv, a pinned vastai CLI
#      for the on-box stop, weight download + sha256 check
#   2. serve check (production recipe: standard rejection; flags verified ON)
#   3. sweep: tools/sweep/run_plan.py (it starts its own servers on port 8000)
#   4. replay: tools/benchsuite/replay_traces.py at c=1 and c=10, closed-loop
#      (the payload-shaping server is restarted first)
#   4b. natural-length replay at c=10 (--natural-length): the class-A token
#      source of the scorecard's token ratio; the arms above stay the speed input
#   5. suite: run_suite.py on the integration suite, bounded by the remaining budget;
#      accuracy and the token-ratio check only
# GPU utilisation is sampled every second as a diagnostic; a run-metadata JSON
# (rented $/h, revision, plan/serving hashes, sampling profile) goes into evidence.
# After the pull and destroy, aa_scorecard.py computes the primary time and cost
# per Index task locally. Any failed measurement makes the session exit nonzero
# after the last step and still pulls evidence.
#
# Cleanup is guaranteed and idempotent on success, failure, timeout, interruption
# and launcher death:
#   - a local watchdog destroys the instance at --max-min;
#   - trap EXIT/INT/TERM destroys once and then checks `vastai show instances`;
#     it re-runs safely if a signal lands while it is running;
#   - on the box, a deadman launched at first contact self-stops the instance at
#     the same hard deadline with the instance-scoped CONTAINER_API_KEY, so a
#     killed launcher still stops GPU billing;
#   - the last line is CLEANUP: DESTROYED or CLEANUP: LEAKED, and LEAKED exits 5.
# A host that reports exited/stopped, leaves running, or refuses ssh after
# running exits 6 (BAD-HOST); its machine_id goes to $OUT_ROOT/bad-hosts.txt so
# the next offer search excludes it.
#
# CPU only until --yes: without it, and always with --dry-run, this script prints
# the exact vastai commands and the cost estimate and exits without calling vastai.

set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# The project's own official image (AGENTS.md section 3). It ships the CUDA 13
# toolkit the pinned torch 2.14.0+cu130 stack needs -- a nvidia/cuda:12.8-base
# image has no nvcc at all, which killed two paid serve attempts. The pinned
# wheel still installs into its own venv; the image only supplies the toolchain.
DEFAULT_IMAGE="vllm/vllm-openai:v0.32.0"

DRY_RUN=0
CONFIRM=0
PRINT_REMOTE=0
PRINT_DEADMAN=0
MAX_MIN=420
MAX_USD=210
ASSUME_DPH=29.39
ASSUME_DPH_SET=0
PROVIDER=vast
MIN_FREE_GB=600
MIN_INET_MBPS=2000
PREFETCH=1
HF_HOME_REMOTE=${AA_HF_HOME:-/data/hf}
PREFETCH_LOG=/data/weights-prefetch.log
PREFETCH_RC=/data/weights-prefetch.rc
WEIGHTS_BUDGET_MIN=${AA_WEIGHTS_BUDGET_MIN:-15}
WEIGHTS_TOTAL_GB=${AA_WEIGHTS_TOTAL_GB:-510.3}
DISK_GB=700
IMAGE=$DEFAULT_IMAGE
SSH_KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519.pub}
OUT_ROOT=${SUPERINFER_LOGS:-$HOME/superinfer-logs}
NOTIFY=0
PACK=
RUN_ID=""
TOKENIZER=${AA_TOKENIZER:-$HOME/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json}
SUITE_AA_SPEED=""
REPLAY_CONCURRENCIES="1,10"
REPLAY_DEADLINE_MIN=45
NATURAL_REPLAY_C=10
NATURAL_REPLAY_DEADLINE_MIN=60
SWEEP_OUTPUT_LEN=""
SWEEP_HEADLINE_ONLY=0
SWEEP_WORKLOADS=""
SWEEP_NUM_PROMPTS=""
SWEEP_MAX_ERROR_RATE=""
MINIMAL=0
STAGE=all
RERUN_STAGE=0
SETUP_HOST=h200
DISK_SET=0
MAX_MIN_SET=0
NATURAL_SET=0
TASK_SUBSET=""
FULL_SUITE=0
DEFAULT_TASK_SUBSET="tools/benchsuite/data/task-subset-aa-session.json"
ALLOW_UNVERIFIED=0
# The on-box stop path (deadman, SELF-STOP) runs this exact CLI; a floating
# version made the stop semantics untestable.
VASTAI_VERSION=${AA_VASTAI_VERSION:-1.11.0}

usage() {
  cat <<'EOF'
usage: scripts/aa-session-sxm.sh [options]

  --dry-run             print every command and the cost; never call vastai
  --print-remote        print only the generated remote script; never call vastai
  --print-deadman       print only the on-box deadman script; never call vastai
  --yes                 actually rent (offers search, create, run, destroy)
  --max-min N           hard destroy after N minutes (default 420)
  --max-usd N           cost cap: refuse an offer whose max_min x dph is above N
                        (default 210)
  --assume-dph N        $/h for the up-front estimate (default 29.39; the search
                        price replaces it when --yes runs)
  --disk GB             instance disk (default 700; weights are 475 GiB)
  --image REF           container image (default nvidia/cuda:12.8.1-base-ubuntu24.04)
  --run-id ID           run directory name (default aa-session-<UTC timestamp>)
  --out-dir DIR         where evidence is pulled (default ~/superinfer-logs)
  --ssh-key PATH        public key to attach (default ~/.ssh/id_ed25519.pub)
  --tokenizer PATH      replay tokenizer to upload (default
                        ~/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json)
  --suite-aa-speed N    pass --aa-output-speed N to run_suite.py (default unset:
                        the derived time prints NOT-AA)
  --replay-concurrency LIST  replay session concurrencies, comma-separated
                        (default 1,10; the scorecard reports both)
  --replay-deadline-min N whole-run replay deadline (default 45)
  --natural-replay-concurrency N  one more closed-loop replay at its natural
                        length (--natural-length), the class-A token source of
                        the scorecard's token ratio (default 10; 0 skips it)
  --natural-replay-deadline-min N  its whole-run deadline (default 60)
  --sweep-output-len N  fixed output tokens for the 1k/10k/100k cells (default:
                        the plan's 1000/1500/2000)
  --sweep-headline-only run only the headline concurrencies (1 and 10)
  --sweep-max-error-rate R  the sweep cells' error limit (default 0.01)
  --provider vast|runcrate  where to rent (default vast). runcrate answers the
                        same calls through scripts/providers/runcrate (4x H200
                        SXM in za/jnb/1; Runcrate stops the node at --max-min
                        itself), then checks GPUs, driver, NVLink and free disk
                        on the node before anything else runs
  --no-weights-prefetch do not start the 510 GB download at container boot;
                        fetch it in the weights step instead (slower by the
                        bring-up time, about 3.5 minutes). With the prefetch
                        on, the download rate is measured from AA_WEIGHTS_
                        WARMUP_S (90s) onward and the host is destroyed as soon
                        as 510 GB cannot land inside AA_WEIGHTS_BUDGET_MIN
                        (15 min, i.e. 567 MB/s sustained) -- or on a hard
                        download failure. There is no slow retry on the same
                        host: its machine_id goes to bad-hosts.txt and the
                        offer filter skips it.
  --min-inet-mbps N     skip offers whose advertised downlink is below N
                        (default 2000): the 510 GB of weights dominate a short
                        rental, so a cheap offer on a slow link spends the
                        credit before any cell runs
  --min-free-gb N       runcrate: free disk /data needs (default 600; the
                        weights are 510 GB)
  --sweep-workloads IDS comma-separated AA input lengths to measure (e.g.
                        1k,10k); the others are dropped from the plan. For a
                        rental too short to pay for every length.
  --sweep-num-prompts N requests per cell instead of the plan's (32 at 1k, 16
                        at 10k/100k); must be >= the highest concurrency. A
                        smaller sample, printed in the plan line.
  --minimal             the first SXM run, AA-matched and nothing else: speed
                        cells at 4000 fixed output tokens, c=1 and c=10 only,
                        zero errors allowed; the replay at c=1 and c=10; the
                        82-task quality subset at the aa profile; no
                        natural-length arm; --max-min 180 unless given
  --stage NAME          one short run per piece instead of the whole session:
                        setup (bring-up + node_check, no weights), sweep,
                        replay or suite (default all). Each stage has its own
                        --max-min cap and teardown; the scorecard runs only for
                        all. A passed stage is recorded in
                        ~/superinfer-logs/aa-stages.tsv and is not run again
  --rerun-stage         run --stage even if the ledger has it as passed
  --setup-host h200|cheap  --stage setup only: cheap rents the cheapest 1-GPU
                        host (driver >= 580, not CN, 80 GB disk) instead of
                        4x H200: setup measures nothing, so it proves the
                        bring-up and node_check for cents
  --task-subset FILE    use this committed seeded stratified suite subset
                        instead of the default (uploaded to the node)
  --full-suite          run the full suite; by default every session passes the
                        committed subset (tools/benchsuite/data/
                        task-subset-aa-session.json) so task sets pair across
                        sessions
  --allow-unverified-replay  run the replay with --no-verify when the tokenizer is
                        missing (default: refuse before renting)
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
    --print-deadman) PRINT_DEADMAN=1 ;;
    --yes) CONFIRM=1 ;;
    --max-min) MAX_MIN=${2:?}; MAX_MIN_SET=1; shift ;;
    --max-usd) MAX_USD=${2:?}; shift ;;
    --assume-dph) ASSUME_DPH=${2:?}; ASSUME_DPH_SET=1; shift ;;
    --provider) PROVIDER=${2:?}; shift ;;
    --min-free-gb) MIN_FREE_GB=${2:?}; shift ;;
    --min-inet-mbps) MIN_INET_MBPS=${2:?}; shift ;;
    --no-weights-prefetch) PREFETCH=0 ;;
    --disk) DISK_GB=${2:?}; DISK_SET=1; shift ;;
    --image) IMAGE=${2:?}; shift ;;
    --run-id) RUN_ID=${2:?}; shift ;;
    --out-dir) OUT_ROOT=${2:?}; shift ;;
    --ssh-key) SSH_KEY=${2:?}; shift ;;
    --tokenizer) TOKENIZER=${2:?}; shift ;;
    --suite-aa-speed) SUITE_AA_SPEED=${2:?}; shift ;;
    --replay-concurrency) REPLAY_CONCURRENCIES=${2:?}; shift ;;
    --replay-deadline-min) REPLAY_DEADLINE_MIN=${2:?}; shift ;;
    --natural-replay-concurrency) NATURAL_REPLAY_C=${2:?}; NATURAL_SET=1; shift ;;
    --natural-replay-deadline-min) NATURAL_REPLAY_DEADLINE_MIN=${2:?}; shift ;;
    --sweep-output-len) SWEEP_OUTPUT_LEN=${2:?}; shift ;;
    --sweep-workloads) SWEEP_WORKLOADS=${2:?}; shift ;;
    --sweep-num-prompts) SWEEP_NUM_PROMPTS=${2:?}; shift ;;
    --sweep-headline-only) SWEEP_HEADLINE_ONLY=1 ;;
    --sweep-max-error-rate) SWEEP_MAX_ERROR_RATE=${2:?}; shift ;;
    --minimal) MINIMAL=1 ;;
    --stage) STAGE=${2:?}; shift ;;
    --rerun-stage) RERUN_STAGE=1 ;;
    --setup-host) SETUP_HOST=${2:?}; shift ;;
    --task-subset) TASK_SUBSET=${2:?}; shift ;;
    --full-suite) FULL_SUITE=1 ;;
    --allow-unverified-replay) ALLOW_UNVERIFIED=1 ;;
    --notify) NOTIFY=1 ;;
    --pack) PACK=${2:?}; shift ;;
    -h | --help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
[ -z "$PACK" ] || [ -f "$PACK" ] || { echo "no such pack: $PACK" >&2; exit 2; }
[ -z "$TASK_SUBSET" ] || [ -f "$TASK_SUBSET" ] ||
  { echo "no such task subset: $TASK_SUBSET" >&2; exit 2; }
[ "$FULL_SUITE" = 0 ] || [ -z "$TASK_SUBSET" ] ||
  { echo "--full-suite and --task-subset are mutually exclusive" >&2; exit 2; }

case $MAX_MIN in '' | *[!0-9]*) die "--max-min must be a positive integer" ;; esac
[ "$MAX_MIN" -ge 20 ] || die "--max-min must be at least 20"
case $PROVIDER in
  vast) ;;
  runcrate)
    [ "$ASSUME_DPH_SET" = 1 ] || ASSUME_DPH=21.00
    PATH="$ROOT/scripts/providers/runcrate:$PATH"
    export PATH
    ;;
  *) die "--provider must be vast or runcrate" ;;
esac
case $MIN_FREE_GB in '' | *[!0-9]*) die "--min-free-gb must be a positive integer" ;; esac
case $MIN_INET_MBPS in '' | *[!0-9]*) die "--min-inet-mbps must be a non-negative integer" ;; esac
# --minimal fills only what was not given explicitly.
if [ "$MINIMAL" = 1 ]; then
  [ -n "$SWEEP_OUTPUT_LEN" ] || SWEEP_OUTPUT_LEN=4000
  SWEEP_HEADLINE_ONLY=1
  [ -n "$SWEEP_MAX_ERROR_RATE" ] || SWEEP_MAX_ERROR_RATE=0
  [ "$NATURAL_SET" = 1 ] || NATURAL_REPLAY_C=0
  [ "$MAX_MIN_SET" = 1 ] || MAX_MIN=180
  if [ -z "$TASK_SUBSET" ] && [ "$FULL_SUITE" != 1 ]; then
    TASK_SUBSET=$ROOT/tools/benchsuite/data/task-subset-aa-sxm-small.json
  fi
fi
case $SWEEP_OUTPUT_LEN in '' | [1-9]*) ;; *) die "--sweep-output-len must be a positive integer" ;; esac
case $SWEEP_OUTPUT_LEN in *[!0-9]*) die "--sweep-output-len must be a positive integer" ;; esac
[ -z "$SWEEP_MAX_ERROR_RATE" ] ||
  python3 -c 'import sys; v=float(sys.argv[1]); sys.exit(0 if 0 <= v < 1 else 1)' "$SWEEP_MAX_ERROR_RATE" ||
  die "--sweep-max-error-rate must be in [0, 1)"
case $DISK_GB in '' | *[!0-9]*) die "--disk must be a positive integer" ;; esac
python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)' "$ASSUME_DPH" ||
  die "--assume-dph must be positive"
python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)' "$MAX_USD" ||
  die "--max-usd must be positive"
[ -z "$SUITE_AA_SPEED" ] ||
  python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)' "$SUITE_AA_SPEED" ||
  die "--suite-aa-speed must be positive"
python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)' "$REPLAY_DEADLINE_MIN" ||
  die "--replay-deadline-min must be positive"
case "$NATURAL_REPLAY_C" in
  '' | *[!0-9]*) die "--natural-replay-concurrency must be a non-negative integer" ;;
esac
python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)' "$NATURAL_REPLAY_DEADLINE_MIN" ||
  die "--natural-replay-deadline-min must be positive"
python3 -c '
import sys

values = [part.strip() for part in sys.argv[1].split(",") if part.strip()]
sys.exit(0 if values and all(v.isdigit() and int(v) > 0 for v in values) else 1)
' "$REPLAY_CONCURRENCIES" || die "--replay-concurrency must be a comma-separated list of positive integers"

# The model identity comes from the pin, not from this script.
pin() { grep -m1 -E "^[[:space:]]*$1:" "$ROOT/superinfer/pins.yaml" |
  sed -E "s/^[[:space:]]*$1:[[:space:]]*//; s/[[:space:]]*#.*//; s/[[:space:]]+$//"; }
MODEL_ID=$(pin id)
MODEL_REV=$(pin revision)
UV_VERSION=${AA_UV_VERSION:-$(pin uv_version)}
[ -n "$UV_VERSION" ] || die "cannot read tools.uv_version from superinfer/pins.yaml"
[ -n "$MODEL_ID" ] && [ -n "$MODEL_REV" ] || die "cannot read the model id/revision from superinfer/pins.yaml"

# The boot-time weights prefetch. Built here so --dry-run prints the exact
# --onstart-cmd: it also carries the /root/.ssh permission fix, and a malformed
# string there costs a whole rental (ssh never comes up).
# Vast boots some images with /root or /root/.ssh group-writable, which sshd
# rejects; this loop (as root, at container start, for 10 min so it also covers
# the key `attach ssh` writes later) made ssh work at once.
# shellcheck disable=SC2016 # expands on the box, not here
SSH_PERMS_FIX='(for i in $(seq 1 120); do chown root:root /root 2>/dev/null; chmod 700 /root; mkdir -p /root/.ssh; chown -R root:root /root/.ssh; chmod 700 /root/.ssh; [ -f /root/.ssh/authorized_keys ] && chmod 600 /root/.ssh/authorized_keys; sleep 5; done) >/dev/null 2>&1 &'
WEIGHTS_PREFETCH="mkdir -p $HF_HOME_REMOTE; date +%s >/data/weights-prefetch.started; (HF_HOME=$HF_HOME_REMOTE HF_XET_HIGH_PERFORMANCE=1 nohup python3 -c \"from huggingface_hub import snapshot_download; snapshot_download(repo_id='$MODEL_ID', revision='$MODEL_REV', max_workers=32)\" >$PREFETCH_LOG 2>&1; echo \$? >$PREFETCH_RC) >/dev/null 2>&1 &"
if [ "$PREFETCH" = 1 ]; then
  ONSTART="$SSH_PERMS_FIX $WEIGHTS_PREFETCH"
else
  ONSTART="$SSH_PERMS_FIX"
fi

if [ -z "$RUN_ID" ]; then
  RUN_ID="aa-session-$(date -u +%Y%m%d-%H%M%S)"
fi
OUT="$OUT_ROOT/$RUN_ID"
if [ "$PROVIDER" = runcrate ]; then
  export AA_RC_STATE="$OUT/runcrate" AA_RC_MAX_RUNTIME_MIN="$MAX_MIN"
fi
GIT_SHA=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo HEAD)
GIT_SHA_FULL=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo "$GIT_SHA")
RUN_STARTED_AT="$(date +%s)"
HARD_DEADLINE=$((RUN_STARTED_AT + MAX_MIN * 60))

TMP=$(mktemp -d "${TMPDIR:-/tmp}/aa-session.XXXXXX")
REMOTE_SCRIPT="$TMP/run-remote.sh"
FILTER_PY="$TMP/filter-offers.py"

CREATED=0
DESTROYED=0
DESTROYED_SAID=0
CLEANUP_DONE=0
CREATE_ATTEMPTED=0
KNOWN_IDS=""
DESTROY_ISSUED=0
CLEANUP_UNCONFIRMED=0
LATE_REAPER_PID=""
DESTROYED_IDS=""
# A lost create response may take up to ~3 minutes to appear in the listing; a
# failed one with a known id does not need to wait.
LABEL_RETRIES=${AA_LABEL_RETRIES:-3}
LABEL_WAIT=${AA_LABEL_WAIT:-5}
LABEL_TOTAL_S=${AA_LABEL_TOTAL_S:-180}
REAPER_TRIES=${AA_REAPER_TRIES:-180}
REAPER_WAIT=${AA_REAPER_WAIT:-5}
EVIDENCE_MARGIN_S=${AA_EVIDENCE_MARGIN_S:-480}
MIN_USEFUL_S=${AA_MIN_USEFUL_S:-600}
SCP_TIMEOUT=${AA_SCP_TIMEOUT:-600}
PULL_GRACE_S=${AA_PULL_GRACE_S:-120}
# After TERM, timeout gives collect this long before SIGKILL. The review showed
# 60s is not enough for stop_serving plus the archive on a slow box; the early
# archive pass makes even a kill survivable, and 360s covers a normal teardown.
KILL_AFTER_S=${AA_KILL_AFTER_S:-360}
WATCHDOG_PID=""
NOTIFY_PID=""
INSTANCE_ID=""
HOST=""
PORT=""
MACHINE_ID=""
REMOTE_LAUNCHED_AT=0
EVIDENCE_PULLED=0
EVIDENCE_PRESENT=0
EVIDENCE_OK=1
SSH_FAILS=0
SSH_FAIL_LIMIT=${AA_SSH_FAIL_LIMIT:-5}
# While the provider still reports the instance running, tolerate more:
# the ssh proxy flaps far more often than a host dies.
SSH_FAIL_LIMIT_RUNNING=${AA_SSH_FAIL_LIMIT_RUNNING:-$((SSH_FAIL_LIMIT * 4))}

SSH_OPTS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
  -o ConnectTimeout=10 -o ServerAliveInterval=30)
SCP_OPTS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
  -o ConnectTimeout=10 -o ServerAliveInterval=30)

# Test seams: all are ignored unless set, and none change the default schedule.
POLL_SECONDS=${AA_POLL_SECONDS:-20}
WATCHDOG_SECONDS=${AA_WATCHDOG_SECONDS:-$((MAX_MIN * 60))}
# The poll ends just before the deadman fires. AA_DEADLINE_SECONDS is a test
# seam that overrides the HARD_DEADLINE-based default.
DEADLINE_SECONDS=${AA_DEADLINE_SECONDS:-}
SSH_URL_RETRIES=${AA_SSH_URL_RETRIES:-90}
SSH_URL_WAIT=${AA_SSH_URL_WAIT:-10}
# ~5 minutes from "running" to a usable ssh, then this host is bad (exit 6).
SSH_READY_RETRIES=${AA_SSH_READY_RETRIES:-30}
SSH_READY_WAIT=${AA_SSH_READY_WAIT:-10}
# The remote writes its pid file as soon as it starts; before that, a young
# launch is alive, not dead.
REMOTE_START_GRACE=${AA_REMOTE_START_GRACE:-120}
BAD_HOSTS="$OUT_ROOT/bad-hosts.txt"
STAGE_LEDGER="$OUT_ROOT/aa-stages.tsv"
case $STAGE in
  all | setup | sweep | replay | suite) ;;
  *) die "--stage must be setup, sweep, replay, suite or all" ;;
esac
case $SETUP_HOST in
  h200) ;;
  cheap)
    [ "$STAGE" = setup ] || die "--setup-host cheap is only for --stage setup"
    [ "$PROVIDER" = vast ] || die "--setup-host cheap is only for --provider vast"
    [ "$DISK_SET" = 1 ] || DISK_GB=80
    [ "$ASSUME_DPH_SET" = 1 ] || ASSUME_DPH=1.00
    ;;
  *) die "--setup-host must be h200 or cheap" ;;
esac
if [ "$STAGE" != all ] && [ "$RERUN_STAGE" = 0 ] && [ -f "$STAGE_LEDGER" ] &&
  awk -F'\t' -v s="$STAGE" '$1 == s && $2 == "PASS"' "$STAGE_LEDGER" | grep -q .; then
  die "stage $STAGE already passed ($(awk -F'\t' -v s="$STAGE" '$1 == s && $2 == "PASS" {print $3}' "$STAGE_LEDGER" | tail -1)); pass --rerun-stage to run it again"
fi

# "yes" when the id is still listed, "no" when the listing proves it gone, and
# empty when the listing itself failed (never treat that as proof).
still_listed() {
  local id=${1:-$INSTANCE_ID}
  vastai show instances --raw 2>/dev/null | python3 -c '
import json
import sys

try:
    rows = json.load(sys.stdin)
except Exception:
    sys.exit(2)
print("yes" if any(str(row.get("id")) == sys.argv[1] for row in rows) else "no")
' "$id"
}

# Verify every known id is gone; print the one CLEANUP: DESTROYED line.
check_gone() {
  local ids=${1:-$INSTANCE_ID} listed all id i
  for i in 1 2 3; do
    all=1
    for id in $ids; do
      listed=$(still_listed "$id" || true)
      [ "$listed" = "no" ] || all=0
    done
    if [ "$all" = 1 ]; then
      DESTROYED=1
      DESTROYED_SAID=1
      echo "CLEANUP: DESTROYED instance=$INSTANCE_ID"
      return 0
    fi
    sleep 2
  done
  DESTROYED=0
  echo "CLEANUP: LEAKED instance=$INSTANCE_ID (still listed: $ids)" >&2
  return 1
}

# Every instance carrying this run's label, one id per line. Used before any
# local destroy and by cleanup whenever `create` was attempted: a create whose
# response was lost (or a Ctrl-C while it was in flight) still bills.
# Normalise an id list: split on whitespace/newlines, drop empties, dedupe, and
# emit one line per id with no trailing blank (a trailing space otherwise makes
# "123456 " and "123456" distinct and destroys the same instance twice).
norm_ids() {
  printf '%s\n' "$@" | tr ' ' '\n' | sed '/^$/d' | sort -u | sed '/^$/d'
}

# GNU timeout is not on macOS. Bound a local command the same way so a wedged
# scp cannot outlive the session's deadline.
run_timeout() {
  local secs=$1 pid rc i
  shift
  "$@" &
  pid=$!
  for ((i = 0; i < secs; i++)); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    for ((i = 0; i < 5; i++)); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    kill -9 "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    return 124
  fi
  wait "$pid"
  rc=$?
  return "$rc"
}

lookup_label_ids() {
  vastai show instances --raw 2>/dev/null | python3 -c '
import json
import sys

try:
    rows = json.load(sys.stdin)
except Exception:
    sys.exit(0)
for row in rows:
    if str(row.get("label")) == sys.argv[1]:
        print(row.get("id"))
' "$RUN_ID" 2>/dev/null || true
}

# After a lost create response and the ~3-minute label search, keep a nohup'd
# reaper polling the label for 15 more minutes; it destroys anything that
# appears and logs to $OUT/late-reaper.log.
start_late_reaper() {
  cat >"$OUT/late-reaper.sh" <<'REAPER'
#!/usr/bin/env bash
set -u
RUN_ID=${1:?}
TRIES=${2:-180}
WAIT=${3:-5}

# GNU timeout is not on macOS; bound each Vast call either way so one hung
# lookup cannot stall the reaper forever.
bounded() {
  local secs=$1 pid i
  shift
  if command -v timeout >/dev/null 2>&1; then
    timeout "$secs" "$@"
    return $?
  fi
  "$@" &
  pid=$!
  for ((i = 0; i < secs; i++)); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    sleep 1
    kill -9 "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    return 124
  fi
  wait "$pid"
}

label_ids() {
  bounded 60 vastai show instances --raw 2>/dev/null | python3 -c '
import json
import sys

try:
    rows = json.load(sys.stdin)
except Exception:
    sys.exit(0)
for row in rows:
    if str(row.get("label")) == sys.argv[1]:
        print(row.get("id"))
' "$RUN_ID" 2>/dev/null || true
}

seen=0
remaining=""
for _ in $(seq 1 "$TRIES"); do
  ids=$(label_ids)
  [ -z "$ids" ] || seen=1
  for id in $ids; do
    echo "LATE-REAPER: destroy instance=$id at $(date -u +%FT%TZ)"
    bounded 60 vastai destroy instance "$id" -y ||
      echo "LATE-REAPER: destroy command failed instance=$id"
  done
  if [ "$seen" = 1 ]; then
    # Only the listing is proof; retry while the instance is still there.
    sleep 2
    remaining=$(label_ids)
    if [ -z "$remaining" ]; then
      echo "LATE-REAPER: DESTROYED (listing confirms label=$RUN_ID is gone)"
      exit 0
    fi
    echo "LATE-REAPER: still listed after destroy: $remaining"
  fi
  sleep "$WAIT"
done
if [ "$seen" = 0 ]; then
  echo "LATE-REAPER: done without finding label=$RUN_ID"
else
  echo "LATE-REAPER: UNRESOLVED still listed: $remaining"
fi
exit 1
REAPER
  chmod +x "$OUT/late-reaper.sh"
  nohup bash "$OUT/late-reaper.sh" "$RUN_ID" "$REAPER_TRIES" "$REAPER_WAIT" \
    >>"$OUT/late-reaper.log" 2>&1 &
  LATE_REAPER_PID=$!
  disown "$LATE_REAPER_PID" 2>/dev/null || true
}

# The instance record, preferring `show instance` and falling back to filtering
# the full listing.
instance_json() {
  local raw
  raw=$(vastai show instance "$INSTANCE_ID" --raw 2>/dev/null) || raw=""
  if [ -z "$raw" ]; then
    raw=$(vastai show instances --raw 2>/dev/null | python3 -c '
import json
import sys

try:
    rows = json.load(sys.stdin)
except Exception:
    sys.exit(0)
for row in rows:
    if str(row.get("id")) == sys.argv[1]:
        print(json.dumps(row))
' "$INSTANCE_ID" 2>/dev/null || true)
  fi
  printf '%s' "$raw"
}

# Save the box's logs, remember its machine_id so a retry skips it, and let
# cleanup destroy. Exit 6 so callers can tell a bad host from a failed run.
bad_host_exit() {
  local actual=$1 intended=$2
  mkdir -p "$OUT"
  vastai logs "$INSTANCE_ID" >"$OUT/vastai-logs.txt" 2>&1 || true
  echo "BAD-HOST: instance=$INSTANCE_ID actual=${actual:-unknown} intended=${intended:-unknown} machine_id=${MACHINE_ID:-unknown}"
  if [ -n "${MACHINE_ID:-}" ]; then
    mkdir -p "$OUT_ROOT"
    printf '%s\n' "$MACHINE_ID" >>"$BAD_HOSTS"
    echo "BAD-HOST: excluded machine_id=$MACHINE_ID for retries ($BAD_HOSTS)"
  fi
  exit 6
}

quick_pull() {
  # Best effort on interruption/failure: stop the remote so its trap writes
  # evidence, then pull with a short bounded wait.
  [ "$CREATED" = 1 ] && [ -n "$HOST" ] && [ "$EVIDENCE_PULLED" = 0 ] || return 0
  mkdir -p "$OUT" 2>/dev/null
  ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
    'pkill -TERM -f /data/run-remote.sh' >/dev/null 2>&1 || true
  local i
  for ((i = 0; i < 10; i++)); do
    ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" 'test -f /data/STATUS' \
      >/dev/null 2>&1 && break
    sleep 1
  done
  (
    run_timeout 60 scp "${SCP_OPTS[@]}" -P "$PORT" root@"$HOST":/data/evidence.tgz \
      "$OUT/evidence-interrupted.tgz" >/dev/null 2>&1 &&
      run_timeout 60 scp "${SCP_OPTS[@]}" -P "$PORT" \
        root@"$HOST":/data/evidence.tgz.sha256 \
        "$OUT/evidence-interrupted.tgz.sha256" >/dev/null 2>&1
  ) &
  local pid=$!
  for ((i = 0; i < 15; i++)); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" 'touch /data/PULLED' \
    >/dev/null 2>&1 || true
  echo "EVIDENCE: interruption pull attempted -> $OUT"
}

cleanup() {
  local rc=$? ids
  # Idempotent: an EXIT trap that re-enters (for example when a signal lands
  # during cleanup) exits immediately instead of destroying twice.
  if [ "$CLEANUP_DONE" = 1 ]; then
    exit "$rc"
  fi
  CLEANUP_DONE=1
  # Finish the destroy even if the user interrupts the cleanup itself.
  trap '' INT TERM
  trap - EXIT
  set +e
  quick_pull
  if [ -n "$NOTIFY_PID" ]; then
    kill "$NOTIFY_PID" 2>/dev/null || true
    wait "$NOTIFY_PID" 2>/dev/null || true
  fi
  # Dry-run and --print-remote never rent, so they must not print a CLEANUP line
  # (stdout may be redirected to the remote-script file). An unconfirmed lost
  # create has already printed CLEANUP: UNCONFIRMED and left a late reaper
  # polling the label; cleanup must not report NO-INSTANCE over it.
  if [ "$CLEANUP_UNCONFIRMED" = 1 ]; then
    :
  elif [ "$CONFIRM" = 1 ] || [ "$CREATED" = 1 ]; then
    if [ "$CREATE_ATTEMPTED" = 1 ]; then
      ids=""
      for attempt in $(seq 1 "$LABEL_RETRIES"); do
        ids=$(lookup_label_ids)
        [ -n "$ids" ] && break
        [ -n "$INSTANCE_ID" ] && break
        [ "$attempt" -eq "$LABEL_RETRIES" ] || sleep "$LABEL_WAIT"
      done
      if [ -z "$INSTANCE_ID" ]; then
        INSTANCE_ID=$(printf '%s\n' "$ids" | head -1)
        [ -n "$INSTANCE_ID" ] && CREATED=1
      fi
      KNOWN_IDS=$(norm_ids "$KNOWN_IDS" "$INSTANCE_ID" "$ids" | tr '\n' ' ')
      KNOWN_IDS=${KNOWN_IDS% }
      if [ -z "$KNOWN_IDS" ] && [ "$CREATED" = 0 ]; then
        # Interrupted while `vastai create` was in flight and the listing still
        # lags: the instance may exist and bill. Keep reaping it and never
        # report NO-INSTANCE.
        echo "CREATE: no instance by label=$RUN_ID after the interrupt; starting the late reaper"
        start_late_reaper
        CLEANUP_UNCONFIRMED=1
        echo "CLEANUP: UNCONFIRMED (late reaper pid $LATE_REAPER_PID)"
      fi
    fi
    if [ "$CREATED" = 1 ] && [ "$DESTROYED" = 0 ] && [ "$DESTROY_ISSUED" = 0 ]; then
      # A failed create may already have issued destroys; only the listing is
      # proof. Destroy every known id unless it is confirmed gone.
      ids=${KNOWN_IDS:-$INSTANCE_ID}
      for id in $ids; do
        [ "$(still_listed "$id" || true)" = "no" ] && continue
        # Do not re-issue a destroy that already succeeded; a listing that lags
        # behind the destroy is not a reason to send it twice.
        case " $DESTROYED_IDS " in
          *" $id "*) continue ;;
        esac
        printf '+ vastai destroy instance %s -y (cleanup)\n' "$id"
        if vastai destroy instance "$id" -y; then
          DESTROYED_IDS=$(norm_ids "$DESTROYED_IDS" "$id" | tr '\n' ' ')
          DESTROYED_IDS=${DESTROYED_IDS% }
        else
          echo "DESTROY: command failed; checking the listing" >&2
        fi
      done
      check_gone "$ids" || rc=5
    elif [ "$CREATED" = 1 ] && [ "$DESTROYED" = 0 ]; then
      # The destroy was already issued before cleanup; only verify it.
      check_gone "${KNOWN_IDS:-$INSTANCE_ID}" || rc=5
    elif [ "$CREATED" = 1 ]; then
      # check_gone already printed the single CLEANUP: DESTROYED line.
      [ "$DESTROYED_SAID" = 1 ] || echo "CLEANUP: DESTROYED instance=$INSTANCE_ID"
    elif [ "$CLEANUP_UNCONFIRMED" != 1 ]; then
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
  python3 - "$1" "$MAX_MIN" "$MAX_USD" <<'PY'
import sys

dph, minutes, cap = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
cost = dph * minutes / 60
print(
    f"COST-ESTIMATE: ${dph:.2f}/h x {minutes / 60:.2f}h (hard cap {minutes:.0f}m) "
    f"= ${cost:.2f} <= --max-usd ${cap:.2f}: "
    + ("OK" if cost <= cap else "EXCEEDS")
)
PY
}

cat >"$TMP/instance_info.py" <<'PY'
import json
import sys

raw = sys.stdin.read()
try:
    data = json.loads(raw) if raw.strip() else {}
except ValueError:
    data = {}
if isinstance(data, list):
    data = data[0] if data else {}
ports = data.get("ports") or {}
entry = ports.get("22/tcp") or ports.get("22") or []
port = ""
if entry:
    first = entry[0] if isinstance(entry, list) else entry
    port = str(first.get("HostPort") or first.get("host_port") or "")
fields = [
    data.get("public_ipaddr") or "",
    port,
    data.get("actual_status") or "",
    data.get("intended_status") or "",
    data.get("machine_id") or "",
]
print("|".join(str(value) for value in fields))
PY

cat >"$TMP/deadman.sh" <<'DEADMAN'
#!/usr/bin/env bash
# On-box deadman: stop this instance's compute at the hard deadline with the
# instance-scoped Vast key, so a launcher that dies (kill -9, laptop sleep,
# lost network) cannot leave GPU billing running past --max-min.
set -u
# A duration, not an absolute epoch: the laptop computes how long the box has
# left, so a skewed box clock cannot move the fire time.
DELAY=${1:?usage: deadman.sh SECONDS [CONTAINER_ID]}
CID=${2:-}
mkdir -p /data
exec >>/data/deadman.log 2>&1
# Resolve the instance id and key up front and say ARMED or SKIP immediately:
# the remote refuses to start measuring unless this is ARMED. Vast does not
# always create /root/.vast_containerlabel, but PID 1's environ carries both.
cid=${CID:-${CONTAINER_ID:-}}
if [ -z "$cid" ] && [ -r /proc/1/environ ]; then
  cid=$(tr '\0' '\n' </proc/1/environ | sed -n 's/^CONTAINER_ID=//p' | head -1)
fi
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
  echo "DEADMAN: SKIP cid=${cid:-missing} key=$([ -n "$ckey" ] && echo present || echo missing)"
  exit 1
fi
echo "DEADMAN: ARMED instance=$cid delay_s=$DELAY"
[ "$DELAY" -gt 0 ] && sleep "$DELAY"
echo "DEADMAN: fire at $(date -u +%FT%TZ) delay_s=$DELAY"
UV=/data/venv.dl/uv/uv
if [ ! -x "$UV" ]; then
  curl -LsSf "https://astral.sh/uv/@UV_VERSION@/install.sh" |
    env UV_INSTALL_DIR=/data/venv.dl/uv UV_NO_MODIFY_PATH=1 sh
fi
if [ ! -x "$UV" ]; then
  echo "DEADMAN: FAIL instance=$cid reason=no-uv"
  exit 1
fi
# vastai exits 0 even when the API answers success:false, so the exit code is
# not evidence. The CLI prints "stopping instance <id>." only when the stop was
# accepted; anything else is retried and then reported as FAIL.
export VASTAI_NO_UPDATE_CHECK=1
attempt=0
ok=0
while [ "$attempt" -lt 2 ] && [ "$ok" -eq 0 ]; do
  attempt=$((attempt + 1))
  out=$(VAST_API_KEY=$ckey "$UV" tool run --from "vastai==@VASTAI_VERSION@" vastai \
    stop instance "$cid" 2>&1) || true
  case "$out" in
    *"stopping instance $cid."*) ok=1 ;;
    *) echo "DEADMAN: attempt=$attempt rejected: $(printf '%s' "$out" | tail -1)" ;;
  esac
  [ "$ok" -eq 1 ] || sleep 5
done
if [ "$ok" -eq 1 ]; then
  echo "DEADMAN: PASS instance=$cid"
else
  echo "DEADMAN: FAIL instance=$cid"
  exit 1
fi
DEADMAN
sed -e "s/@VASTAI_VERSION@/$VASTAI_VERSION/g" -e "s/@UV_VERSION@/$UV_VERSION/g" \
  "$TMP/deadman.sh" >"$TMP/deadman.sh.new"
mv "$TMP/deadman.sh.new" "$TMP/deadman.sh"
chmod +x "$TMP/deadman.sh"
if [ "$PRINT_DEADMAN" = 1 ]; then
  cat "$TMP/deadman.sh"
  exit 0
fi

cat >"$TMP/runcrate-preflight.sh" <<'RCPRE'
#!/usr/bin/env bash
# --provider runcrate: what the Runcrate listing cannot prove, checked on the
# node before the deadman or any payload. /data goes on the large /root volume
# (the container's / is a ~290 GB overlay; the weights alone are 510 GB).
set -u
need_gb=${1:?}
# The Runcrate image's entrypoint runs apt-get update at boot (4+ min from
# za/jnb/1); the remote's own apt-get fails on the lock if it starts first.
apt_busy() {
  grep -qxE 'apt-get|apt|dpkg|unattended-upgr' /proc/[0-9]*/comm 2>/dev/null
}
apt_wait=0
while apt_busy; do
  if [ "$apt_wait" -ge "${AA_RC_APT_WAIT_S:-1200}" ]; then
    echo "RUNCRATE-PREFLIGHT: FAIL apt still running after ${apt_wait}s"
    exit 1
  fi
  sleep 10
  apt_wait=$((apt_wait + 10))
done
echo "RUNCRATE-PREFLIGHT: apt idle after ${apt_wait}s"
names=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)
h200=$(printf '%s\n' "$names" | grep -cx 'NVIDIA H200' || true)
gpus=$(printf '%s\n' "$names" | grep -c . || true)
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
major=${driver%%.*}
case $major in '' | *[!0-9]*) major=0 ;; esac
# SXM: GPU0 has an NVLink to each of the other three (NV18); NVL pairs show one.
links=$(nvidia-smi topo -m 2>/dev/null | awk '$1 == "GPU0"' | grep -o 'NV[0-9][0-9]*' | wc -l | tr -d ' ')
if [ -d /data ] && [ ! -L /data ] && ! mountpoint -q /data 2>/dev/null &&
  [ -z "$(ls -A /data 2>/dev/null)" ]; then
  rmdir /data
fi
if [ ! -e /data ]; then
  mkdir -p /root/aa-data && ln -s /root/aa-data /data
fi
avail=$(df -BG --output=avail /data/ 2>/dev/null | tail -1 | tr -dc '0-9')
avail=${avail:-0}
echo "RUNCRATE-PREFLIGHT: gpus=$gpus h200_sxm=$h200 driver=${driver:-none} gpu0_nvlinks=$links data=$(readlink -f /data) avail_gb=$avail need_gb=$need_gb"
fail=""
[ "$gpus" -eq 4 ] && [ "$h200" -eq 4 ] || fail="$fail gpus"
[ "$major" -ge 580 ] || fail="$fail driver"
[ "${links:-0}" -ge 3 ] || fail="$fail nvlink"
[ "$avail" -ge "$need_gb" ] || fail="$fail disk"
if [ -n "$fail" ]; then
  echo "RUNCRATE-PREFLIGHT: FAIL$fail"
  exit 1
fi
echo "RUNCRATE-PREFLIGHT: PASS"
RCPRE

cat >"$FILTER_PY" <<'PY'
import json
import os
import sys

disk_gb = float(sys.argv[2])
exclude = set()
if len(sys.argv) > 3 and os.path.isfile(sys.argv[3]):
    with open(sys.argv[3]) as handle:
        exclude = {line.strip() for line in handle if line.strip()}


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


def country(value):
    # Vast's geolocation is "City, Region, CC" (for example "Guangdong, CN").
    # The country is the last comma-separated field, not the whole string.
    return str(value or "").split(",")[-1].strip().upper()


with open(sys.argv[1]) as handle:
    rows = json.load(handle)

any_gpu = os.environ.get("AA_ANY_GPU") == "1"
# The 510 GB of weights dominate a short rental, so the cheapest offer can be
# the worst one: a $14.74/h 4xH200 on an 888 Mbit link spends more than the
# whole credit downloading before a single cell runs. Offers below the floor
# are not considered at all.
min_inet = float(os.environ.get("AA_MIN_INET_MBPS") or 0)
ok = [
    row
    for row in rows
    # Vast names the SXM part plain "H200" (the NVL part is "H200 NVL"), so an
    # exact match selects the SXM host and excludes NVL. --setup-host cheap
    # (AA_ANY_GPU=1) takes any single GPU the pinned cu130 stack runs on.
    if (any_gpu or str(row.get("gpu_name", "")).strip().upper() == "H200")
    and int(row.get("num_gpus", 0)) == (1 if any_gpu else 4)
    and major(row.get("driver_version")) >= 580
    and compute_cap(row.get("compute_cap")) >= (8.0 if any_gpu else 9.0)
    and country(row.get("geolocation")) != "CN"
    and str(row.get("machine_id", "")) not in exclude
    and row.get("rentable", True)
    and row.get("dph_total") is not None
    and float(row.get("dph_total") or 0) > 0
    and float(row.get("disk_space", 0) or 0) >= disk_gb
    and float(row.get("inet_down") or 0) >= min_inet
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
            f'inet={int(float(offer.get("inet_down") or 0))}Mbps',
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
HF_HOME_DIR=$HF_HOME_REMOTE
SUITE_AA_SPEED=\${AA_SUITE_AA_SPEED:-}
REPLAY_CONCURRENCIES=\${AA_REPLAY_CONCURRENCIES:-1,10}
# --stage: one short run per piece (setup | sweep | replay | suite); all = the
# whole session. A stage ends the run right after its own gates.
AA_STAGE=\${AA_STAGE:-all}
stage_runs() { [ "\$AA_STAGE" = all ] || [ "\$AA_STAGE" = "\$1" ]; }
stage_done() {
  stop_serving
  if [ -n "\$MEASURE_FAILED" ]; then
    echo "REMOTE: MEASUREMENT-FAILED\$MEASURE_FAILED"
    exit 1
  fi
  echo "STAGE: \$1 DONE"
  echo "REMOTE: DONE \$(date -u +%FT%TZ)"
  exit 0
}
REPLAY_DEADLINE_MIN=\${AA_REPLAY_DEADLINE_MIN:-45}
NATURAL_REPLAY_C=\${AA_NATURAL_REPLAY_C-10}
NATURAL_REPLAY_DEADLINE_MIN=\${AA_NATURAL_REPLAY_DEADLINE_MIN:-60}
VASTAI_VERSION=$VASTAI_VERSION
RENTED_DPH=\${AA_RENTED_DPH:-}
TASK_SUBSET=\${AA_TASK_SUBSET-tools/benchsuite/data/task-subset-aa-session.json}
case "\$TASK_SUBSET" in
  /* | "") ;;
  *) TASK_SUBSET="\$REPO/\$TASK_SUBSET" ;;
esac
DEADLINE_EPOCH=\${AA_DEADLINE_EPOCH:-}
RUN_SECONDS=\${AA_RUN_SECONDS:-}
if [ -z "\$DEADLINE_EPOCH" ] && [ -n "\$RUN_SECONDS" ]; then
  # The budget is a duration from this box's own clock: the launcher host's
  # epoch may be skewed, so never adopt it.
  DEADLINE_EPOCH=\$((\$(date +%s) + RUN_SECONDS))
  echo "DEADLINE: mode=box-clock run_seconds=\$RUN_SECONDS deadline_epoch=\$DEADLINE_EPOCH"
fi
SUITE_DEADLINE_MARGIN=\${AA_SUITE_DEADLINE_MARGIN:-10}
TOKENIZER_FILE=\${AA_TOKENIZER_FILE:-/data/tokenizer.json}
export TMPDIR=\${AA_TMPDIR:-/data/tmp}
export DEBIAN_FRONTEND=noninteractive
export HF_HOME="\$HF_HOME_DIR"
mkdir -p "\$TMPDIR" "\$OUTROOT" "\$EVIDENCE"
cd "\$REPO"
# Liveness contract for the launcher's poll: this pid, and only a live process
# whose cmdline is this script, means the remote is still running. A pgrep from
# the polling ssh command matches itself, which made a dead remote look alive.
printf '%s\n' "\$\$" >/data/run-remote.pid

# The on-box backstop uses Vast's instance-scoped key, never the account key.
stop_onbox() {
  local cid ckey
  cid=\${CONTAINER_ID:-}
  if [ -z "\$cid" ] && [ -r /proc/1/environ ]; then
    cid=\$(tr '\0' '\n' </proc/1/environ | sed -n 's/^CONTAINER_ID=//p' | head -1)
  fi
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
  # vastai exits 0 even when the API answers success:false. It prints
  # "stopping instance <id>." only when the stop was accepted; retry once, then
  # report FAIL rather than claim a stop that did not happen.
  export VASTAI_NO_UPDATE_CHECK=1
  local attempt=0 out ok=0
  while [ "\$attempt" -lt 2 ] && [ "\$ok" -eq 0 ]; do
    attempt=\$((attempt + 1))
    out=\$(VAST_API_KEY=\$ckey /data/venv.dl/uv/uv tool run \\
      --from "vastai==\$VASTAI_VERSION" vastai stop instance "\$cid" 2>&1) || true
    case "\$out" in
      *"stopping instance \$cid."*) ok=1 ;;
      *) echo "SELF-STOP: attempt=\$attempt rejected: \$(printf '%s' "\$out" | tail -1)" ;;
    esac
    [ "\$ok" -eq 1 ] || sleep 5
  done
  if [ "\$ok" -eq 1 ]; then
    echo "SELF-STOP: PASS instance=\$cid (compute billing stops; storage continues)"
  else
    echo "SELF-STOP: FAIL instance=\$cid"
  fi
}

SERVE_PID=""
GPU_SAMPLER_PID=""
stop_gpu_sampler() {
  if [ -n "\$GPU_SAMPLER_PID" ]; then
    kill "\$GPU_SAMPLER_PID" 2>/dev/null || true
    wait "\$GPU_SAMPLER_PID" 2>/dev/null || true
    GPU_SAMPLER_PID=""
  fi
}

# Diagnostic only (never a headline): 1 s GPU utilisation during measurement.
start_gpu_sampler() {
  {
    echo "timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw"
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw \
      --format=csv,noheader -l 1
  } >>"\$EVIDENCE/gpu-util.csv" 2>&1 &
  GPU_SAMPLER_PID=\$!
  echo "GPU-UTIL: sampling pid=\$GPU_SAMPLER_PID interval=1s file=\$EVIDENCE/gpu-util.csv"
}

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
  mkdir -p "\$EVIDENCE"
  # The archive goes before the slow teardown: timeout's kill-after can land
  # while stop_serving waits, and a run with a usable evidence.tgz is worth
  # more than a complete teardown. It is refreshed atomically below.
  cp /data/run.log "\$EVIDENCE/run.log" 2>/dev/null
  cp "\$REPO/superinfer/pins.yaml" "\$EVIDENCE/" 2>/dev/null
  printf '%s\n' "\$GIT_SHA" >"\$EVIDENCE/git-sha.txt"
  for d in suite sweep; do
    [ -d "\$OUTROOT/\$d" ] && cp -r "\$OUTROOT/\$d" "\$EVIDENCE/" 2>/dev/null
  done
  for d in "\$OUTROOT"/agentic-replay*; do
    [ -d "\$d" ] && cp -r "\$d" "\$EVIDENCE/" 2>/dev/null
  done
  tar czf /data/evidence.tgz -C "\$EVIDENCE" . 2>/dev/null
  sha256sum /data/evidence.tgz >/data/evidence.tgz.sha256 2>/dev/null
  [ -z "\${AA_COLLECT_SLEEP_S:-}" ] || sleep "\$AA_COLLECT_SLEEP_S"
  stop_serving
  stop_gpu_sampler
  nvidia-smi >"\$EVIDENCE/nvidia-smi.txt" 2>/dev/null
  META_PY=\${VENV_PY:-}
  { [ -n "\$META_PY" ] && [ -x "\$META_PY" ]; } ||
    META_PY=\$(command -v python3 2>/dev/null || true)
  META_PLAN="\$OUTROOT/sweep-plan.json"
  [ -f "\$META_PLAN" ] || META_PLAN="\$REPO/tools/sweep/plan.json"
  if [ -n "\$META_PY" ] && [ -f /data/run_metadata.py ]; then
    "\$META_PY" /data/run_metadata.py "\$RUN_ID" "\$GIT_SHA" "\$MODEL_ID" \\
      "\$MODEL_REV" "\${AA_RENTED_DPH:-}" "\$REPO" \\
      "\$META_PLAN" "\$EVIDENCE/run-metadata.json" "\$rc" \\
      "\$REPLAY_CONCURRENCIES" "\$REMOTE_STARTED_S" "\${PLAN_HASH:-}" ||
      echo "RUN-METADATA: FAIL"
  else
    echo "RUN-METADATA: SKIP reason=no-python-or-script"
  fi
  (
    cd "\$EVIDENCE" || exit 1
    sha256sum ./* >sha256.txt 2>/dev/null
  )
  # Atomic refresh: a kill during a rewrite must never truncate the archive
  # that the early pass already made usable.
  if tar czf /data/evidence.tgz.new -C "\$EVIDENCE" . 2>/dev/null; then
    mv /data/evidence.tgz.new /data/evidence.tgz
    sha256sum /data/evidence.tgz >/data/evidence.tgz.sha256 2>/dev/null
  fi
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

REMOTE_STARTED_S=\$(date +%s)
echo "REMOTE: run=\$RUN_ID git=\$GIT_SHA model=\$MODEL_ID@\$MODEL_REV start \$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

cat >/data/run_metadata.py <<'PYMETA'
import hashlib
import json
import sys
import time
from pathlib import Path

(
    run_id,
    git_sha,
    model_id,
    model_rev,
    dph,
    repo,
    plan_path,
    out_path,
    rc,
    replay_cs,
    started_s,
    plan_hash,
) = sys.argv[1:13]
plan_bytes = Path(plan_path).read_bytes()
plan = json.loads(plan_bytes)
serving = {"serve": plan.get("serve"), "serving": plan.get("serving")}
repo_path = Path(repo)
suite_profile = {}
suite_hash = None
suite_path = repo_path / "tools/benchsuite/suite.json"
if suite_path.is_file():
    suite_bytes = suite_path.read_bytes()
    suite_hash = hashlib.sha256(suite_bytes).hexdigest()
    suite = json.loads(suite_bytes)
    suite_profile = dict((suite.get("profiles") or {}).get("aa") or {})
    suite_profile["name"] = "aa"
reference_path = (
    repo_path / "tools/benchsuite/data/aa-reference/deepseek-v4.1-flash-1017.json"
)
reference_profile = None
reference_index = None
if reference_path.is_file():
    reference_bytes = reference_path.read_bytes()
    reference = json.loads(reference_bytes)
    reference_index = reference.get("index_version")
    reference_profile = (
        f"{reference_index}:"
        f"{hashlib.sha256(reference_bytes).hexdigest()[:12]}"
    )
cells = []
aa = plan.get("aa") or {}
for workload in aa.get("workloads") or []:
    if workload.get("not_aa"):
        continue
    for concurrency in aa.get("concurrency") or []:
        cells.append(
            {
                "workload": workload.get("id"),
                "concurrency": concurrency,
                "input_len": workload.get("input_len"),
                "output_len": workload.get("output_len"),
                "num_prompts": workload.get("num_prompts"),
            }
        )
dph_value = float(dph) if dph else None
sampling_profile = {
    "sweep": plan.get("sampling"),
    "suite": suite_profile,
    "replay": {
        "temperature": 0,
        "top_p": 1,
        "ignore_eos": True,
        "max_tokens": "replay_max_tokens",
    },
}
meta = {
    "schema": "aa-session-run-metadata-v1",
    "run_id": run_id,
    "git_sha": git_sha,
    "model": model_id,
    "model_revision": model_rev,
    "node_usd_per_hour": dph_value,
    "rented_usd_per_hour": dph_value,
    "node_usd_per_s": dph_value / 3600 if dph_value else None,
    "task_rows": "suite/tasks.jsonl",
    "gpu_util": "gpu-util.csv",
    "reference_profile": reference_profile,
    "reference_index_version": reference_index,
    "suite_hash": suite_hash,
    "sampling_profile": sampling_profile,
    "plan": {
        "path": "tools/sweep/plan.json",
        "sha256": hashlib.sha256(plan_bytes).hexdigest(),
    },
    "plan_hash": plan_hash or None,
    "vastai_cli_version": (
        Path("/data/vastai-cli-version.txt").read_text().strip()
        if Path("/data/vastai-cli-version.txt").is_file()
        else None
    ),
    "serving": {
        "mode": (plan.get("serving") or {}).get("mode"),
        "name": (plan.get("serving") or {}).get("name"),
        "sha256": hashlib.sha256(
            json.dumps(serving, sort_keys=True).encode()
        ).hexdigest(),
    },
    "sampling": plan.get("sampling"),
    "suite_profile": suite_profile,
    "sweep_cells": cells,
    "replay_concurrencies": [
        int(part) for part in replay_cs.split(",") if part.strip()
    ],
    "started_at_s": int(started_s) if started_s else None,
    "finished_at_s": int(time.time()),
    "status_rc": int(rc),
    "labels": {
        "gpu_util": "diagnostic, never a headline",
        "window": "one run, not AA's 5-day mean of six-hourly runs",
    },
}
Path(out_path).write_text(json.dumps(meta, indent=2) + "\n")
print(
    f"RUN-METADATA: PASS dph={meta['node_usd_per_hour']} "
    f"plan_sha256={meta['plan']['sha256'][:12]} "
    f"serving_sha256={meta['serving']['sha256'][:12]} cells={len(cells)}"
)
PYMETA

cat >/data/freeze_check.py <<'PYFREEZE'
import sys


def parse(path):
    pins = {}
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, _, version = line.partition("==")
            key = name.split("[")[0].lower().replace("_", "-").replace(".", "-")
            pins[key] = version.split(";")[0].strip()
    return pins


before = parse(sys.argv[1])
after = parse(sys.argv[2])
changed = [(key, before[key], after.get(key)) for key in before if key not in after or after[key] != before[key]]
added = sorted(key for key in after if key not in before)
for key, old, new in changed[:20]:
    print(f"FREEZE-DIFF: CHANGED {key} {old} -> {new}")
print(f"FREEZE-DIFF: changed={len(changed)} added={len(added)} total_before={len(before)}")
print("FREEZE-DIFF: added " + " ".join(added) if added else "FREEZE-DIFF: added none")
sys.exit(1 if changed else 0)
PYFREEZE

# Everything below that needs python3 runs after the setup block (or the
# rehearsal's venv shim is on PATH). The official vLLM image already has the
# build tools; a nvidia/cuda:*-base image has none, so apt only runs for what
# is actually missing.
if [ "\${AA_SKIP_SETUP:-0}" != 1 ]; then
  # The official vLLM image exports UV_OVERRIDE=/etc/uv-overrides.txt, an
  # unhashed nvidia-nccl pin it needs for its own build (docker/Dockerfile).
  # uv applies it to every resolution, so --require-hashes can never be
  # satisfied; runtime_venv.sh drops the image's UV_* for the same reason.
  for v in \$(compgen -e | grep '^UV_' || true); do unset "\$v"; done
  export UV_HTTP_TIMEOUT=500 UV_NO_CONFIG=1
  echo "UV-ENV: dropped the image's UV_* (UV_OVERRIDE would defeat --require-hashes)"
  NEED=
  for tool in python3 gcc curl git; do
    command -v "\$tool" >/dev/null 2>&1 || NEED="\$NEED \$tool"
  done
  ls /usr/include/python3.12/Python.h >/dev/null 2>&1 ||
    NEED="\$NEED python3.12-dev libc6-dev"
  if [ -n "\$NEED" ]; then
    echo "SETUP-PKGS: installing\$NEED"
    timeout -k 60 300 apt-get update -qq
    # shellcheck disable=SC2086 # deliberate word split of the missing list
    timeout -k 60 900 apt-get install -y -qq ca-certificates \$NEED
  else
    echo "SETUP-PKGS: image already has python3 gcc curl git headers"
  fi
  if [ ! -x /data/venv.dl/uv/uv ]; then
    curl -LsSf "https://astral.sh/uv/\$AA_UV_VERSION/install.sh" |
      env UV_INSTALL_DIR=/data/venv.dl/uv UV_NO_MODIFY_PATH=1 sh
  fi
  UV_GOT=\$(/data/venv.dl/uv/uv --version 2>/dev/null | awk '{print \$2}')
  if [ "\$UV_GOT" != "\$AA_UV_VERSION" ]; then
    echo "STEP: uv FAIL reason=version-mismatch want=\$AA_UV_VERSION got=\${UV_GOT:-none}"
    exit 1
  fi
  echo "UV: \$UV_GOT (pinned)"
  # Every tee below captures its command's rc explicitly: with pipefail, a
  # failing command would otherwise abort before the STEP FAIL line is printed.
  rc=0
  timeout -k 60 900 superinfer/align/runtime_venv.sh /data/venv 2>&1 |
    tee "\$EVIDENCE/runtime_venv.log" || rc=\$?
  if [ "\$rc" -ne 0 ] ||
    ! grep -q '^RUNTIME-VENV PASS' "\$EVIDENCE/runtime_venv.log"; then
    echo "STEP: runtime_venv FAIL rc=\$rc reason=no-RUNTIME-VENV-PASS"
    exit 1
  fi
  # The benchmark client needs pandas in the serving venv (vllm bench's custom
  # loader imports it there). Resolve its closure against the runtime lock's
  # pins (six included) so no pre-existing package moves, then prove it with the
  # freeze diff: a hand-pinned six==1.16.0 silently downgraded the locked 1.17.0.
  UVBIN=/data/venv.dl/uv/uv
  LOCK="\$REPO/superinfer/align/runtime.lock.txt"
  "\$UVBIN" pip freeze --python /data/venv/bin/python >/data/runtime-freeze.before
  grep -oE '^[A-Za-z0-9_.-]+==[^ ]+' "\$LOCK" >/data/runtime-constraints.txt
  [ -s /data/runtime-constraints.txt ] ||
    { echo "STEP: pandas FAIL reason=no-runtime-lock-constraints"; exit 1; }
  rc=0
  printf 'pandas==2.2.3\n' |
    timeout -k 60 300 "\$UVBIN" pip compile --python /data/venv/bin/python \
      --constraint /data/runtime-constraints.txt --generate-hashes \
      -o /data/pandas.lock - || rc=\$?
  [ "\$rc" -eq 0 ] || { echo "STEP: pandas FAIL reason=compile rc=\$rc"; exit 1; }
  rc=0
  # --no-deps: pandas.lock is already the complete compiled closure, so there
  # is nothing left to resolve. Without it uv re-resolves against the live
  # environment, pulls in the installed torch's own requirements, and refuses
  # the run because nvidia-nccl-cu13 has no hash in *this* file (it has one in
  # the runtime lock). Hashes are still enforced for everything installed.
  timeout -k 60 600 "\$UVBIN" pip install -q --python /data/venv/bin/python \
    --no-deps --require-hashes -r /data/pandas.lock || rc=\$?
  [ "\$rc" -eq 0 ] || { echo "STEP: pandas FAIL reason=install rc=\$rc"; exit 1; }
  timeout -k 60 60 "\$UVBIN" pip freeze --python /data/venv/bin/python >/data/runtime-freeze.after
  rc=0
  /data/venv/bin/python /data/freeze_check.py /data/runtime-freeze.before \
    /data/runtime-freeze.after | tee "\$EVIDENCE/venv-freeze.log" || rc=\$?
  if [ "\$rc" -ne 0 ] ||
    ! grep -q '^FREEZE-DIFF: changed=0 ' "\$EVIDENCE/venv-freeze.log"; then
    echo "STEP: venv_freeze FAIL rc=\$rc reason=runtime-package-changed"
    exit 1
  fi
  # Grading runs in its own hash-locked venv so its numpy cannot influence (or
  # be influenced by) the serving runtime. run_suite's grader needs pytest too;
  # its pins come from the runtime lock, never hand-pinned.
  "\$UVBIN" venv --python 3.12 /data/grader-venv
  grep -oE '^(pytest|iniconfig|pluggy|packaging|pygments)==[^ ]+' "\$LOCK" \
    >/data/grader-constraints.txt
  grep -q '^pytest==' /data/grader-constraints.txt ||
    { echo "STEP: grader FAIL reason=pytest-not-in-runtime-lock"; exit 1; }
  rc=0
  printf 'numpy==2.2.6\npytest\n' |
    timeout -k 60 300 "\$UVBIN" pip compile --python /data/grader-venv/bin/python \
      --constraint /data/grader-constraints.txt --generate-hashes \
      -o /data/grader.lock - || rc=\$?
  [ "\$rc" -eq 0 ] || { echo "STEP: grader FAIL reason=compile rc=\$rc"; exit 1; }
  rc=0
  timeout -k 60 600 "\$UVBIN" pip install -q --python /data/grader-venv/bin/python \
    --no-deps --require-hashes -r /data/grader.lock || rc=\$?
  [ "\$rc" -eq 0 ] || { echo "STEP: grader FAIL reason=install rc=\$rc"; exit 1; }
  # The on-box stop path runs this exact CLI; a floating version made its
  # success:false handling untestable.
  export VASTAI_NO_UPDATE_CHECK=1
  if timeout -k 60 300 "\$UVBIN" tool install --quiet "vastai==\$VASTAI_VERSION" 2>/dev/null; then
    VASTAI_ACTUAL=\$("\$UVBIN" tool run vastai --version 2>/dev/null | head -1 || true)
    [ -n "\$VASTAI_ACTUAL" ] || VASTAI_ACTUAL="vastai==\$VASTAI_VERSION"
    printf '%s\n' "\$VASTAI_ACTUAL" >/data/vastai-cli-version.txt
    echo "VASTAI-CLI: PASS pin=\$VASTAI_VERSION version=\$VASTAI_ACTUAL"
  else
    echo "VASTAI-CLI: FAIL pin=\$VASTAI_VERSION (on-box stop unavailable; local destroy remains)"
  fi
fi
VENV_PY=\${VENV_PY:-/data/venv/bin/python}
[ -x "\$VENV_PY" ] || VENV_PY=\$(command -v python3)
VENV_BIN=\$(dirname "\$VENV_PY")
GRADER_PY=\${AA_GRADER_PY:-/data/grader-venv/bin/python}
export VENV_PY
export PATH="\$VENV_BIN:\$PATH"
# The pinned stack is CUDA 13 (torch cu130) but the image's LD_LIBRARY_PATH
# points at its own CUDA 12.8, and NVRTC 13 searches that path for
# libnvrtc-builtins.so.13.0: without the wheel's lib dir every JIT compile
# fails ("failed to open libnvrtc-builtins.so.13.0") and the humming MoE
# kernels take all 4 workers down at serve start. Exported here so the sweep's
# own servers and every child inherit it.
CU13_LIB=\${AA_CU13_LIB:-}
[ -n "\$CU13_LIB" ] || CU13_LIB=\$("\$VENV_PY" -c 'import glob, os, sysconfig
for root in {sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]}:
    hit = glob.glob(os.path.join(root, "nvidia", "cu13", "lib"))
    if hit:
        print(hit[0])
        break' 2>/dev/null || true)
if [ -n "\$CU13_LIB" ] && [ -d "\$CU13_LIB" ]; then
  export LD_LIBRARY_PATH="\$CU13_LIB\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
  echo "NVRTC-PATH: PASS cu13_lib=\$CU13_LIB"
else
  echo "NVRTC-PATH: FAIL reason=no-nvidia-cu13-lib-in-venv"
  exit 1
fi
# DeepGEMM's deep_jit shells out to CUDA_HOME/bin/nvcc, and its kernels include
# CCCL headers from that toolkit's own include/. The venv's pip toolchain pairs
# nvcc 13.4 with CCCL 13.3, which fails cuda_toolkit.h's compatibility guard
# ("CUDA compiler and CUDA toolkit headers are incompatible") at the first MoE
# GEMM -- after the 510 GB of weights are loaded. The official image ships a
# self-consistent toolkit, so prefer it whenever its major matches torch's, and
# fall back to the venv only when it does not (a base image with no nvcc).
TORCH_CUDA_MAJOR=\${AA_TORCH_CUDA_MAJOR:-\$("\$VENV_PY" -c 'import torch; print((torch.version.cuda or "").split(".")[0])' 2>/dev/null || true)}
VENV_CUDA_HOME="\${CU13_LIB%/lib}"
CUDA_HOME=
for cand in "\${AA_CUDA_HOME:-}" /usr/local/cuda "\$VENV_CUDA_HOME"; do
  [ -n "\$cand" ] && [ -x "\$cand/bin/nvcc" ] || continue
  cand_major=\$("\$cand/bin/nvcc" --version 2>/dev/null |
    sed -nE 's/.*release ([0-9]+)\..*/\1/p' | head -1)
  if [ -n "\$TORCH_CUDA_MAJOR" ] && [ "\$cand_major" != "\$TORCH_CUDA_MAJOR" ]; then
    echo "NVCC-PATH: skip \$cand (nvcc \$cand_major, torch cuda \$TORCH_CUDA_MAJOR)"
    continue
  fi
  CUDA_HOME=\$cand
  break
done
if [ -z "\$CUDA_HOME" ]; then
  echo "NVCC-PATH: FAIL reason=no-nvcc-matching-torch torch_cuda=\${TORCH_CUDA_MAJOR:-unknown}"
  exit 1
fi
export CUDA_HOME
export PATH="\$CUDA_HOME/bin:\$PATH"
echo "NVCC-PATH: PASS cuda_home=\$CUDA_HOME nvcc=\$("\$CUDA_HOME/bin/nvcc" --version | sed -nE 's/.*release ([0-9.]+).*/\1/p' | head -1) torch_cuda=\${TORCH_CUDA_MAJOR:-unknown}"

# Both JIT backends compile for the serving arch here, before the weights:
# every JIT break so far (nvrtc builtins, then nvcc) surfaced only after a
# 9-16 minute download and a full model load.
cat >/data/jit_probe.py <<'PYJIT'
import os
import subprocess
import sys
import tempfile

arch = sys.argv[1] if len(sys.argv) > 1 else "90a"
src = 'extern "C" __global__ void k(float* o){ o[threadIdx.x] = 1.0f; }'
# The nvcc probe must include a CCCL header the way DeepGEMM's kernels do:
# cuda_toolkit.h compares the compiler against the toolkit headers, and a
# trivial kernel never pulls it in. A venv pairing nvcc 13.4 with CCCL 13.3
# compiled this file's predecessor happily and then failed inside the engine.
nvcc_src = (
    "#include <cuda/std/utility>\n"
    'extern "C" __global__ void k(float* o){ o[threadIdx.x] = 1.0f; }\n'
)
ok = True

try:
    from humming.jit.compiler import NVRTCCompiler

    out = NVRTCCompiler().compile(src, arch, "k")
    print(f"JIT-PROBE: humming=PASS sm_{arch} {out}")
except Exception as exc:
    ok = False
    print(f"JIT-PROBE: humming=FAIL {type(exc).__name__} {str(exc)[:300]}")

home = os.environ.get("CUDA_HOME", "")
nvcc = os.path.join(home, "bin", "nvcc")
with tempfile.TemporaryDirectory() as work:
    cu = os.path.join(work, "k.cu")
    cubin = os.path.join(work, "k.cubin")
    with open(cu, "w") as handle:
        handle.write(nvcc_src)
    try:
        proc = subprocess.run(
            [nvcc, f"-arch=sm_{arch}", "-cubin", "-o", cubin, cu],
            capture_output=True,
            text=True,
            timeout=300,
        )
        size = os.path.getsize(cubin) if os.path.exists(cubin) else 0
        if proc.returncode == 0 and size > 0:
            print(f"JIT-PROBE: nvcc=PASS sm_{arch} {size} bytes {nvcc}")
        else:
            ok = False
            print(
                f"JIT-PROBE: nvcc=FAIL rc={proc.returncode} {nvcc} "
                f"{(proc.stderr or proc.stdout).strip()[:300]}"
            )
    except (OSError, subprocess.SubprocessError) as exc:
        ok = False
        print(f"JIT-PROBE: nvcc=FAIL {type(exc).__name__} {str(exc)[:200]}")

# The strongest cheap check: compile the header chain of the translation unit
# that actually failed on a 4xH200 (deep_gemm/impls/sm90_tf32_hc_prenorm_gemm.cuh
# -> cutlass/fast_math.h -> cccl -> cuda_toolkit.h). No GPU is needed: the guard
# compares compiler and headers. An unrelated compile error is reported but does
# not gate, so this cannot invent a new false blocker.
inc = ""
for root in sys.path:
    cand = os.path.join(root, "vllm", "third_party", "deep_gemm", "include")
    if os.path.isdir(cand):
        inc = cand
        break
if not inc:
    print("JIT-PROBE: deepgemm=SKIP reason=no-deep_gemm-include-dir")
elif not os.path.exists(nvcc):
    print("JIT-PROBE: deepgemm=SKIP reason=no-nvcc")
else:
    impl = "deep_gemm/impls/sm90_tf32_hc_prenorm_gemm.cuh"
    with tempfile.TemporaryDirectory() as work:
        cu = os.path.join(work, "dg.cu")
        with open(cu, "w") as handle:
            handle.write(f"#include <{impl}>\n")
        proc = subprocess.run(
            [nvcc, f"-arch=sm_{arch}", "-cubin", "-o", os.path.join(work, "dg.cubin"),
             "-I", inc, "-O3", cu],
            capture_output=True,
            text=True,
            timeout=600,
        )
        err = (proc.stderr or proc.stdout).strip()
        if proc.returncode == 0:
            print(f"JIT-PROBE: deepgemm=PASS sm_{arch} {impl}")
        elif "incompatible" in err:
            ok = False
            print(
                f"JIT-PROBE: deepgemm=FAIL toolkit-mismatch {impl} "
                f"{err.splitlines()[-1][:200] if err else ''}"
            )
        else:
            print(
                f"JIT-PROBE: deepgemm=WARN rc={proc.returncode} (not gating) "
                f"{err.splitlines()[-1][:200] if err else ''}"
            )

print("JIT-PROBE: PASS" if ok else "JIT-PROBE: FAIL")
sys.exit(0 if ok else 1)
PYJIT
command -v python3 >/dev/null ||
  { echo "STEP: python3 FAIL reason=missing-after-setup"; exit 1; }
python3 --version
[ -x "\$GRADER_PY" ] ||
  { echo "STEP: grader FAIL reason=missing-grader-python path=\$GRADER_PY"; exit 1; }
if [ "\${AA_SKIP_SETUP:-0}" != 1 ]; then
  rc=0
  "\$VENV_PY" -c 'import pandas; print("PANDAS: PASS version=" + pandas.__version__)' |
    tee "\$EVIDENCE/pandas.log" || rc=\$?
  if [ "\$rc" -ne 0 ] || ! grep -q '^PANDAS: PASS' "\$EVIDENCE/pandas.log"; then
    echo "STEP: pandas FAIL rc=\$rc"
    exit 1
  fi
  # run_suite --grader-python imports pytest from this venv; prove both imports
  # before any GPU time is spent.
  rc=0
  "\$GRADER_PY" -c 'import numpy, pytest; print("GRADER: PASS numpy=" + numpy.__version__ + " pytest=" + pytest.__version__)' |
    tee "\$EVIDENCE/grader.log" || rc=\$?
  if [ "\$rc" -ne 0 ] ||
    ! grep -q '^GRADER: PASS numpy=2.2.6 pytest=' "\$EVIDENCE/grader.log"; then
    echo "STEP: grader FAIL rc=\$rc reason=not-numpy-2.2.6-and-pytest"
    exit 1
  fi
fi

# The on-box deadman must have resolved the instance id and key before any GPU
# time: a SKIP means a dead launcher cannot stop billing.
DEADMAN_LOG=\${AA_DEADMAN_LOG:-/data/deadman.log}
DEADMAN_ARMED=0
for _ in \$(seq 1 "\${AA_DEADMAN_TRIES:-30}"); do
  if grep -q '^DEADMAN: SKIP' "\$DEADMAN_LOG" 2>/dev/null; then
    echo "DEADMAN: SKIP-OBSERVED"
    break
  fi
  if grep -q '^DEADMAN: ARMED' "\$DEADMAN_LOG" 2>/dev/null; then
    DEADMAN_ARMED=1
    break
  fi
  sleep "\${AA_DEADMAN_WAIT:-2}"
done
if [ "\$DEADMAN_ARMED" -ne 1 ]; then
  echo "STEP: deadman FAIL reason=not-armed log=\$DEADMAN_LOG"
  exit 1
fi
echo "DEADMAN: ARMED confirmed"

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
  SERVE_STARTED_AT=\$(date +%s)
  if [ -n "\${AA_SERVE_CMD:-}" ]; then
    bash -c "\$AA_SERVE_CMD" >"\$EVIDENCE/serve.log" 2>&1 &
  else
    # One serving config for the launcher and the sweep: both come from
    # tools/sweep/plan.json (serve dict + serving.env + the superinfer shim).
    # Ambient VLLM_/SUPERINFER_ variables are stripped first: the sweep builds
    # its env from plan.json only, and an ambient value would make the two
    # servers diverge silently.
    for key in \$(compgen -v); do
      case "\$key" in
        VLLM_* | SUPERINFER_*) unset "\$key" ;;
      esac
    done
    unset PYTHONPATH
    set -a
    # shellcheck disable=SC1091
    . /data/serve.env
    set +a
    export PYTHONPATH="\$OUTROOT/serving/python"
    SERVE_ARGS=()
    while IFS= read -r arg; do
      SERVE_ARGS+=("\$arg")
    done < /data/serve.argv
    HF_HUB_OFFLINE=1 "\$VENV_BIN/vllm" serve "\${SERVE_ARGS[@]}" \\
      >>"\$EVIDENCE/serve.log" 2>&1 &
  fi
  SERVE_PID=\$!
  for _ in \$(seq 1 \${AA_HEALTH_TRIES:-300}); do
    if curl -sf -o /dev/null --max-time 2 "http://127.0.0.1:\$PORT/health" 2>/dev/null; then
      echo "serve: ready pid=\$SERVE_PID"
      # Engine init is the last unmeasured chunk of paid bring-up: report
      # where it went, from the server's own log, while it is still here.
      "\$VENV_PY" /data/serve_timing.py "\$EVIDENCE/serve.log" \
        "\$((\$(date +%s) - SERVE_STARTED_AT))" || true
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

# One serving config for the launcher, the sweep, the replay and the suite: all
# derive it from tools/sweep/plan.json's serve + serving blocks. scripts/
# serve_config.py renders that to a CLI argv and an env file and makes the same
# superinfer-only PYTHONPATH shim the sweep builds (without it needs_superinfer
# flags silently resolve off).
"\$VENV_PY" /data/serve_config.py "\$REPO/tools/sweep/plan.json" \
  "\$OUTROOT/serving/python" "\$PORT" "\$REPO" /data |
  tee "\$EVIDENCE/serve-config.log"
grep -q '^SERVE-CONFIG: ' "\$EVIDENCE/serve-config.log" ||
  { echo "STEP: serve_config FAIL"; exit 1; }
# Flag names are version-sensitive, and the server that uses this argv only
# starts after the 510 GB download. Ask the pinned vLLM now (about 8s) rather
# than discovering a renamed flag once the expensive part is paid for.
if [ "\${AA_SKIP_SERVE_ARGV:-0}" = 1 ]; then
  echo "SERVE-ARGV: SKIPPED (AA_SKIP_SERVE_ARGV)"
else
  run_step serve_argv "\$VENV_PY" /data/check_serve_argv.py /data/serve.argv \
    "\$VENV_BIN/vllm"
fi
REQUIRED_FLAGS=\$("\$VENV_PY" - "\$REPO/tools/sweep/plan.json" <<'PYREQ'
import json
import sys

with open(sys.argv[1]) as handle:
    plan = json.load(handle)
env = (plan.get("serving") or {}).get("env") or {}
required = sorted(k for k, v in env.items() if k.startswith("SUPERINFER_") and str(v) == "1")
print(" ".join(required))
PYREQ
)
[ -n "\$REQUIRED_FLAGS" ] ||
  { echo "STEP: serve_config FAIL reason=no-required-superinfer-flags"; exit 1; }
echo "SERVE-CONFIG: required_flags=\$(echo \$REQUIRED_FLAGS | wc -w)"

# Both JIT compilers before the 510 GB download: a broken toolchain then
# costs seconds, not the weights plus a model load.
if [ "\${AA_SKIP_JIT_PROBE:-0}" = 1 ]; then
  echo "JIT-PROBE: SKIPPED (AA_SKIP_JIT_PROBE)"
else
  run_step jit_probe "\$VENV_PY" /data/jit_probe.py "\${AA_JIT_ARCH:-90a}"
  grep -q '^JIT-PROBE: PASS' "\$EVIDENCE/jit_probe.log" ||
    { echo "STEP: jit_probe FAIL reason=no-jit-probe-pass"; exit 1; }
fi

run_step node_check bash superinfer/align/node_check.sh --overlay
grep -q '^ALIGN-NODE PASS' "\$EVIDENCE/node_check.log" ||
  { echo "STEP: node_check FAIL reason=no-align-node-pass"; exit 1; }
if [ "\$AA_STAGE" = setup ]; then
  echo "STAGE: setup DONE"
  echo "REMOTE: DONE \$(date -u +%FT%TZ)"
  exit 0
fi

if [ "\${AA_SKIP_WEIGHTS:-0}" = 1 ]; then
  echo "WEIGHTS-HASH: SKIPPED (rehearsal)"
else
  cat >/data/weights_check.py <<'PY'
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

repo, revision, home = sys.argv[1], sys.argv[2], sys.argv[3]
workers = int(os.environ.get("AA_HASH_WORKERS") or min(8, os.cpu_count() or 1))
os.environ.setdefault("HF_HOME", home)
# The repo is Xet-backed and hf-xet is in the runtime lock, so this is the
# documented switch for its higher-concurrency download path. 510 GB is the
# single largest cost of bring-up.
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
started = time.monotonic()
path = Path(snapshot_download(repo_id=repo, revision=revision, max_workers=32))
fetch_s = time.monotonic() - started
info = HfApi().model_info(repo, revision=revision, files_metadata=True)
expected = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs is not None}
if not expected:
    print("WEIGHTS-HASH: FAIL reason=no-lfs-metadata")
    sys.exit(1)


def check(item):
    rel, want = item
    target = path / rel
    if not target.is_file():
        return rel, "missing", 0
    digest = hashlib.sha256()
    size = 0
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    return rel, (None if digest.hexdigest() == want else "mismatch"), size


# Hashing 510 GB in one process runs at about 1.75 GB/s (measured): nearly five
# minutes of a rented node. One process per file is disk-bound instead.
bad = []
checked = 0
hashed_bytes = 0
hash_started = time.monotonic()
with ProcessPoolExecutor(workers) as pool:
    for rel, why, size in pool.map(check, sorted(expected.items())):
        if why:
            bad.append((rel, why))
            continue
        checked += 1
        hashed_bytes += size
hash_s = time.monotonic() - hash_started
rate = (hashed_bytes / 1e9 / hash_s) if hash_s > 0 else 0
print(
    f"WEIGHTS-TIME: fetch={fetch_s / 60:.1f}min hash={hash_s / 60:.1f}min "
    f"workers={workers} hash_rate={rate:.2f}GB/s xet_high_perf="
    f"{os.environ.get('HF_XET_HIGH_PERFORMANCE')}"
)
print(f"WEIGHTS-HASH: path={path} lfs_files={len(expected)} checked={checked} bad={len(bad)}")
for rel, why in bad[:10]:
    print(f"WEIGHTS-HASH: BAD {rel} {why}")
if bad:
    print("WEIGHTS-HASH: FAIL")
    sys.exit(1)
Path("/data/model-path").write_text(str(path) + "\n")
print("WEIGHTS-HASH: PASS")
PY
  # The boot-time prefetch (--onstart-cmd) is still running. Do not wait it
  # out: decide early whether this host can finish 510 GB inside the bring-up
  # budget, and if it cannot, give up on the host instead of paying H200 rates
  # to watch a slow link. There is no cheaper fallback on the same box.
  cat >/data/prefetch_guard.sh <<'GUARD'
#!/usr/bin/env bash
set -u
HF_DIR=\${1:?hf dir}
TOTAL_GB=\${AA_WEIGHTS_TOTAL_GB:-510.3}
BUDGET_MIN=\${AA_WEIGHTS_BUDGET_MIN:-15}
BUDGET_S=\$((BUDGET_MIN * 60))
WARMUP_S=\${AA_WEIGHTS_WARMUP_S:-90}
POLL_S=\${AA_WEIGHTS_POLL_S:-30}
LOG=\${AA_PREFETCH_LOG:-/data/weights-prefetch.log}
RCFILE=\${AA_PREFETCH_RCFILE:-/data/weights-prefetch.rc}
STARTED=\${AA_PREFETCH_STARTED:-/data/weights-prefetch.started}

if [ ! -f "\$LOG" ]; then
  echo "WEIGHTS-PREFETCH: none (boot prefetch off or unsupported image)"
  exit 0
fi

start=\$(cat "\$STARTED" 2>/dev/null || true)
case "\$start" in '' | *[!0-9]*) start=\$(date +%s) ;; esac
total=\$(awk -v g="\$TOTAL_GB" 'BEGIN { printf "%.0f", g * 1000000000 }')
need_mb=\$(awk -v t="\$total" -v b="\$BUDGET_S" 'BEGIN { printf "%.0f", t / b / 1000000 }')
echo "WEIGHTS-RATE: budget=\${BUDGET_MIN}min total=\${TOTAL_GB}GB need=\${need_mb}MB/s"

while :; do
  now=\$(date +%s)
  elapsed=\$((now - start))
  bytes=\$(du -sb "\$HF_DIR" 2>/dev/null | cut -f1)
  case "\$bytes" in '' | *[!0-9]*) bytes=0 ;; esac
  got_gb=\$(awk -v b="\$bytes" 'BEGIN { printf "%.1f", b / 1000000000 }')
  if [ -f "\$RCFILE" ]; then
    rc=\$(cat "\$RCFILE" 2>/dev/null || echo unknown)
    if [ "\$rc" = 0 ]; then
      echo "WEIGHTS-PREFETCH: rc=0 elapsed=\${elapsed}s got=\${got_gb}GB"
      exit 0
    fi
    # A hard download failure. Retrying on this host is the same host.
    echo "WEIGHTS-RATE: FAIL rc=\$rc elapsed=\${elapsed}s got=\${got_gb}GB"
    tail -3 "\$LOG" 2>/dev/null | sed 's/^/WEIGHTS-PREFETCH: /' || true
    exit 7
  fi
  if [ "\$elapsed" -ge "\$WARMUP_S" ]; then
    rate_mb=\$(awk -v b="\$bytes" -v t="\$elapsed" \
      'BEGIN { printf "%.1f", (t > 0) ? b / t / 1000000 : 0 }')
    eta_min=\$(awk -v b="\$bytes" -v t="\$elapsed" -v tot="\$total" \
      'BEGIN {
        r = (t > 0) ? b / t : 0
        if (r <= 0) { print "never"; exit }
        printf "%.1f", (t + (tot - b) / r) / 60
      }')
    eta_txt=\${eta_min}min
    [ "\$eta_min" = never ] && eta_txt=never
    echo "WEIGHTS-RATE: elapsed=\${elapsed}s got=\${got_gb}GB rate=\${rate_mb}MB/s need=\${need_mb}MB/s eta=\${eta_txt} budget=\${BUDGET_MIN}min"
    if [ "\$eta_min" = never ] ||
      awk -v e="\$eta_min" -v b="\$BUDGET_MIN" 'BEGIN { exit !(e > b) }'; then
      echo "WEIGHTS-RATE: SLOW measured=\${rate_mb}MB/s need=\${need_mb}MB/s eta=\${eta_txt} budget=\${BUDGET_MIN}min"
      exit 7
    fi
  fi
  sleep "\$POLL_S"
done
GUARD
  GUARD_RC=0
  bash /data/prefetch_guard.sh "\$HF_HOME_DIR" 2>&1 |
    tee -a "\$EVIDENCE/weights-rate.log" || true
  GUARD_RC=\${PIPESTATUS[0]}
  if [ "\$GUARD_RC" = 7 ]; then
    # Exit 7 is the launcher's slow-host signal: it records the machine_id and
    # destroys instead of letting the download bill to the cap.
    echo "STEP: weights FAIL reason=slow-host"
    exit 7
  fi
  run_step weights timeout -k 60 1800 "\$VENV_PY" /data/weights_check.py \
    "\$MODEL_ID" "\$MODEL_REV" "\$HF_HOME_DIR"
  grep -q '^WEIGHTS-HASH: PASS' "\$EVIDENCE/weights.log" ||
    { echo "STEP: weights FAIL reason=no-pass"; exit 1; }
fi

cat >/data/flag_probe.py <<'PYPROBE'
import importlib.util
import os
import sys

pid, required, shim = sys.argv[1], sys.argv[2].split(), sys.argv[3]
cu13 = sys.argv[4] if len(sys.argv) > 4 else ""
try:
    with open(f"/proc/{pid}/environ", "rb") as handle:
        raw = handle.read().decode("utf-8", "replace")
except OSError as exc:
    print(f"FLAG-PROBE: FAIL reason=no-server-environ pid={pid} {exc}")
    sys.exit(1)
env = dict(part.split("=", 1) for part in raw.split("\0") if "=" in part)
missing = [name for name in required if env.get(name) != "1"]
if shim not in env.get("PYTHONPATH", "").split(":"):
    missing.append("PYTHONPATH-shim")
# Without the cu13 lib dir the humming MoE kernels cannot JIT-compile.
if cu13 and cu13 not in env.get("LD_LIBRARY_PATH", "").split(":"):
    missing.append("LD_LIBRARY_PATH-cu13")
if importlib.util.find_spec("superinfer") is None:
    print("FLAG-PROBE: FAIL reason=superinfer-not-importable")
    sys.exit(1)
from vllm import superinfer_flags

off = [name for name in required if not superinfer_flags.flag(name)]
print(
    f"FLAG-PROBE: cu13={'yes' if cu13 and 'LD_LIBRARY_PATH-cu13' not in missing else 'no'} "
    f"required={len(required)} server_env={len(required) - len(missing)}"
    f"/{len(required)} resolved_on={len(required) - len(off)}/{len(required)}"
)
if missing:
    print("FLAG-PROBE: FAIL server-env " + " ".join(sorted(missing)))
    sys.exit(1)
if off:
    print("FLAG-PROBE: FAIL resolved-off " + " ".join(off))
    sys.exit(1)
print("FLAG-PROBE: PASS")
PYPROBE

# The second turn of a two-turn chat shares a long prefix with the first. It
# must report a prompt-cache hit in usage.prompt_tokens_details.cached_tokens;
# without --enable-prompt-tokens-details the server omits the field, and the
# scorecard's cache-hit input would silently be NO-DATA. This fails the serve
# check before any measurement runs.
cat >/data/cache_probe.py <<'PYCACHE'
import json
import sys
import urllib.request

base = sys.argv[1].rstrip("/")
model = sys.argv[2]
prefix = "Shared cache preflight system prompt. " * 400


def ask(messages):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": 4,
        "temperature": 0,
        "stream": False,
    }
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


system = {"role": "system", "content": prefix}
first_user = {"role": "user", "content": "First turn."}
first = ask([system, first_user])
reply = (first.get("choices") or [{}])[0].get("message") or {}
second = ask(
    [
        system,
        first_user,
        {"role": "assistant", "content": reply.get("content") or ""},
        {"role": "user", "content": "Second turn."},
    ]
)
usage = second.get("usage") or {}
details = usage.get("prompt_tokens_details")
if not isinstance(details, dict) or "cached_tokens" not in details:
    print(
        "CACHE-PROBE: FAIL reason=no-prompt-tokens-details "
        "(serve needs --enable-prompt-tokens-details)"
    )
    sys.exit(1)
cached = int(details.get("cached_tokens") or 0)
if cached <= 0:
    print(
        "CACHE-PROBE: FAIL reason=no-cached-tokens "
        f"prompt_tokens={usage.get('prompt_tokens')}"
    )
    sys.exit(1)
print(f"CACHE-PROBE: PASS cached_tokens={cached} prompt_tokens={usage.get('prompt_tokens')}")
PYCACHE

check_serve_flags() {
  PYTHONPATH="\$OUTROOT/serving/python\${AA_PROBE_PATH:+:\$AA_PROBE_PATH}" \\
    "\$VENV_PY" /data/flag_probe.py "\$SERVE_PID" "\$REQUIRED_FLAGS" \\
    "\$OUTROOT/serving/python" "\$CU13_LIB"
}

# Measurement steps record their own failure and let the session continue; setup
# and preflight steps still abort. The final exit is nonzero if any measurement
# failed, after every measurement has had its chance.
MEASURE_FAILED=""
gate_fail() {
  echo "STEP: \$1 FAIL reason=\$2"
  MEASURE_FAILED="\$MEASURE_FAILED \$1(reason=\$2)"
}
measure_step() {
  local name=\$1 rc=0
  shift
  echo "STEP: \$name start \$(date -u +%FT%TZ)"
  "\$@" 2>&1 | tee "\$EVIDENCE/\$name.log" || rc=\$?
  if [ "\$rc" -ne 0 ]; then
    echo "STEP: \$name FAIL rc=\$rc"
    MEASURE_FAILED="\$MEASURE_FAILED \$name(rc=\$rc)"
  else
    echo "STEP: \$name PASS"
  fi
  return 0
}

start_gpu_sampler
start_or_die serve start_serving
run_step serve_flags check_serve_flags ||
  { echo "STEP: serve_flags FAIL reason=flag-probe"; exit 1; }
grep -q '^FLAG-PROBE: PASS' "\$EVIDENCE/serve_flags.log" ||
  { echo "STEP: serve_flags FAIL reason=flag-probe"; exit 1; }
run_step cache_probe "\$VENV_PY" /data/cache_probe.py \
  "http://127.0.0.1:\$PORT" "\$MODEL_ID" ||
  { echo "STEP: cache_probe FAIL reason=cache-probe"; exit 1; }
grep -q '^CACHE-PROBE: PASS' "\$EVIDENCE/cache_probe.log" ||
  { echo "STEP: cache_probe FAIL reason=cache-probe"; exit 1; }

if stage_runs sweep; then
# Teardown ownership: the launcher owns destroy. The sweep's own self_destruct
# is an instance-scoped stop, so it is disabled in a plan copy for this run;
# no VAST_INSTANCE_ID filtering is needed. The sweep starts and stops its own
# servers on port 8000, so ours must be down first.
stop_serving
# The headline sweep cells (c=1,10) are protected: they run before the replay
# and suite. The c=4/8/16 cells are diagnostics and run only if the remaining
# budget covers them after reserving the replay, the suite's minimum and
# teardown. Dropping them is printed, never silent.
# Both replay arms can consume their full deadline, so reserve 2x it for the
# diagnostic-cell decision (a single-arm 35-minute reserve overcommitted the
# window and could drop nothing while the replay overran it).
REPLAY_RESERVE_MIN=\${AA_REPLAY_RESERVE_MIN:-\$((REPLAY_DEADLINE_MIN * 2))}
"\$VENV_PY" - "\$REPO/tools/sweep/plan.json" "\$OUTROOT/sweep-plan.json" \\
  "\$DEADLINE_EPOCH" "\$REPLAY_RESERVE_MIN" "\${AA_SUITE_MIN_MIN:-120}" \\
  "\${AA_TEARDOWN_MIN:-10}" "\${AA_HEADLINE_SWEEP_MIN:-20}" \\
  "\${AA_DIAGNOSTIC_SWEEP_MIN:-27}" <<'PY'
import json
import os
import sys
import time

plan_path, out_path = sys.argv[1], sys.argv[2]
deadline, replay_reserve, suite_min, teardown, headline_est, diag_est = map(
    float, sys.argv[3:9]
)
with open(plan_path) as handle:
    plan = json.load(handle)
plan["self_destruct"] = False
max_error_rate = float(os.environ.get("AA_SWEEP_MAX_ERROR_RATE") or 0.01)
plan["max_error_rate"] = max_error_rate
extras = plan.get("extra") or []
plan["extra"] = []
aa = plan.get("aa") or {}
output_len = os.environ.get("AA_SWEEP_OUTPUT_LEN") or ""
if output_len:
    for workload in aa.get("workloads") or []:
        if workload.get("id") in ("1k", "10k", "100k"):
            workload["output_len"] = int(output_len)
            workload["min_output"] = int(output_len)
            workload["definition"] = (
                f"~{workload['input_len']:,} input tokens; {int(output_len):,} "
                "fixed output tokens (AA_SWEEP_OUTPUT_LEN; ours, not AA)"
            )
    print(f"SWEEP-PLAN: output_len={int(output_len)} for 1k/10k/100k")
# A short rental cannot pay for every input length or a 32-prompt cell: 32
# requests x 4,000 output tokens at c=1 is half an hour on its own. Both knobs
# shrink the measurement honestly (fewer cells, smaller sample) instead of
# letting the window kill a cell halfway and report nothing.
wanted = [w for w in (os.environ.get("AA_SWEEP_WORKLOADS") or "").split(",") if w]
if wanted:
    # The plan's workload list is fixed in id and order, so an unwanted length
    # is marked NOT-AA (the plan's own seam for "cannot be issued") instead of
    # being removed. The parallel scenario's workload must stay runnable.
    ids = {w["id"] for w in aa.get("workloads") or []}
    missing = sorted(set(wanted) - ids)
    if missing:
        raise SystemExit(f"AA_SWEEP_WORKLOADS has no such workload: {missing}")
    if aa.get("parallel_workload") not in wanted:
        raise SystemExit(
            f"AA_SWEEP_WORKLOADS must keep parallel_workload "
            f"{aa.get('parallel_workload')!r}"
        )
    dropped = []
    for workload in aa.get("workloads") or []:
        if workload["id"] not in wanted and not workload.get("not_aa"):
            workload["not_aa"] = (
                "dropped by AA_SWEEP_WORKLOADS: this rental is too short to "
                "measure every input length"
            )
            dropped.append(workload["id"])
    print(
        f"SWEEP-PLAN: workloads={sorted(wanted)} dropped={dropped} "
        "reason=AA_SWEEP_WORKLOADS"
    )
num_prompts = os.environ.get("AA_SWEEP_NUM_PROMPTS") or ""
if num_prompts:
    for workload in aa.get("workloads") or []:
        if workload.get("id") in ("1k", "10k", "100k"):
            workload["num_prompts"] = int(num_prompts)
    print(
        f"SWEEP-PLAN: num_prompts={int(num_prompts)} for 1k/10k/100k "
        "(AA_SWEEP_NUM_PROMPTS; a smaller sample than the plan's)"
    )
headline_only = os.environ.get("AA_SWEEP_HEADLINE_ONLY") == "1"
headline = set(
    aa.get("headline_concurrency")
    or [aa.get("single_concurrency", 1), aa.get("parallel_concurrency", 10)]
)
concurrencies = list(aa.get("concurrency") or [])
diagnostic = [c for c in concurrencies if c not in headline]
if headline_only and diagnostic:
    aa["concurrency"] = [c for c in concurrencies if c in headline]
    print(
        f"SWEEP-PLAN: diagnostic_cells=dropped concurrencies={diagnostic} "
        "reason=AA_SWEEP_HEADLINE_ONLY"
    )
    diagnostic = []
if not diagnostic:
    pass
elif deadline:
    room = (deadline - time.time()) / 60.0 - (
        replay_reserve + suite_min + teardown
    )
    if diagnostic and room < headline_est + diag_est:
        aa["concurrency"] = [c for c in concurrencies if c in headline]
        print(
            f"SWEEP-PLAN: diagnostic_cells=dropped concurrencies={diagnostic} "
            f"room_min={room:.1f} need_min={headline_est + diag_est:.1f} "
            f"reason=reserving replay={replay_reserve:.0f} "
            f"suite_min={suite_min:.0f} teardown={teardown:.0f}"
        )
    else:
        print(
            f"SWEEP-PLAN: diagnostic_cells=kept room_min={room:.1f} "
            f"headline_min={headline_est:.0f} diagnostic_min={diag_est:.0f}"
        )
else:
    print("SWEEP-PLAN: diagnostic_cells=kept reason=no-deadline")
# The sweep's own timeout is its budget_min. The plan's 165 minutes outlives a
# short rental, so clamp it to what is left of this box's window: the sweep then
# stops itself with results on disk instead of being killed at teardown.
if deadline and plan.get("budget_min"):
    room = (deadline - time.time()) / 60.0 - teardown
    budget = max(5.0, min(float(plan["budget_min"]), room))
    if budget < float(plan["budget_min"]):
        print(
            f"SWEEP-PLAN: budget_min={budget:.0f} (was {plan['budget_min']}; "
            f"room_min={room:.1f} teardown={teardown:.0f})"
        )
    plan["budget_min"] = round(budget)
with open(out_path, "w") as handle:
    json.dump(plan, handle, indent=2)
print(
    "SWEEP-PLAN: self_destruct=false (launcher owns teardown) "
    f"extras=0 (dropped {len(extras)} optional: real160-p95/gsm8k-c1; AA-only) "
    f"max_error_rate={max_error_rate:g} headline={sorted(headline)}"
)
PY
# The sweep prices its manifest from this env; the scorecard needs the same
# actual rented rate.
measure_step sweep env SUPERINFER_PRICE_PER_HOUR="\$RENTED_DPH" \\
  "\$VENV_PY" tools/sweep/run_plan.py \\
  --plan "\$OUTROOT/sweep-plan.json" --out "\$OUTROOT/sweep"
# The exit code above is the primary gate: the driver exits nonzero on a sweep
# failure, a FAIL/NOT-AA cell, an extra failure, a budget stop, a stale result
# dir or a failed self-destruct. The line checks are secondary evidence.
grep -q '^SWEEP-RUN: PASS' "\$EVIDENCE/sweep.log" ||
  gate_fail sweep no-SWEEP-RUN-PASS
grep -q '^AA-CELL: ' "\$EVIDENCE/sweep.log" ||
  gate_fail sweep no-AA-CELL

fi
[ "\$AA_STAGE" != sweep ] || stage_done sweep
# The sweep ran its own servers: start ours again. Without it (a replay or
# suite stage) the server from the probes is still up.
if stage_runs sweep; then
  stop_serving
  start_or_die serve2 start_serving
fi
if stage_runs replay; then
if [ -f "\$TOKENIZER_FILE" ]; then
  REPLAY_VERIFY_ARGS="--tokenizer \$TOKENIZER_FILE"
elif [ "\${AA_ALLOW_NO_VERIFY:-0}" = 1 ]; then
  REPLAY_VERIFY_ARGS="--no-verify"
  echo "REPLAY-VERIFY: SKIPPED reason=no-tokenizer-file (AA_ALLOW_NO_VERIFY=1)"
else
  echo "STEP: replay FAIL reason=no-tokenizer-file"
  exit 1
fi
# The scorecard's agentic speed input is the closed-loop replay at c=1 and
# c=10; both arms run against this server with the same gates.
for REPLAY_C in \$(printf '%s' "\$REPLAY_CONCURRENCIES" | tr ',' ' '); do
  REPLAY_NAME="replay_c\$REPLAY_C"
  REPLAY_OUT="\$OUTROOT/agentic-replay-c\$REPLAY_C"
  measure_step "\$REPLAY_NAME" "\$VENV_PY" tools/benchsuite/replay_traces.py \\
    --mode closed-loop --deadline-min "\$REPLAY_DEADLINE_MIN" \\
    --max-error-rate 0.01 --price-profile deepseek-v4.1-flash-1017 \\
    --url "http://127.0.0.1:\$PORT" --model "\$MODEL_ID" \\
    --out "\$REPLAY_OUT" --concurrency "\$REPLAY_C" \\
    --encoder "\$REPO/tools/benchsuite/vendor/deepseek_v41_encoding.py" \\
    \$REPLAY_VERIFY_ARGS
  grep -Eq '^(AA-SHAPED|AA-V3): ' "\$EVIDENCE/\$REPLAY_NAME.log" ||
    gate_fail "\$REPLAY_NAME" no-AA-SHAPED-line
  if ! "\$VENV_PY" - "\$REPLAY_OUT/summary.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    summary = json.load(handle)
rate = summary.get("endpoint_error_rate")
client = summary.get("client_invalid_rate")
print(
    f"REPLAY-GATE: endpoint_error_rate={rate} client_invalid_rate={client} "
    f"failed_sessions={summary.get('failed_sessions')}"
)
sys.exit(0 if rate is not None and rate <= 0.01 and client == 0 else 1)
PY
  then
    gate_fail "\$REPLAY_NAME" endpoint_error_rate_or_client_invalid
  fi
done

# The class-A token source: the same closed-loop replay at its natural length
# (no ignore_eos, the model's own stop). The two arms above stay the speed
# input; aa_scorecard.py takes only this arm's token sessions, so a later
# comparison has class-A pairs (without them the token ratio is
# NOT-COMPARABLE, and class A carries 84.7% of it).
if [ "\$NATURAL_REPLAY_C" -gt 0 ]; then
  REPLAY_NAME="replay_natural_c\$NATURAL_REPLAY_C"
  REPLAY_OUT="\$OUTROOT/agentic-replay-natural-c\$NATURAL_REPLAY_C"
  measure_step "\$REPLAY_NAME" "\$VENV_PY" tools/benchsuite/replay_traces.py \\
    --mode closed-loop --natural-length \\
    --deadline-min "\$NATURAL_REPLAY_DEADLINE_MIN" \\
    --max-error-rate 0.01 --price-profile deepseek-v4.1-flash-1017 \\
    --url "http://127.0.0.1:\$PORT" --model "\$MODEL_ID" \\
    --out "\$REPLAY_OUT" --concurrency "\$NATURAL_REPLAY_C" \\
    --encoder "\$REPO/tools/benchsuite/vendor/deepseek_v41_encoding.py" \\
    \$REPLAY_VERIFY_ARGS
  if ! "\$VENV_PY" - "\$REPLAY_OUT/summary.json" <<'PY'
import json
import sys

try:
    with open(sys.argv[1]) as handle:
        summary = json.load(handle)
except (OSError, ValueError):
    summary = {}
rate = summary.get("endpoint_error_rate")
client = summary.get("client_invalid_rate")
natural = summary.get("natural_length")
print(
    f"REPLAY-GATE: natural_length={natural} endpoint_error_rate={rate} "
    f"client_invalid_rate={client} failed_sessions={summary.get('failed_sessions')}"
)
ok = natural is True and rate is not None and rate <= 0.01 and client == 0
sys.exit(0 if ok else 1)
PY
  then
    gate_fail "\$REPLAY_NAME" natural_length_or_error_rate
  fi
else
  echo "STEP: replay_natural SKIPPED reason=--natural-replay-concurrency=0"
fi
fi
[ "\$AA_STAGE" != replay ] || stage_done replay

if stage_runs suite; then
# The suite is last: it is the longest step and gets whatever budget is left on
# this node minus the teardown/evidence margin. If that is not a useful window,
# record the failure instead of taking GPU time for a truncated run.
AA_SUITE_SPEED_ARGS=""
[ -z "\$SUITE_AA_SPEED" ] || AA_SUITE_SPEED_ARGS="--aa-output-speed \$SUITE_AA_SPEED"
SUITE_DEADLINE_ARGS=""
RUN_SUITE=1
if [ -n "\$DEADLINE_EPOCH" ]; then
  REMAIN_MIN=\$(( (DEADLINE_EPOCH - \$(date +%s)) / 60 ))
  SUITE_WINDOW=\$(( REMAIN_MIN - SUITE_DEADLINE_MARGIN ))
  echo "SUITE-BUDGET: remaining_min=\$REMAIN_MIN margin_min=\$SUITE_DEADLINE_MARGIN window_min=\$SUITE_WINDOW"
  if [ "\$SUITE_WINDOW" -lt 2 ]; then
    gate_fail suite no-budget
    RUN_SUITE=0
  else
    SUITE_DEADLINE_ARGS="--deadline-min \$SUITE_WINDOW"
  fi
fi
# run_suite --plan-hash: the executed plan copy's sha256, the same value the
# sweep manifest and the run metadata record as the plan hash.
PLAN_HASH=\$("\$VENV_PY" - "\$OUTROOT/sweep-plan.json" "\$REPO/tools/sweep/plan.json" <<'PYHASH'
import hashlib
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    path = Path(sys.argv[2])
print(hashlib.sha256(path.read_bytes()).hexdigest())
PYHASH
)
echo "SUITE-PLAN-HASH: plan_hash=\$PLAN_HASH"
SUITE_SUBSET_ARGS=""
if [ -n "\$TASK_SUBSET" ]; then
  if [ -f "\$TASK_SUBSET" ]; then
    SUITE_SUBSET_ARGS="--task-subset \$TASK_SUBSET"
  else
    gate_fail suite missing-task-subset
    RUN_SUITE=0
  fi
fi
if [ "\$RUN_SUITE" = 1 ]; then
  # suite.json dataset paths are repo-relative, so --root is the repo root (not
  # tools/benchsuite). The aa profile needs aa/metrics; if this branch lacks it
  # the step exits nonzero on the unknown flag and the session fails closed.
  # One pass at c=10: the suite is an accuracy guard and token-ratio check, and
  # its wall time is diagnostic only. A second pass would buy no primary metric.
  # --model-revision/--plan-hash tie the rows to the pinned weights and the
  # served recipe; --task-subset is the committed seeded subset when the budget
  # cannot hold the full pass.
  measure_step suite "\$VENV_PY" tools/benchsuite/run_suite.py \\
    --suite tools/benchsuite/suite.json --root "\$REPO" \\
    --url "http://127.0.0.1:\$PORT" --model "\$MODEL_ID" --out "\$OUTROOT/suite" \\
    --profile aa --concurrency 10 --max-error-rate 0.01 \\
    --price-profile deepseek-v4.1-flash-1017 \\
    --grader-python "\$GRADER_PY" \\
    --model-revision "\$MODEL_REV" --plan-hash "\$PLAN_HASH" \\
    \$SUITE_SUBSET_ARGS \$SUITE_DEADLINE_ARGS \$AA_SUITE_SPEED_ARGS
fi
# The exit code is the gate. Secondary: no NOT-RUN or INVALID row, and one SUITE
# line for every suite workload at c=10 (the only concurrency run). Real SUITE
# lines put concurrency last, after the long metric list.
if [ -f "\$EVIDENCE/suite.log" ]; then
  # A workload the subset leaves empty on purpose (status=SELECTED-EMPTY) is
  # not a missing dataset.
  if grep 'NOT-RUN' "\$EVIDENCE/suite.log" | grep -qv 'status=SELECTED-EMPTY'; then
    gate_fail suite NOT-RUN
  fi
  if ! "\$VENV_PY" - "\$REPO/tools/benchsuite/suite.json" "\$EVIDENCE/suite.log" <<'PYGATE'
import json
import re
import sys

with open(sys.argv[1]) as handle:
    suite = json.load(handle)
names = [workload["name"] for workload in suite["workloads"]]
found = set()
invalid = []
pattern = re.compile(r"^SUITE: workload=(\S+) .*\bconcurrency=(\d+)\b")
status = re.compile(r"^SUITE: workload=(\S+) status=(\S+)")
with open(sys.argv[2]) as handle:
    for line in handle:
        match = pattern.match(line)
        if match:
            found.add((match.group(1), match.group(2)))
        status_match = status.match(line)
        if status_match and status_match.group(2) == "INVALID":
            invalid.append(status_match.group(1))
missing = [
    (name, concurrency)
    for name in names
    for concurrency in ("10",)
    if (name, concurrency) not in found
]
print(
    f"SUITE-GATE: workloads={len(names)} concurrencies=1 "
    f"lines={len(found)} missing={len(missing)} invalid={len(invalid)}"
)
if invalid:
    print("SUITE-GATE: FAIL INVALID " + " ".join(sorted(set(invalid))))
    sys.exit(1)
if missing:
    print("SUITE-GATE: FAIL missing " + " ".join(f"{n}@c{c}" for n, c in missing))
    sys.exit(1)
PYGATE
  then
    gate_fail suite SUITE-GATE
  fi
fi
fi

stop_serving
if [ -n "\$MEASURE_FAILED" ]; then
  echo "REMOTE: MEASUREMENT-FAILED\$MEASURE_FAILED"
  exit 1
fi
echo "REMOTE: DONE \$(date -u +%FT%TZ)"
REMOTE
chmod +x "$REMOTE_SCRIPT"

print_plan() {
  local dph=$1
  printf 'PLAN: run=%s out=%s model=%s@%s max_min=%s disk=%sGB image=%s\n' \
    "$RUN_ID" "$OUT" "$MODEL_ID" "$MODEL_REV" "$MAX_MIN" "$DISK_GB" "$IMAGE"
  printf 'STAGE: %s\n' "$STAGE"
  printf 'SETTINGS: provider=%s minimal=%s sweep_output_len=%s sweep_headline_only=%s sweep_max_error_rate=%s replay=c%s natural_replay=c%s suite_subset=%s\n' \
    "$PROVIDER" "$MINIMAL" "${SWEEP_OUTPUT_LEN:-plan}" "$SWEEP_HEADLINE_ONLY" \
    "${SWEEP_MAX_ERROR_RATE:-0.01}" "$REPLAY_CONCURRENCIES" "$NATURAL_REPLAY_C" \
    "$(if [ "$FULL_SUITE" = 1 ]; then echo full; else basename "${TASK_SUBSET:-$DEFAULT_TASK_SUBSET}"; fi)"
  # The exact --onstart-cmd, so a malformed one is visible before renting
  # rather than as an ssh timeout on a billing box.
  printf 'ONSTART-BEGIN\n%s\nONSTART-END\n' "$ONSTART"
  printf 'NOTIFIER: hourly + start/exit (SUPERINFER_NOTIFY_WEBHOOK or --notify); SUPERINFER_RUN_STARTED_AT=%s\n' "$RUN_STARTED_AT"
  if [ "$PROVIDER" = runcrate ]; then
    printf 'RESIDUAL-RISK: if this host dies mid-run (including kill -9), Runcrate stops the node at its --max-runtime (%sm, checked before launch); delete it by hand with runcrate instances delete.\n' "$MAX_MIN"
  else
    printf 'RESIDUAL-RISK: if this host dies mid-run (including kill -9), the on-box deadman stops compute at the hard deadline; storage keeps billing until someone destroys the instance. If the box cannot reach Vast or has no instance key, destroy it by hand.\n'
  fi
  cost_line "$dph"
  cat <<EOF
+ vastai search offers 'gpu_name=H200 num_gpus=4 rentable=true driver_version>=580.0.0' -o dph_total --raw >$TMP/offers.json
+ python3 $FILTER_PY $TMP/offers.json $DISK_GB $BAD_HOSTS   # 4 GPUs, SXM, SM90, driver >= 580, not CN, disk >= $DISK_GB GB, downlink >= $MIN_INET_MBPS Mbps, machine_id not in bad-hosts
+ vastai show user --raw   # credit must cover dph x hard cap; cap must be <= --max-usd
+ vastai create instance "\$OFFER_ID" --image $IMAGE --disk $DISK_GB --ssh --direct --label $RUN_ID --onstart-cmd \"\$ONSTART\" --raw   # instance_api_key redacted before it is written
+ vastai attach ssh "\$INSTANCE_ID" "\$(cat $SSH_KEY)"
+ vastai show instance "\$INSTANCE_ID" --raw   # public_ipaddr + ports[22/tcp][0].HostPort preferred; state polled; exited/stopped -> BAD-HOST exit 6
+ vastai ssh-url "\$INSTANCE_ID"   # fallback only when show instance has no public ip
+ (notifier) SUPERINFER_RUN_STARTED_AT=$RUN_STARTED_AT python3 $ROOT/tools/notify/run_notify.py --run-dir $OUT --price-per-hour \$OFFER_DPH --budget-min $MAX_MIN --ready-file $OUT/notify.ready &
+ (background) sleep $MAX_MIN*60; vastai destroy instance "\$INSTANCE_ID" -y   # local watchdog
+ bash $ROOT/superinfer/align/pack_overlay.sh HEAD $TMP/pack.tgz   # or --pack
+ git archive HEAD tools/benchsuite tools/sweep tools/notify -> $TMP/tools.tgz   # encoder ships at tools/benchsuite/vendor/, outside the vllm/ tree node_check scans
+ unpack both and check the replay inputs + tokenizer sha256 against the trace manifest   # PACK-PREFLIGHT PASS or no rental
+ LAUNCH: REFUSED when remaining < evidence margin + minimum useful window   # detect before uploading or burning GPU time
+ ssh -p \$PORT root@\$HOST 'mkdir -p /data/repo /data/hf /data/tmp /data/evidence'
+ timeout ${SCP_TIMEOUT}s scp -P \$PORT $TMP/deadman.sh root@\$HOST:/data/deadman.sh; ssh nohup bash /data/deadman.sh <seconds-until-deadline> \$INSTANCE_ID   # duration, not epoch; on-box stop if this host dies
+ timeout ${SCP_TIMEOUT}s scp -P \$PORT $TMP/pack.tgz $TMP/tools.tgz $TOKENIZER root@\$HOST:/data/
+ ssh -p \$PORT root@\$HOST 'tar -xzf /data/pack.tgz -C /data/repo; tar -xzf /data/tools.tgz -C /data/repo'
+ timeout ${SCP_TIMEOUT}s scp -P \$PORT $REMOTE_SCRIPT $ROOT/scripts/serve_config.py $ROOT/scripts/serve_timing.py $ROOT/scripts/check_serve_argv.py root@\$HOST:/data/
+ ssh -p \$PORT root@\$HOST "AA_RUN_SECONDS=<deadline-now-evidence-margin> nohup timeout -k ${KILL_AFTER_S} <run-seconds>s bash /data/run-remote.sh $RUN_ID $GIT_SHA </dev/null >/data/run.log 2>&1 &"   # box computes its own deadline; ends evidence margin before the deadman; collect gets ${KILL_AFTER_S}s after TERM
+ (poll) ssh -p \$PORT root@\$HOST 'cat /data/STATUS'; tail -n 200 /data/run.log   # 5 consecutive ssh failures -> fail, pull, destroy
+ scp -P \$PORT root@\$HOST:/data/evidence.tgz $OUT/evidence.tgz; scp -r ...:/data/evidence $OUT/evidence
+ ssh -p \$PORT root@\$HOST 'touch /data/PULLED'
+ (on box) VAST_API_KEY=\$CONTAINER_API_KEY uv tool run vastai stop instance \$CONTAINER_ID   # after PULLED or a 5m grace; the launcher owns destroy and disables the sweep self_destruct
+ vastai destroy instance "\$INSTANCE_ID" -y   # once, before the local scorecard; cleanup only verifies and is re-entrant
+ vastai show instances --raw   # -> CLEANUP: DESTROYED | LEAKED; LEAKED exits 5
+ python3 $ROOT/tools/benchsuite/aa_scorecard.py --evidence $OUT/evidence --out $OUT/scorecard   # local, after destroy; primary time/cost per Index task
EOF
  # A real run saves the generated script and keeps stdout small. Dumping
  # ~57 KB before the first ssh deadlocks against any consumer that does not
  # drain the pipe while we work (a 64 KB pipe buffer), and the file in the run
  # directory is better evidence than a terminal scrollback anyway.
  if [ "$DRY_RUN" = 1 ]; then
    printf 'FILTER-SCRIPT-BEGIN\n'
    cat "$FILTER_PY"
    printf 'FILTER-SCRIPT-END\nREMOTE-SCRIPT-BEGIN\n'
    cat "$REMOTE_SCRIPT"
    printf 'REMOTE-SCRIPT-END\n'
  else
    mkdir -p "$OUT"
    cp "$REMOTE_SCRIPT" "$OUT/run-remote.sh"
    cp "$FILTER_PY" "$OUT/offer-filter.py"
    printf 'REMOTE-SCRIPT: saved=%s bytes=%s sha256=%s (--print-remote to read it)\n' \
      "$OUT/run-remote.sh" "$(wc -c <"$REMOTE_SCRIPT" | tr -d ' ')" \
      "$(python3 -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$REMOTE_SCRIPT")"
  fi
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
[ "$PROVIDER" != runcrate ] || command -v "${AA_RC_BIN:-runcrate}" >/dev/null ||
  die "missing tool: runcrate (--provider runcrate)"
[ -f "$SSH_KEY" ] || die "SSH public key not found: $SSH_KEY"
if [ ! -f "$TOKENIZER" ]; then
  [ "$ALLOW_UNVERIFIED" = 1 ] ||
    die "tokenizer not found: $TOKENIZER (pass --tokenizer, or --allow-unverified-replay to run the replay with --no-verify)"
  echo "WARN: no tokenizer at $TOKENIZER; the replay will run with --no-verify"
fi
mkdir -p "$OUT"

# Build both packs before any rental. pack_overlay.sh needs GNU tar/sed, so on a
# non-GNU host the pack must be prebuilt (--pack) and this fails before spending.
if [ -n "$PACK" ]; then
  cp "$PACK" "$TMP/pack.tgz"
else
  if ! tar --version 2>/dev/null | grep -qi 'GNU tar' ||
    ! sed --version 2>/dev/null | grep -qi 'GNU sed'; then
    die "pack_overlay.sh needs GNU tar/sed; build the pack in Linux or pass --pack before renting"
  fi
  bash "$ROOT/superinfer/align/pack_overlay.sh" HEAD "$TMP/pack.tgz"
fi
PACK_SHA=$(python3 - "$TMP/pack.tgz" <<'PY'
import hashlib
import sys

digest = hashlib.sha256()
with open(sys.argv[1], "rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
        digest.update(chunk)
print(digest.hexdigest())
PY
)
printf '%s  pack.tgz\n' "$PACK_SHA" >"$OUT/pack.sha256"
if ! tar -xzOf "$TMP/pack.tgz" ./superinfer/align/overlay.list >"$TMP/overlay.list" 2>/dev/null &&
  ! tar -xzOf "$TMP/pack.tgz" superinfer/align/overlay.list >"$TMP/overlay.list" 2>/dev/null; then
  die "the pack has no superinfer/align/overlay.list; it is not a pack_overlay.sh tarball"
fi
PACK_REV=$(sed -n 's/^# rev //p' "$TMP/overlay.list" | head -1)
[ -n "$PACK_REV" ] || die "the pack overlay.list has no '# rev' line"
# Compare full commit ids: the pack records a short rev, so resolve it here.
PACK_REV_FULL=$(git -C "$ROOT" rev-parse --verify "$PACK_REV^{commit}" 2>/dev/null ||
  echo "$PACK_REV")
if [ "$PACK_REV_FULL" != "$GIT_SHA_FULL" ]; then
  die "pack rev $PACK_REV ($PACK_REV_FULL) != git $GIT_SHA ($GIT_SHA_FULL); rebuild the pack from this commit"
fi
echo "PACK: sha256=$PACK_SHA rev=$PACK_REV_FULL"
note "pack sha=$PACK_SHA rev=$PACK_REV_FULL"
# The replay imports the pinned encoder and reads the traces, their manifest and
# the recorded histories, none of which the overlay necessarily ships. Put them
# in tools.tgz so the remote tree needs nothing from the repo outside the packs.
if [ -n "${AA_TOOLS_TGZ:-}" ]; then
  # Test seam: hermetic tools pack, so the launcher's tests neither depend on
  # the repository's dataset contents nor lose the ability to inject a
  # poisoned dataset and prove the image-token preflight fails closed.
  cp "$AA_TOOLS_TGZ" "$TMP/tools.tgz"
else
  git -C "$ROOT" archive --format=tar.gz -o "$TMP/tools.tgz" HEAD \
    tools/benchsuite tools/sweep tools/notify
fi

# Unpack the two tarballs the way the node will and check the replay's inputs
# and the tokenizer before renting. The replay imports the encoder and reads the
# traces, manifest and histories; a missing or mismatched file here costs a GPU
# session, so fail closed on this host.
PREFLIGHT="$TMP/preflight"
mkdir -p "$PREFLIGHT"
tar -xzf "$TMP/pack.tgz" -C "$PREFLIGHT"
tar -xzf "$TMP/tools.tgz" -C "$PREFLIGHT"
SUBSET_PREFLIGHT=""
if [ "$FULL_SUITE" = 0 ] && [ -z "$TASK_SUBSET" ]; then
  SUBSET_PREFLIGHT=$DEFAULT_TASK_SUBSET
fi
if ! python3 - "$PREFLIGHT" "$TOKENIZER" "${AA_SKIP_TOKENIZER_CHECK:-0}" \
  "$SUBSET_PREFLIGHT" "$TASK_SUBSET" <<'PY'
import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
tokenizer = Path(sys.argv[2])
skip_tokenizer = sys.argv[3] == "1"
default_subset = sys.argv[4]
user_subset = sys.argv[5] if len(sys.argv) > 5 else ""
required = [
    "superinfer/align/overlay.list",
    "superinfer/align/node_check.sh",
    "superinfer/reports/data/real-load/histories.json.gz",
    "superinfer/reports/data/real-load/manifest.json",
    "tools/benchsuite/run_suite.py",
    "tools/benchsuite/replay_traces.py",
    "tools/benchsuite/sse_delta.py",
    "tools/benchsuite/data/agentic-traces.jsonl",
    "tools/benchsuite/data/agentic-traces.manifest.json",
    "tools/sweep/plan.json",
    "tools/sweep/run_plan.py",
    "tools/benchsuite/vendor/deepseek_v41_encoding.py",
]
missing = [rel for rel in required if not (root / rel).is_file()]
if missing:
    print("PACK-PREFLIGHT: FAIL missing " + " ".join(missing))
    sys.exit(1)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


manifest = json.loads(
    (root / "tools/benchsuite/data/agentic-traces.manifest.json").read_text()
)
checks = {
    "encoder": ("tools/benchsuite/vendor/deepseek_v41_encoding.py",
                manifest["inputs"]["encoder"]["sha256"]),
    "traces": (manifest["output"]["path"], manifest["output"]["sha256"]),
    "histories": (manifest["inputs"]["histories"]["path"],
                  manifest["inputs"]["histories"]["sha256"]),
    "selection": (manifest["inputs"]["selection"]["path"],
                  manifest["inputs"]["selection"]["sha256"]),
}
bad = []
for name, (rel, want) in checks.items():
    got = sha256(root / rel)
    if got != want:
        bad.append(f"{name}({got[:12]}!={want[:12]})")
tokenizer_state = "skipped"
if not skip_tokenizer:
    if not tokenizer.is_file():
        print(f"PACK-PREFLIGHT: FAIL tokenizer missing at {tokenizer}")
        sys.exit(1)
    want = manifest["inputs"]["tokenizer"]["sha256"]
    got = sha256(tokenizer)
    if got != want:
        print(
            f"PACK-PREFLIGHT: FAIL tokenizer sha256 {got[:12]} != manifest "
            f"{want[:12]} ({tokenizer})"
        )
        sys.exit(1)
    tokenizer_state = "verified"
if bad:
    print("PACK-PREFLIGHT: FAIL sha256 " + " ".join(bad))
    sys.exit(1)
spec = importlib.util.spec_from_file_location(
    "deepseek_v41_encoding_preflight",
    root / "tools/benchsuite/vendor/deepseek_v41_encoding.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
if not hasattr(module, "encode_messages"):
    print("PACK-PREFLIGHT: FAIL encoder has no encode_messages")
    sys.exit(1)
subset_state = "none"
if default_subset:
    subset_path = root / default_subset
    if not subset_path.is_file():
        print(
            f"PACK-PREFLIGHT: FAIL default task subset {default_subset} is not "
            "in the pack; commit it, pass --task-subset, or pass --full-suite"
        )
        sys.exit(1)
    subset = json.loads(subset_path.read_text())
    if subset.get("schema_version") != 1 or not isinstance(
        subset.get("workloads"), dict
    ):
        print(f"PACK-PREFLIGHT: FAIL {default_subset} is not a task-subset file")
        sys.exit(1)
    subset_state = "verified"

# DeepSeek V4.1 rejects <|deepseek_image|> inside message text with a 400 (the
# encoder expects images as content parts). A poisoned prompt set would burn a
# rented session on 400s, so scan every uploaded dataset, prompt set and the
# task subset here, before renting. Only data files are scanned: the encoder's
# own source legitimately contains the token as a constant.
IMAGE_TOKEN_TEXT = "<｜deepseek_image｜>"
IMAGE_TOKEN = IMAGE_TOKEN_TEXT.encode()


def scan_bytes(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as handle:
            return handle.read()
    return path.read_bytes()


def string_values(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from string_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from string_values(item)


def has_image_token(data):
    if IMAGE_TOKEN in data:
        return True
    # JSON producers may escape the fullwidth bars as ｜; decode only the
    # files that mention that escape, so the common path stays a byte scan.
    if b"\\uff5c" not in data.lower():
        return False
    text = data.decode("utf-8", "replace")
    try:
        documents = [json.loads(text)]
    except ValueError:
        documents = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                documents.append(json.loads(line))
            except ValueError:
                continue
    return any(
        IMAGE_TOKEN_TEXT in value
        for document in documents
        for value in string_values(document)
    )


data_paths = {
    path
    for path in (root / "tools/benchsuite/data").rglob("*")
    if path.is_file() and ".json" in "".join(path.suffixes)
}
for rel in (
    "superinfer/reports/data/real-load/histories.json.gz",
    "tools/benchsuite/data/agentic-traces.jsonl",
):
    data_paths.add(root / rel)
if default_subset:
    data_paths.add(root / default_subset)
if user_subset:
    data_paths.add(Path(user_subset))
poisoned = []
for path in sorted(data_paths):
    try:
        if has_image_token(scan_bytes(path)):
            poisoned.append(str(path) if not path.is_relative_to(root)
                            else str(path.relative_to(root)))
    except OSError:
        continue
if poisoned:
    print("PACK-PREFLIGHT: FAIL image-token " + " ".join(poisoned[:5]))
    sys.exit(1)
print(
    f"PACK-PREFLIGHT: PASS files={len(required)} sha256={len(checks)}/"
    f"{len(checks)} encoder=importable tokenizer={tokenizer_state} "
    f"subset={subset_state} image_token=clean({len(data_paths)})"
)
PY
then
  die "pack preflight failed; not renting"
fi

printf '+ vastai search offers ...\n'
if [ "$SETUP_HOST" = cheap ]; then
  OFFER_QUERY='num_gpus=1 rentable=true driver_version>=580.0.0 inet_down>=500 reliability>0.98'
else
  OFFER_QUERY='gpu_name=H200 num_gpus=4 rentable=true driver_version>=580.0.0'
fi
vastai search offers "$OFFER_QUERY" -o dph_total --raw >"$TMP/offers.json"
if [ -f "$BAD_HOSTS" ]; then
  echo "OFFERS: excluding machine_ids from $BAD_HOSTS: $(tr '\n' ' ' <"$BAD_HOSTS")"
fi
FILTERED=$(AA_ANY_GPU=$([ "$SETUP_HOST" = cheap ] && echo 1 || echo 0) \
  AA_MIN_INET_MBPS="$([ "$PROVIDER" = vast ] && echo "$MIN_INET_MBPS" || echo 0)" \
  python3 "$FILTER_PY" "$TMP/offers.json" "$DISK_GB" "$BAD_HOSTS") ||
  die "no $([ "$SETUP_HOST" = cheap ] && echo "1-GPU" || echo "4x H200 SXM") offer with driver >= 580, disk >= ${DISK_GB} GB, downlink >= ${MIN_INET_MBPS} Mbps, outside CN"
IFS='|' read -r OFFER_ID OFFER_DPH OFFER_NAME OFFER_DRIVER OFFER_DISK OFFER_INET <<<"$FILTERED"
echo "OFFER: id=$OFFER_ID dph=\$$OFFER_DPH/h gpu=$OFFER_NAME $OFFER_DRIVER $OFFER_DISK $OFFER_INET"
python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)' "$OFFER_DPH" ||
  die "refusing an offer with dph_total <= 0 (dph=$OFFER_DPH)"
cost_line "$OFFER_DPH" | tee "$OUT/cost.txt"
if ! python3 - "$OFFER_DPH" "$MAX_MIN" "$MAX_USD" <<'PY'
import sys

dph, minutes, cap = map(float, sys.argv[1:])
cost = dph * minutes / 60
print(
    f"COST-CAP: ${dph:.2f}/h x {minutes:.0f}m = ${cost:.2f} "
    + ("OK" if cost <= cap else f"REFUSED (--max-usd ${cap:.2f})")
)
sys.exit(0 if cost <= cap else 1)
PY
then
  die "the cheapest matching offer exceeds --max-usd; lower --max-min or raise --max-usd"
fi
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
# From here on cleanup must look the instance up by label even if this command
# is interrupted or its response is lost.
CREATE_ATTEMPTED=1
CREATE_RC=0
# Vast hosts often leave /root or /root/.ssh with ownership or modes sshd's
# StrictModes rejects ("bad ownership or modes for file
# /root/.ssh/authorized_keys"), so every key is refused. Three hosts did it in a
# row on 2026-11-12; this loop (as root, at container start, for 10 min so it
# also covers the key `attach ssh` writes later) made ssh work at once.
# shellcheck disable=SC2016 # expands on the box, not here
CREATE_JSON=$(vastai create instance "$OFFER_ID" --image "$IMAGE" --disk "$DISK_GB" \
  --ssh --direct --onstart-cmd "$ONSTART" --label "$RUN_ID" --raw) || CREATE_RC=$?
# `create --raw` includes the instance API key. Persist only the fields needed
# to recover from a lost response; the key must never reach a file or a log.
CREATE_SANITIZED=$(printf '%s' "$CREATE_JSON" | python3 -c '
import json
import sys

raw = sys.stdin.read()
try:
    data = json.loads(raw) if raw.strip() else {}
except ValueError:
    data = {}
keep = {
    key: value
    for key, value in data.items()
    if "key" not in key.lower() and "secret" not in key.lower()
}
redacted = len(keep) != len(data)
print(json.dumps(keep) + "\t" + ("redacted" if redacted else "clean"))
')
CREATE_SAFE=${CREATE_SANITIZED%$'\t'*}
CREATE_OK_ID=${CREATE_SANITIZED##*$'\t'}
if [ "$CREATE_OK_ID" = "redacted" ]; then
  echo "CREATE: instance_api_key redacted from create.json"
fi
printf '%s\n' "$CREATE_SAFE" >"$OUT/create.json"
CREATE_JSON=$CREATE_SAFE
read -r CREATE_OK CREATE_ID <<<"$(printf '%s' "$CREATE_JSON" | python3 -c '
import json
import sys

raw = sys.stdin.read()
try:
    data = json.loads(raw) if raw.strip() else {}
except ValueError:
    data = {}
ok = "true" if data.get("success", True) else "false"
print(ok, data.get("new_contract") or data.get("instance_id") or "")
')"
# success:false (or a nonzero command) can still have created and billed an
# instance. Keep the id if present, and look up any instance by this run label.
if [ -n "$CREATE_ID" ]; then
  INSTANCE_ID=$CREATE_ID
  CREATED=1
fi
if [ "$CREATE_OK" != "true" ] || [ -z "$CREATE_ID" ] || [ "$CREATE_RC" != 0 ]; then
  echo "CREATE: failed rc=$CREATE_RC success=$CREATE_OK; looking up label=$RUN_ID"
  # The response id is authoritative even when the listing lags; a lost
  # response needs the label lookup, retried for up to ~3 minutes. Destroy
  # every id we know of: a listing that does not show it is not proof it is not
  # billing.
  ORPHANS=""
  if [ -n "$INSTANCE_ID" ]; then
    ORPHANS=$(lookup_label_ids)
  else
    started=$(date +%s)
    while :; do
      ORPHANS=$(lookup_label_ids)
      [ -n "$ORPHANS" ] && break
      now=$(date +%s)
      [ $((now - started)) -ge "$LABEL_TOTAL_S" ] && break
      sleep "$LABEL_WAIT"
    done
  fi
  KNOWN_IDS=$(norm_ids "$KNOWN_IDS" "$INSTANCE_ID" "$CREATE_ID" "$ORPHANS" |
    tr '\n' ' ')
  KNOWN_IDS=${KNOWN_IDS% }
  for orphan in $KNOWN_IDS; do
    echo "DESTROY-ORPHAN: $orphan"
    if vastai destroy instance "$orphan" -y; then
      DESTROYED_IDS=$(norm_ids "$DESTROYED_IDS" "$orphan" | tr '\n' ' ')
      DESTROYED_IDS=${DESTROYED_IDS% }
    fi
  done
  if [ -z "$INSTANCE_ID" ] && [ -n "$ORPHANS" ]; then
    INSTANCE_ID=$(printf '%s\n' "$ORPHANS" | head -1)
    CREATED=1
  fi
  [ -n "$INSTANCE_ID" ] && CREATED=1
  if [ -z "$KNOWN_IDS" ]; then
    # No id in the response and nothing by label after the full search. The
    # instance may still appear later, so keep reaping it; never report the
    # run as "no instance".
    echo "CREATE: no instance by label=$RUN_ID after ${LABEL_TOTAL_S}s; starting the late reaper"
    start_late_reaper
    CLEANUP_UNCONFIRMED=1
    echo "CLEANUP: UNCONFIRMED (late reaper pid $LATE_REAPER_PID)"
    exit 1
  fi
  die "create failed (rc=$CREATE_RC success=$CREATE_OK); known instance ids were destroyed"
fi
KNOWN_IDS=$INSTANCE_ID
echo "INSTANCE: id=$INSTANCE_ID"
note "instance=$INSTANCE_ID created"

# nohup: the watchdog must survive the launcher's terminal/ssh session going
# away; only the explicit kill after a confirmed destroy stops it.
# shellcheck disable=SC2016 # expanded inside bash -c by the watchdog, not here
nohup bash -c '
  sleep "$1"
  printf "WATCHDOG: destroy instance=%s at %s\n" "$2" "$(date -u +%FT%TZ)"
  vastai destroy instance "$2" -y
' _ "$WATCHDOG_SECONDS" "$INSTANCE_ID" >>"$OUT/local.log" 2>&1 &
WATCHDOG_PID=$!
disown "$WATCHDOG_PID" 2>/dev/null || true
echo "WATCHDOG: pid=$WATCHDOG_PID hard destroy at ${MAX_MIN}m"

printf '+ vastai attach ssh %s <public key>\n' "$INSTANCE_ID"
vastai attach ssh "$INSTANCE_ID" "$(cat "$SSH_KEY")"

# Endpoint preference: the direct public ip and the 22/tcp HostPort first,
# because `ssh-url` can return the proxy even with --direct. Every poll also
# watches the instance state: a box that Vast reports as exited/stopped (or
# whose intended_status left running) while we wait is a bad host, not a slow
# boot, and waiting out the retry budget on 4xH200 costs hours of the cap.
HOST=""
PORT=""
URL=""
ACTUAL=""
INTENDED=""
ACTUAL_DPH_CHECKED=0
instance_state_ok() {
  INFO=$(instance_json)
  IFS='|' read -r PUB_IP PUB_PORT ACTUAL INTENDED MACHINE_ID <<<"$(printf '%s' "$INFO" |
    python3 "$TMP/instance_info.py")"
  if [ "$ACTUAL" = "exited" ] || [ "$ACTUAL" = "stopped" ] ||
    { [ -n "$INTENDED" ] && [ "$INTENDED" != "running" ]; }; then
    bad_host_exit "$ACTUAL" "$INTENDED"
  fi
  # The search's dph_total is a quote; re-read the rented instance's actual
  # rate once and re-check the cap. An over-cap instance is destroyed by the
  # EXIT trap.
  if [ "$ACTUAL_DPH_CHECKED" = 0 ]; then
    ACTUAL_DPH=$(printf '%s' "$INFO" | python3 -c '
import json
import sys

raw = sys.stdin.read()
try:
    data = json.loads(raw) if raw.strip() else {}
except ValueError:
    data = {}
value = data.get("dph_total")
print("" if value is None else value)
')
    if [ -n "$ACTUAL_DPH" ]; then
      ACTUAL_DPH_CHECKED=1
      if ! python3 - "$ACTUAL_DPH" "$MAX_MIN" "$MAX_USD" <<'PY'
import sys

dph, minutes, cap = map(float, sys.argv[1:])
cost = dph * minutes / 60
print(
    f"COST-CAP: actual ${dph:.2f}/h x {minutes:.0f}m = ${cost:.2f} "
    + ("OK" if cost <= cap else f"OVER (--max-usd ${cap:.2f})")
)
sys.exit(0 if cost <= cap else 1)
PY
      then
        echo "STEP: cost_cap FAIL reason=actual-dph-over-cap"
        exit 1
      fi
    fi
  fi
}
for ((i = 0; i < SSH_URL_RETRIES; i++)); do
  instance_state_ok
  # The ip can appear before the port mapping. Port 22 on a Vast host's public
  # ip is the host's own sshd, not this container, so never guess it.
  if [ -n "$PUB_IP" ] && [ -n "$PUB_PORT" ]; then
    HOST=$PUB_IP
    PORT=$PUB_PORT
    echo "SSH: root@$HOST:$PORT (show instance)"
    break
  fi
  URL=$(vastai ssh-url "$INSTANCE_ID" 2>/dev/null || true)
  case "$URL" in
    ssh://*)
      read -r HOST PORT <<<"$(python3 -c \
        'import sys,urllib.parse as u; p=u.urlparse(sys.stdin.read().strip()); print(p.hostname or "", p.port or "")' \
        <<<"$URL")"
      PORT=${PORT:-22}
      echo "SSH: root@$HOST:$PORT (ssh-url fallback)"
      ;;
    *) URL="" ;;
  esac
  [ -n "$HOST" ] && break
  sleep "$SSH_URL_WAIT"
done
[ -n "$HOST" ] || die "no ssh endpoint after the retry budget"

READY=0
for ((i = 0; i < SSH_READY_RETRIES; i++)); do
  instance_state_ok
  if [ "$HOST" = "$PUB_IP" ] && [ -n "$PUB_PORT" ] && [ "$PUB_PORT" != "$PORT" ]; then
    PORT=$PUB_PORT
    echo "SSH: root@$HOST:$PORT (port mapping changed)"
  fi
  if ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" true 2>/dev/null; then
    READY=1
    break
  fi
  # After a few misses on the direct endpoint, try Vast's ssh proxy once per
  # poll; the box may answer there while the direct mapping does not.
  if [ "$i" -ge 3 ]; then
    URL=$(vastai ssh-url "$INSTANCE_ID" 2>/dev/null || true)
    case "$URL" in
      ssh://*)
        read -r PHOST PPORT <<<"$(python3 -c \
          'import sys,urllib.parse as u; p=u.urlparse(sys.stdin.read().strip()); print(p.hostname or "", p.port or "")' \
          <<<"$URL")"
        PPORT=${PPORT:-22}
        if [ -n "$PHOST" ] && [ "$PHOST:$PPORT" != "$HOST:$PORT" ] &&
          ssh "${SSH_OPTS[@]}" -p "$PPORT" root@"$PHOST" true 2>/dev/null; then
          HOST=$PHOST
          PORT=$PPORT
          echo "SSH: root@$HOST:$PORT (ssh-url proxy; direct endpoint did not answer)"
          READY=1
          break
        fi
        ;;
    esac
  fi
  sleep "$SSH_READY_WAIT"
done
[ "$READY" = 1 ] || bad_host_exit "$ACTUAL" "$INTENDED"
echo "SSH: root@$HOST:$PORT ready"

# Refuse to launch into a window that cannot hold a useful run plus the time
# needed to write and pull evidence; renting and immediately killing it only
# burns money. The instance is already created, so `die` runs cleanup.
REMAIN_S=$((HARD_DEADLINE - $(date +%s)))
NEED_S=$((EVIDENCE_MARGIN_S + MIN_USEFUL_S))
if [ "$REMAIN_S" -lt "$NEED_S" ]; then
  echo "LAUNCH: REFUSED remaining_s=$REMAIN_S need_s=$NEED_S (evidence_margin_s=$EVIDENCE_MARGIN_S min_useful_s=$MIN_USEFUL_S)"
  die "refusing to launch: not enough time for a useful run and its evidence"
fi

# The box uses Vast's instance-scoped CONTAINER_API_KEY/CONTAINER_ID; the account
# key never leaves this machine. pack_overlay.sh needs GNU tools, so --pack can
# upload a tarball built in Linux before renting.
#
# The deadman goes first and before any payload: if this host dies while the
# packs are uploading, the box still stops its own compute at HARD_DEADLINE.
# The deadman takes a duration, not an epoch: the box's clock may be skewed from
# this host's, and a duration is the same in both clocks.
DEADMAN_DELAY=$((HARD_DEADLINE - $(date +%s)))
[ "$DEADMAN_DELAY" -ge 1 ] || DEADMAN_DELAY=1
if [ "$PROVIDER" = runcrate ]; then
  printf '+ runcrate preflight: 4x H200 SXM, driver >= 580, NVLink, >= %s GB free for /data\n' \
    "$MIN_FREE_GB"
  run_timeout "$SCP_TIMEOUT" scp "${SCP_OPTS[@]}" -P "$PORT" \
    "$TMP/runcrate-preflight.sh" root@"$HOST":/root/runcrate-preflight.sh
  if ! ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
    "bash /root/runcrate-preflight.sh '$MIN_FREE_GB'" | tee "$OUT/runcrate-preflight.log"; then
    echo "STEP: runcrate_preflight FAIL"
    printf '%s\n' "$OFFER_ID" >>"$BAD_HOSTS"
    die "the Runcrate node failed the preflight (offer $OFFER_ID added to $BAD_HOSTS)"
  fi
fi
ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
  'mkdir -p /data/repo /data/hf /data/tmp /data/evidence'
if [ "$PROVIDER" = runcrate ]; then
  # No Vast key on a Runcrate node: the deadman is Runcrate's own auto-stop
  # (--max-runtime at create). It must exist, must not cut into the evidence
  # pull before HARD_DEADLINE, and must not run long past it.
  AUTO_STOP=$(run_timeout 60 vastai show instance "$INSTANCE_ID" --raw 2>/dev/null | python3 -c '
import datetime, json, sys
try:
    raw = json.load(sys.stdin).get("auto_stop_at") or ""
    stamp = datetime.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    print(int(stamp.timestamp()))
except Exception:
    print("")
') || AUTO_STOP=""
  AUTO_STOP_SLACK_S=${AA_RC_AUTO_STOP_SLACK_S:-1200}
  if [ -z "$AUTO_STOP" ] || [ "$AUTO_STOP" -lt "$HARD_DEADLINE" ] ||
    [ "$AUTO_STOP" -gt $((HARD_DEADLINE + AUTO_STOP_SLACK_S)) ]; then
    echo "STEP: runcrate_autostop FAIL auto_stop=${AUTO_STOP:-none} hard_deadline=$HARD_DEADLINE slack_s=$AUTO_STOP_SLACK_S"
    die "Runcrate auto-stop is missing or outside [hard deadline, +${AUTO_STOP_SLACK_S}s]"
  fi
  ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
    "echo 'DEADMAN: ARMED provider=runcrate auto_stop_epoch=$AUTO_STOP hard_deadline=$HARD_DEADLINE' >/data/deadman.log"
  note "deadman = runcrate auto-stop at $AUTO_STOP (hard deadline $HARD_DEADLINE)"
else
  printf '+ scp deadman and start it (delay %ss, this host epoch %s)\n' \
    "$DEADMAN_DELAY" "$HARD_DEADLINE"
  run_timeout "$SCP_TIMEOUT" scp "${SCP_OPTS[@]}" -P "$PORT" "$TMP/deadman.sh" \
    root@"$HOST":/data/deadman.sh
  ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
    "nohup bash /data/deadman.sh '$DEADMAN_DELAY' '$INSTANCE_ID' >/data/deadman.log 2>&1 & echo DEADMAN-STARTED"
  note "deadman started delay=${DEADMAN_DELAY}s until=$HARD_DEADLINE"
fi

printf '+ scp packs, tokenizer and remote script\n'
run_timeout "$SCP_TIMEOUT" scp "${SCP_OPTS[@]}" -P "$PORT" "$TMP/pack.tgz" "$TMP/tools.tgz" \
  root@"$HOST":/data/
if [ -f "$TOKENIZER" ]; then
  run_timeout "$SCP_TIMEOUT" scp "${SCP_OPTS[@]}" -P "$PORT" "$TOKENIZER" \
    root@"$HOST":/data/tokenizer.json
fi
REMOTE_TASK_SUBSET=""
if [ "$FULL_SUITE" = 1 ]; then
  :
elif [ -n "$TASK_SUBSET" ]; then
  run_timeout "$SCP_TIMEOUT" scp "${SCP_OPTS[@]}" -P "$PORT" "$TASK_SUBSET" \
    root@"$HOST":/data/task-subset.json
  REMOTE_TASK_SUBSET=/data/task-subset.json
else
  # The committed default ships inside tools.tgz; resolve it under $REPO.
  REMOTE_TASK_SUBSET=$DEFAULT_TASK_SUBSET
fi
run_timeout "$SCP_TIMEOUT" scp "${SCP_OPTS[@]}" -P "$PORT" "$REMOTE_SCRIPT" \
  "$ROOT/scripts/serve_config.py" "$ROOT/scripts/serve_timing.py" \
  "$ROOT/scripts/check_serve_argv.py" root@"$HOST":/data/
ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
  'tar -xzf /data/pack.tgz -C /data/repo && tar -xzf /data/tools.tgz -C /data/repo'

# The remote timeout is a duration from this launch: the box's clock may be
# skewed, so it computes its own deadline as now + RUN_SECONDS. It ends
# EVIDENCE_MARGIN_S before the deadman so the remote can write evidence.tgz and
# this host can pull it while the box is still up.
RUN_SECONDS=$((HARD_DEADLINE - $(date +%s) - EVIDENCE_MARGIN_S))
if [ "$RUN_SECONDS" -lt "$MIN_USEFUL_S" ]; then
  echo "LAUNCH: REFUSED remaining_s=$((HARD_DEADLINE - $(date +%s))) run_s=$RUN_SECONDS evidence_margin_s=$EVIDENCE_MARGIN_S"
  die "refusing to launch: not enough time for a useful run and its evidence"
fi
printf '+ ssh launch (nohup, timeout -k %ss %ss: evidence margin %ss before the deadman)\n' \
  "$KILL_AFTER_S" "$RUN_SECONDS" "$EVIDENCE_MARGIN_S"
ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
  "AA_MODEL_ID='$MODEL_ID' AA_MODEL_REV='$MODEL_REV' AA_SUITE_AA_SPEED='$SUITE_AA_SPEED' AA_REPLAY_CONCURRENCIES='$REPLAY_CONCURRENCIES' AA_REPLAY_DEADLINE_MIN='$REPLAY_DEADLINE_MIN' AA_NATURAL_REPLAY_C='$NATURAL_REPLAY_C' AA_NATURAL_REPLAY_DEADLINE_MIN='$NATURAL_REPLAY_DEADLINE_MIN' AA_UV_VERSION='$UV_VERSION' AA_WEIGHTS_BUDGET_MIN='$WEIGHTS_BUDGET_MIN' AA_WEIGHTS_TOTAL_GB='$WEIGHTS_TOTAL_GB' AA_SWEEP_OUTPUT_LEN='$SWEEP_OUTPUT_LEN' AA_SWEEP_WORKLOADS='$SWEEP_WORKLOADS' AA_SWEEP_NUM_PROMPTS='$SWEEP_NUM_PROMPTS' AA_SWEEP_HEADLINE_ONLY='$SWEEP_HEADLINE_ONLY' AA_SWEEP_MAX_ERROR_RATE='$SWEEP_MAX_ERROR_RATE' AA_STAGE='$STAGE' AA_ALLOW_NO_VERIFY='$ALLOW_UNVERIFIED' AA_RUN_SECONDS='$RUN_SECONDS' AA_RENTED_DPH='$OFFER_DPH' AA_TASK_SUBSET='$REMOTE_TASK_SUBSET' nohup timeout -k ${KILL_AFTER_S} ${RUN_SECONDS}s bash /data/run-remote.sh '$RUN_ID' '$GIT_SHA' </dev/null >/data/run.log 2>&1 & echo STARTED"
REMOTE_LAUNCHED_AT=$(date +%s)
note "remote launched run_seconds=$RUN_SECONDS evidence_margin=$EVIDENCE_MARGIN_S until=$HARD_DEADLINE"

if [ -n "$DEADLINE_SECONDS" ]; then
  DEADLINE=$(($(date +%s) + DEADLINE_SECONDS))
else
  # Follow the remote past its own timeout long enough to collect evidence,
  # but never walk into the deadman: the pull must win the race.
  DEADLINE=$((REMOTE_LAUNCHED_AT + RUN_SECONDS + PULL_GRACE_S))
  CAPPED=$((HARD_DEADLINE - 60))
  [ "$DEADLINE" -le "$CAPPED" ] || DEADLINE=$CAPPED
fi
STATUS=""
DEAD=0
UNREACHABLE=0
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  ALIVE_RC=0
  # The pid file, not pgrep: the ssh command that runs pgrep would match itself
  # and report a dead remote as alive. A stale pid only counts if /proc says it
  # is a live process whose cmdline is this script.
  ALIVE=$(ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" '
    pid=$(cat /data/run-remote.pid 2>/dev/null)
    if [ -z "$pid" ]; then
      echo nostart
    elif [ -r "/proc/$pid/cmdline" ] &&
      tr "\0" " " <"/proc/$pid/cmdline" | grep -q "run-remote\.sh"; then
      echo alive
    else
      echo gone
    fi' 2>/dev/null) || ALIVE_RC=$?
  STATUS=$(ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
    'cat /data/STATUS 2>/dev/null || true' 2>/dev/null || true)
  ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
    'tail -n 200 /data/run.log 2>/dev/null' >"$OUT/remote.log" 2>/dev/null || true
  [ -n "$STATUS" ] && break
  if [ "$ALIVE_RC" -ne 0 ] || [ "$ALIVE" = "unknown" ]; then
    SSH_FAILS=$((SSH_FAILS + 1))
    # A flaky ssh proxy is not a dead host: a running $0.22/h box was torn down
    # mid-run while the provider still reported it running. Ask the provider and
    # re-resolve the endpoint (proxy host and port can both move), and allow
    # more failures while it says running -- but still give up eventually, so a
    # box we can never reach does not bill for the whole cap.
    POLL_LIMIT=$SSH_FAIL_LIMIT
    POLL_NOTE=
    if [ "$PROVIDER" = vast ]; then
      POLL_STATE=$(vastai show instance "$INSTANCE_ID" --raw 2>/dev/null |
        python3 -c 'import json,sys
try:
    print(json.load(sys.stdin).get("actual_status") or "unknown")
except Exception:
    print("unknown")' 2>/dev/null || echo unknown)
      if [ "$POLL_STATE" = running ]; then
        POLL_LIMIT=$SSH_FAIL_LIMIT_RUNNING
        POLL_NOTE=" provider=running"
        NEW_URL=$(vastai ssh-url "$INSTANCE_ID" 2>/dev/null || true)
        case "$NEW_URL" in
          ssh://*)
            NEW_HP=${NEW_URL#ssh://root@}
            NEW_HOST=${NEW_HP%:*}
            NEW_PORT=${NEW_HP##*:}
            if [ -n "$NEW_HOST" ] && [ -n "$NEW_PORT" ] &&
              { [ "$NEW_HOST" != "$HOST" ] || [ "$NEW_PORT" != "$PORT" ]; }; then
              echo "REMOTE: endpoint moved to root@$NEW_HOST:$NEW_PORT; re-resolved"
              HOST=$NEW_HOST
              PORT=$NEW_PORT
            fi
            ;;
        esac
      fi
    fi
    echo "REMOTE: ssh poll failed (${SSH_FAILS}/${POLL_LIMIT})${POLL_NOTE}"
    if [ "$SSH_FAILS" -ge "$POLL_LIMIT" ]; then
      UNREACHABLE=1
      echo "REMOTE: unreachable after ${SSH_FAILS} consecutive ssh failures"
      break
    fi
  else
    SSH_FAILS=0
  fi
  if [ "$ALIVE" = "nostart" ]; then
    if [ $(($(date +%s) - REMOTE_LAUNCHED_AT)) -lt "$REMOTE_START_GRACE" ]; then
      ALIVE=alive
    else
      ALIVE=gone
    fi
  fi
  if [ "$ALIVE" = "gone" ]; then
    # The remote may have finished between the two ssh calls; check once more.
    sleep 1
    STATUS=$(ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" \
      'cat /data/STATUS 2>/dev/null || true' 2>/dev/null || true)
    [ -n "$STATUS" ] && break
    DEAD=1
    echo "REMOTE: died without STATUS"
    break
  fi
  sleep "$POLL_SECONDS"
done
[ "$DEAD" = 0 ] || STATUS="dead"
[ "$UNREACHABLE" = 0 ] || [ -n "$STATUS" ] || STATUS="unreachable"
echo "REMOTE: status=${STATUS:-timeout}"

mkdir -p "$OUT"
if ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" 'test -f /data/evidence.tgz'; then
  run_timeout "$SCP_TIMEOUT" scp "${SCP_OPTS[@]}" -P "$PORT" \
    root@"$HOST":/data/evidence.tgz "$OUT/evidence.tgz"
  run_timeout "$SCP_TIMEOUT" scp "${SCP_OPTS[@]}" -P "$PORT" \
    root@"$HOST":/data/evidence.tgz.sha256 "$OUT/evidence.tgz.sha256"
  rm -rf "$OUT/evidence"
  run_timeout "$SCP_TIMEOUT" scp "${SCP_OPTS[@]}" -r -P "$PORT" \
    root@"$HOST":/data/evidence "$OUT/evidence"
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
  EVIDENCE_PULLED=1
  EVIDENCE_PRESENT=1
  if [ "$REMOTE_SHA" = "$LOCAL_SHA" ]; then
    echo "EVIDENCE: $OUT/evidence.tgz sha256=$LOCAL_SHA OK"
  else
    EVIDENCE_OK=0
    echo "EVIDENCE: sha256 MISMATCH remote=$REMOTE_SHA local=$LOCAL_SHA"
  fi
else
  # collect may have been KILLed before writing the archive; the raw evidence
  # directory is still worth pulling, and the scorecard can mark it NO-DATA.
  rm -rf "$OUT/evidence"
  if run_timeout "$SCP_TIMEOUT" scp "${SCP_OPTS[@]}" -r -P "$PORT" \
    root@"$HOST":/data/evidence "$OUT/evidence"; then
    EVIDENCE_PULLED=1
    EVIDENCE_PRESENT=1
    echo "EVIDENCE: tgz missing; pulled raw /data/evidence -> $OUT/evidence"
  else
    EVIDENCE_PRESENT=0
    echo "EVIDENCE: missing (remote produced none)"
  fi
fi
ssh "${SSH_OPTS[@]}" -p "$PORT" root@"$HOST" 'touch /data/PULLED' 2>/dev/null || true

if [ -f "$OUT/evidence/run.log" ]; then
  cp "$OUT/evidence/run.log" "$OUT/remote.log"
fi
note "remote status=${STATUS:-timeout}"

# Destroy before the scorecard: everything from here is local, and a scorecard
# failure must not leave a billed instance running.
LEAKED=0
if [ "$CREATED" = 1 ] && [ "$DESTROYED" = 0 ]; then
  DESTROY_ISSUED=1
  printf '+ vastai destroy instance %s -y (before the local scorecard)\n' "$INSTANCE_ID"
  vastai destroy instance "$INSTANCE_ID" -y ||
    echo "DESTROY: command failed; checking the listing" >&2
  check_gone || LEAKED=1
fi

# The primary scorecard (time and cost per Index task) is computed on the
# pulled evidence, on this machine. It reads the machine-readable JSON: the
# sweep cells, both replay arms' sessions, the suite's task rows and the run
# metadata. scorecard.md/json stay in evidence.
SCORECARD_PY=${AA_SCORECARD_PY:-$ROOT/tools/benchsuite/aa_scorecard.py}
SCORECARD_OK=1
if [ "$STAGE" != all ]; then
  echo "SCORECARD: SKIPPED stage=$STAGE (the scorecard needs every stage's evidence)"
elif [ -f "$SCORECARD_PY" ]; then
  mkdir -p "$OUT/evidence/scorecard"
  # Exit contract: 0 = every primary metric MEASURED at c=1 and c=10; 3 = a
  # primary input is missing (NO-DATA); 2 = usage; anything else = failure.
  # The scorecard's stdout line is not a verdict; its exit code is.
  SCORECARD_RC=0
  python3 "$SCORECARD_PY" score \
      --run-dir "$OUT/evidence" \
      --sweep-dir "$OUT/evidence/sweep" \
      --replay-dir "$OUT/evidence" \
      --suite "$OUT/evidence/suite/tasks.jsonl" \
      --manifest "$OUT/evidence/run-metadata.json" \
      --node-usd-per-hour "$OFFER_DPH" \
      --out "$OUT/evidence/scorecard" 2>&1 | tee "$OUT/scorecard.log" ||
    SCORECARD_RC=$?
  case "$SCORECARD_RC" in
    0)
      echo "SCORECARD: PASS out=$OUT/evidence/scorecard"
      ;;
    3)
      SCORECARD_OK=0
      echo "SCORECARD: NO-DATA out=$OUT/evidence/scorecard (primary input missing; exit 3)"
      ;;
    *)
      SCORECARD_OK=0
      echo "SCORECARD: FAIL rc=$SCORECARD_RC out=$OUT/evidence/scorecard"
      ;;
  esac
else
  SCORECARD_OK=0
  echo "SCORECARD: NOT-RUN reason=missing $SCORECARD_PY"
fi

[ "$LEAKED" = 0 ] || die "instance still listed after destroy; check it by hand"
[ "$EVIDENCE_PRESENT" = 1 ] ||
  die "evidence missing even though remote status=${STATUS:-timeout}; nothing was pulled to $OUT"
[ "$EVIDENCE_OK" = 1 ] || die "evidence sha256 mismatch; evidence in $OUT"
# Exit 7 from the remote means the weights could not arrive inside the
# bring-up budget, or the download failed outright. The box is already
# destroyed above; record the machine so the offer filter and the watcher skip
# it, and report the measured rate that made the call.
if [ "$STATUS" = "7" ]; then
  RATE_LINE=$(grep -h '^WEIGHTS-RATE: \(SLOW\|FAIL\)' "$OUT/remote.log" \
    "$OUT/evidence/weights-rate.log" 2>/dev/null | tail -1 || true)
  if [ -n "${MACHINE_ID:-}" ]; then
    mkdir -p "$OUT_ROOT"
    printf '%s\n' "$MACHINE_ID" >>"$BAD_HOSTS"
  fi
  echo "SLOW-HOST: machine_id=${MACHINE_ID:-unknown} instance=$INSTANCE_ID ${RATE_LINE:-no rate line in evidence}"
  echo "SLOW-HOST: excluded machine_id=${MACHINE_ID:-unknown} from future offers ($BAD_HOSTS)"
  die "this host could not fetch the weights inside the bring-up budget; destroyed, evidence in $OUT"
fi
[ "$STATUS" = "0" ] || die "remote rc=${STATUS:-timeout}; evidence in $OUT"
[ "$SCORECARD_OK" = 1 ] ||
  die "the primary scorecard failed or its tool is missing; evidence in $OUT"
if [ "$STAGE" != all ]; then
  printf '%s\tPASS\t%s\t%s\t%s\n' "$STAGE" "$RUN_ID" "$GIT_SHA" \
    "$(date -u +%FT%TZ)" >>"$STAGE_LEDGER"
  echo "STAGE-DONE: stage=$STAGE out=$OUT ledger=$STAGE_LEDGER"
fi
echo "AA-SESSION-DONE: out=$OUT"
