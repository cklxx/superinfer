# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local-side tests for scripts/aa-session-sxm.sh with fake vastai/ssh/scp."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import regex as re

REPO = Path(__file__).resolve().parents[1]
LAUNCHER = REPO / "scripts/aa-session-sxm.sh"

VASTAI = r"""#!/usr/bin/env bash
R=${AA_FAKE_REMOTE:?}
echo "vastai $*" >> "$R/vastai.log"
case "$1 $2" in
  "search offers")
    if [ -n "${AA_FAKE_OFFERS:-}" ]; then cat "$AA_FAKE_OFFERS"; exit 0; fi
    cat <<JSON
[{"id": 111, "num_gpus": 4, "gpu_name": "H200",
  "driver_version": "580.65.06", "compute_cap": 90, "geolocation": "US",
  "rentable": true, "disk_space": 2000, "dph_total": 29.39, "machine_id": 7,
  "inet_down": 6000},
 {"id": 222, "num_gpus": 4, "gpu_name": "H200 NVL",
  "driver_version": "580.65.06", "compute_cap": 90, "geolocation": "US",
  "rentable": true, "disk_space": 2000, "dph_total": 19.0, "machine_id": 8,
  "inet_down": 6000}]
JSON
    ;;
  "show user") echo "{\"credit\": ${AA_FAKE_CREDIT:-500.0}}" ;;
  "create instance")
    label=""
    prev=""
    for arg in "$@"; do
      [ "$prev" = "--label" ] && label=$arg
      prev=$arg
    done
    # Write first, then optionally hang: models an instance that exists and is
    # billing while the CLI has not returned yet.
    {
      printf '{"id": 123456, "label": "%s", ' "$label"
      printf '"actual_status": "running", "intended_status": "running", '
      printf '"dph_total": %s, ' "${AA_FAKE_ACTUAL_DPH:-29.39}"
      printf '"public_ipaddr": "127.0.0.1", '
      printf '"ports": {"22/tcp": [{"HostPort": "2222"}]}, "machine_id": 7}\n'
    } > "$R/instance"
    [ -z "${AA_FAKE_CREATE_SLEEP:-}" ] || sleep "$AA_FAKE_CREATE_SLEEP"
    if [ -n "${AA_FAKE_CREATE_OUT:-}" ]; then
      printf '%s\n' "$AA_FAKE_CREATE_OUT"
      exit "${AA_FAKE_CREATE_RC:-0}"
    fi
    if [ "${AA_FAKE_CREATE_ERROR:-0}" = 1 ]; then exit 1; fi
    echo '{"success": true, "new_contract": 123456, "instance_api_key": "SUPERSECRET"}'
    ;;
  "attach ssh") exit 0 ;;
  "ssh-url "*) [ "${AA_FAKE_NO_SSH_URL:-0}" = 1 ] || echo "ssh://root@127.0.0.1:2222" ;;
  "show instance")
    [ -f "$R/instance" ] || exit 1
    shown=$(cat "$R/shown" 2>/dev/null || echo 0)
    echo $((shown + 1)) > "$R/shown"
    if [ "$shown" -lt "${AA_FAKE_PORTS_LATE_N:-0}" ]; then
      # The ip is known before the port mapping is.
      sed 's/"ports": {"22\/tcp": \[{"HostPort": "2222"}\]}/"ports": {}/' "$R/instance"
    elif [ "${AA_FAKE_EXITED:-0}" = 1 ]; then
      sed -e 's/"actual_status": "running"/"actual_status": "exited"/' \
        -e 's/"intended_status": "running"/"intended_status": "stopped"/' \
        "$R/instance"
    elif [ "${AA_FAKE_NO_PUBLIC_IP:-0}" = 1 ]; then
      sed 's/"public_ipaddr": "127.0.0.1"/"public_ipaddr": ""/' "$R/instance"
    else
      cat "$R/instance"
    fi
    ;;
  "logs "*) echo "vastai logs instance=$2: Authentication refused" ;;
  "show instances")
    n=$(cat "$R/si_count" 2>/dev/null || echo 0)
    n=$((n + 1))
    echo "$n" > "$R/si_count"
    if [ -f "$R/instance" ] && [ "$n" -le "${AA_FAKE_HIDE_N:-0}" ]; then
      echo '[]'
    elif [ -f "$R/instance" ]; then
      if [ -f "$R/lag" ]; then
        l=$(cat "$R/lag")
        if [ "$l" -le 0 ]; then
          rm -f "$R/instance" "$R/lag"
          echo '[]'
          exit 0
        fi
        echo $((l - 1)) > "$R/lag"
      fi
      sed 's/^/[/; s/$/]/' "$R/instance"
    else
      echo '[]'
    fi
    ;;
  "destroy instance")
    [ "${AA_FAKE_NO_DESTROY:-0}" = 1 ] && exit 0
    echo "$3" >> "$R/destroy.log"
    [ -z "${AA_FAKE_DESTROY_SLEEP:-}" ] || sleep "$AA_FAKE_DESTROY_SLEEP"
    if [ "${AA_FAKE_DESTROY_FAIL:-0}" = 1 ]; then exit 1; fi
    if [ -n "${AA_FAKE_DESTROY_FAIL_N:-}" ]; then
      failed=$(cat "$R/dfail" 2>/dev/null || echo 0)
      if [ "$failed" -lt "${AA_FAKE_DESTROY_FAIL_N}" ]; then
        echo $((failed + 1)) > "$R/dfail"
        exit 1
      fi
    fi
    if [ -n "${AA_FAKE_DESTROY_LAG_N:-}" ]; then
      echo "${AA_FAKE_DESTROY_LAG_N}" > "$R/lag"
    else
      rm -f "$R/instance"
    fi
    exit 0
    ;;
  *) exit 0 ;;
esac
"""

SSH = r"""#!/usr/bin/env bash
R=${AA_FAKE_REMOTE:?}
cmd="${!#}"
echo "ssh $cmd" >> "$R/ssh.log"
echo "$*" >> "$R/ssh-argv.log"
# Port 22 on a Vast host's public ip is the host's sshd, not the container.
case " $* " in *" -p 22 "*) exit 255 ;; esac
# A box whose sshd refuses every connection (bad authorized_keys ownership).
if [ "${AA_FAKE_SSH_REFUSED:-0}" = 1 ]; then exit 255; fi
# A host that stops answering only after the remote was launched.
if [ "${AA_FAKE_UNREACHABLE:-0}" = 1 ] && [ -f "$R/launched" ]; then exit 255; fi
case "$cmd" in
  *"cat /data/STATUS"*) [ -f "$R/STATUS" ] && cat "$R/STATUS"; exit 0 ;;
  *"tail -n 200 /data/run.log"*) [ -f "$R/run.log" ] && cat "$R/run.log"; exit 0 ;;
  *"test -f /data/evidence.tgz"*)
    [ "${AA_FAKE_NO_EVIDENCE:-0}" = 1 ] && exit 1
    [ -f "$R/evidence.tgz" ] && exit 0
    exit 1
    ;;
  *"touch /data/PULLED"*) touch "$R/PULLED"; exit 0 ;;
  *"run-remote.pid"*)
    if [ "${AA_FAKE_REMOTE_DIES:-0}" = 1 ]; then echo gone; else echo alive; fi
    exit 0
    ;;
  *"test -f /data/STATUS"*) [ -f "$R/STATUS" ] && exit 0; exit 1 ;;
  *"nohup bash /data/deadman.sh"*) echo DEADMAN-STARTED; exit 0 ;;
  *"nohup timeout"*)
    touch "$R/launched"
    if [ "${AA_FAKE_STATUS:-0}" != hold ] && [ ! -f "$R/STATUS" ]; then
      printf '%s\n' "${AA_FAKE_STATUS:-0}" > "$R/STATUS"
    fi
    echo STARTED
    exit 0
    ;;
  *) exit 0 ;;
esac
"""

SCP = r"""#!/usr/bin/env bash
R=${AA_FAKE_REMOTE:?}
echo "scp-argv $*" >> "$R/scp-argv.log"
# Only the payload upload hangs (the deadman must go first).
case "$*" in
  *pack.tgz* | *tools.tgz*)
    # exec so a timeout can kill the sleep itself (no orphan holding the pipe)
    [ -z "${AA_FAKE_SCP_SLEEP:-}" ] || exec sleep "$AA_FAKE_SCP_SLEEP"
    ;;
esac
dest="${!#}"
src=""
for a in "$@"; do case "$a" in root@*:*) src="${a#*:}" ;; esac; done
echo "scp $src -> $dest" >> "$R/scp.log"
case "$src" in
  /data/evidence.tgz) cp "$R/evidence.tgz" "$dest" ;;
  /data/evidence.tgz.sha256)
    if [ "${AA_FAKE_EVIDENCE_SHA_BAD:-0}" = 1 ]; then
      printf '%064d  evidence.tgz\n' 0 > "$dest"
    else
      cp "$R/evidence.tgz.sha256" "$dest"
    fi
    ;;
  /data/evidence) rm -rf "$dest"; cp -r "$R/evidence" "$dest" ;;
  *) exit 0 ;;
esac
"""


SCORECARD_PASS = r"""#!/usr/bin/env python3
import json
import os
import sys

args = sys.argv


def value(flag):
    return args[args.index(flag) + 1] if flag in args else None


remote = os.environ["AA_FAKE_REMOTE"]
# The scorecard must run only after the instance is destroyed.
if os.path.exists(os.path.join(remote, "instance")):
    print("SCORECARD: FAIL instance still exists")
    sys.exit(1)
problems = []
if args[1:2] != ["score"]:
    problems.append("subcommand")
for flag in ("--run-dir", "--sweep-dir", "--replay-dir", "--suite", "--manifest"):
    if value(flag) is None:
        problems.append(flag)
if value("--node-usd-per-hour") is None:
    problems.append("--node-usd-per-hour")
out = value("--out")
if out is None:
    problems.append("--out")
if problems:
    print("SCORECARD: FAIL args " + ",".join(problems))
    sys.exit(2)
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "scorecard.json"), "w") as handle:
    json.dump({"fixture": True, "node": value("--node-usd-per-hour")}, handle)
with open(os.path.join(out, "scorecard.md"), "w") as handle:
    handle.write("# fixture scorecard\n")
print("SCORECARD: PASS fixture")
"""

SCORECARD_FAIL = r"""#!/usr/bin/env python3
import os
import sys

remote = os.environ["AA_FAKE_REMOTE"]
if os.path.exists(os.path.join(remote, "instance")):
    print("SCORECARD: FAIL instance still exists")
    sys.exit(2)
print("SCORECARD: FAIL fixture")
sys.exit(1)
"""

# The scorecard's exit 3 means a primary input is missing: the session must
# report NO-DATA, not PASS (its stdout still says "SCORECARD: out=...").
SCORECARD_NO_DATA = r"""#!/usr/bin/env python3
import os
import sys

remote = os.environ["AA_FAKE_REMOTE"]
if os.path.exists(os.path.join(remote, "instance")):
    print("SCORECARD: FAIL instance still exists")
    sys.exit(2)
print("SCORECARD: out=fixture status=NO-DATA")
sys.exit(3)
"""


def _write(path: Path, text: str, mode: int = 0o755) -> None:
    path.write_text(text)
    path.chmod(mode)


def full_sha() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()


def build_pack(
    tmp_path: Path, rev: str | None = None, name: str = "fake-pack.tgz"
) -> Path:
    """A pack_overlay.sh-shaped tarball: overlay.list plus the replay inputs.

    The replay reads superinfer/reports/data/real-load/{histories.json.gz,
    manifest.json}; pack_overlay.sh ships all of superinfer/, so the fake pack
    carries them at their real sha256 values.
    """
    source = tmp_path / f"pack-src-{name}"
    (source / "superinfer/align").mkdir(parents=True, exist_ok=True)
    (source / "superinfer/reports/data/real-load").mkdir(parents=True, exist_ok=True)
    (source / "superinfer/align/overlay.list").write_text(
        f"# rev {rev or full_sha()}\n# base deadbeef\n"
    )
    for rel in (
        "superinfer/align/node_check.sh",
        "superinfer/reports/data/real-load/histories.json.gz",
        "superinfer/reports/data/real-load/manifest.json",
    ):
        (source / rel).write_bytes((REPO / rel).read_bytes())
    pack = tmp_path / name
    subprocess.run(
        ["tar", "czf", str(pack), "-C", str(source), "."],
        check=True,
        timeout=120,
    )
    return pack


def build_tools_pack(
    tmp_path: Path, name: str = "fake-tools.tgz", poison: str | None = None
) -> Path:
    """A hermetic `git archive tools/...`-shaped pack for the launcher tests.

    The launcher's preflight scans the uploaded datasets for the DeepSeek image
    token. Tests must not depend on the repository's current data, and the
    poisoned variant proves the preflight fails closed before renting.
    """
    source = tmp_path / f"tools-src-{name}"
    for rel in (
        "tools/benchsuite/run_suite.py",
        "tools/benchsuite/replay_traces.py",
        "tools/benchsuite/sse_delta.py",
        "tools/benchsuite/data/agentic-traces.jsonl",
        "tools/benchsuite/data/agentic-traces.manifest.json",
        "tools/benchsuite/data/task-subset-aa-session.json",
        "tools/benchsuite/vendor/deepseek_v41_encoding.py",
        "tools/sweep/plan.json",
        "tools/sweep/run_plan.py",
    ):
        src = REPO / rel
        if not src.is_file():
            continue
        dest = source / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src.read_bytes())
    if poison:
        victim = source / "tools/benchsuite/data" / poison
        victim.parent.mkdir(parents=True, exist_ok=True)
        victim.write_text('{"prompt": "look <｜deepseek_image｜>"}\n')
    archive = tmp_path / name
    subprocess.run(
        ["tar", "czf", str(archive), "-C", str(source), "."],
        check=True,
        timeout=120,
    )
    return archive


@pytest.fixture
def harness(tmp_path):
    bin_dir = tmp_path / "bin"
    remote = tmp_path / "remote"
    out = tmp_path / "out"
    for path in (bin_dir, remote, out):
        path.mkdir()
    _write(bin_dir / "vastai", VASTAI)
    _write(bin_dir / "ssh", SSH)
    _write(bin_dir / "scp", SCP)
    _write(bin_dir / "aa_scorecard.py", SCORECARD_PASS)
    _write(bin_dir / "aa_scorecard_fail.py", SCORECARD_FAIL)
    _write(bin_dir / "aa_scorecard_no_data.py", SCORECARD_NO_DATA)

    evidence = remote / "evidence/suite"
    evidence.mkdir(parents=True)
    (evidence / "summary.json").write_text("{}\n")
    subprocess.run(
        [
            "tar",
            "czf",
            str(remote / "evidence.tgz"),
            "-C",
            str(remote / "evidence"),
            ".",
        ],
        check=True,
    )
    digest = hashlib.sha256((remote / "evidence.tgz").read_bytes()).hexdigest()
    (remote / "evidence.tgz.sha256").write_text(f"{digest}  evidence.tgz\n")

    pack = build_pack(tmp_path)
    tools = build_tools_pack(tmp_path)
    ssh_key = tmp_path / "key.pub"
    ssh_key.write_text("ssh-ed25519 AAAAtest\n")
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("{}\n")
    return SimpleNamespace(
        bin=bin_dir,
        remote=remote,
        out=out,
        pack=pack,
        tools=tools,
        ssh_key=ssh_key,
        tokenizer=tokenizer,
        tmp=tmp_path,
    )


def launcher_env(h: SimpleNamespace, **extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "PATH": f"{h.bin}:{env['PATH']}",
            "AA_FAKE_REMOTE": str(h.remote),
            "AA_TOKENIZER": str(h.tokenizer),
            "AA_POLL_SECONDS": "0",
            "AA_DEADLINE_SECONDS": "3",
            "AA_SKIP_TOKENIZER_CHECK": "1",
            "AA_SCORECARD_PY": str(h.bin / "aa_scorecard.py"),
            "AA_TOOLS_TGZ": str(h.tools),
            "SSH_KEY": str(h.ssh_key),
        }
    )
    env.pop("SUPERINFER_NOTIFY_WEBHOOK", None)
    env.update(extra)
    return env


def run_launcher(
    h: SimpleNamespace,
    *args: str,
    env: dict | None = None,
    timeout: int = 120,
    full_suite: bool = True,
) -> subprocess.CompletedProcess:
    extra = ["--full-suite"] if full_suite else []
    return subprocess.run(
        [
            "bash",
            str(LAUNCHER),
            "--max-min",
            "20",
            "--pack",
            str(h.pack),
            "--out-dir",
            str(h.out),
            "--run-id",
            "run",
            *extra,
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env or launcher_env(h),
    )


def calls(h: SimpleNamespace, name: str) -> list[str]:
    log = h.remote / f"{name}.log"
    return log.read_text().splitlines() if log.exists() else []


def spawn_launcher(
    h: SimpleNamespace, *extra_args: str, env: dict | None = None
) -> subprocess.Popen:
    return subprocess.Popen(
        [
            "bash",
            str(LAUNCHER),
            "--max-min",
            "20",
            "--pack",
            str(h.pack),
            "--out-dir",
            str(h.out),
            "--run-id",
            "run",
            "--full-suite",
            *extra_args,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env or launcher_env(h),
        start_new_session=True,
    )


def wait_for(predicate, timeout: float = 30) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def interrupt(process: subprocess.Popen, sig: int = signal.SIGINT) -> tuple[str, int]:
    os.killpg(process.pid, sig)
    out, _ = process.communicate(timeout=90)
    return out, process.returncode


def destroy_ids(h: SimpleNamespace) -> list[str]:
    log = h.remote / "destroy.log"
    return log.read_text().split() if log.exists() else []


def test_dry_run_makes_no_vastai_call_and_prints_the_plan(harness):
    result = run_launcher(harness, "--dry-run", env=launcher_env(harness))
    assert result.returncode == 0, result.stderr
    assert calls(harness, "vastai") == []
    assert "COST-ESTIMATE: $29.39/h" in result.stdout
    assert "vastai create instance" in result.stdout
    assert "REMOTE-SCRIPT-BEGIN" in result.stdout
    assert "local watchdog" in result.stdout
    assert "\nCLEANUP: DESTROYED" not in result.stdout


def test_every_remote_helper_is_defined_before_it_is_called(harness):
    # The jit_probe step called run_step 50 lines before run_step existed, and
    # `bash -n` cannot see it: the box died with "run_step: command not found"
    # after the setup block had already been paid for.
    result = run_launcher(harness, "--print-remote", env=launcher_env(harness))
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    defined: dict[str, int] = {}
    for i, line in enumerate(lines):
        match = re.match(r"^([a-z_][a-z0-9_]*)\(\) \{", line)
        if match:
            defined.setdefault(match.group(1), i)
    # Only top-level calls matter: bash resolves a name inside a function body
    # when that function runs, so stage_done() may call stop_serving above it.
    called: dict[str, int] = {}
    in_body = False
    for i, line in enumerate(lines):
        if re.match(r"^[a-z_][a-z0-9_]*\(\) \{", line):
            in_body = True
            continue
        if in_body:
            in_body = line != "}"
            continue
        if line.strip().startswith("#"):
            continue
        for name in defined:
            if re.search(rf"(^|[|&;( ]){name}(\s|$)", line):
                called.setdefault(name, i)
    too_early = {
        name: (call, defined[name])
        for name, call in called.items()
        if call < defined[name]
    }
    assert not too_early, f"called before defined: {too_early}"


def test_the_setup_drops_the_images_uv_environment_before_installing(harness):
    # vllm/vllm-openai sets UV_OVERRIDE=/etc/uv-overrides.txt (an unhashed
    # nvidia-nccl pin for its own build). uv applies an override to every
    # resolution, so --require-hashes cannot be satisfied and the setup block
    # died on a $20.98/h box. runtime_venv.sh drops UV_* for the same reason.
    result = run_launcher(harness, "--print-remote", env=launcher_env(harness))
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    dropped = next(
        i for i, line in enumerate(lines) if "compgen -e" in line and "UV_" in line
    )
    first_uv = next(
        i
        for i, line in enumerate(lines)
        if "astral.sh/uv" in line or ("UVBIN" in line and "pip" in line)
    )
    assert dropped < first_uv, "UV_* must be dropped before the first uv call"


def test_the_pandas_install_does_not_re_resolve_the_serving_venv(harness):
    # Live failure on a $20.98/h 4xH200 (2026-11-12): pandas.lock is the full
    # compiled closure, but without --no-deps uv re-resolved against the
    # installed torch and refused the run because nvidia-nccl-cu13 has no hash
    # in that file. Hashes must still be enforced.
    result = run_launcher(harness, "--print-remote", env=launcher_env(harness))
    assert result.returncode == 0, result.stderr
    installs = [
        line
        for line in result.stdout.splitlines()
        if "pip install" in line and "--require-hashes" in line
    ]
    assert len(installs) == 2, installs  # the serving venv's pandas, the grader's
    for install in installs:
        assert ".lock" in install, install
        assert "--no-deps" in install, install


def test_the_offer_filter_skips_a_cheap_offer_on_a_slow_link(tmp_path):
    # Live 2026-11-12: a $14.74/h 4xH200 on an 888 Mbit link is the cheapest
    # offer, but 510 GB of weights take ~77 min at that rate -- more than the
    # whole credit buys. The filter must take the dearer, faster host.
    offers = [
        {
            "id": 1,
            "machine_id": 155284,
            "gpu_name": "H200",
            "num_gpus": 4,
            "driver_version": "580.95.05",
            "compute_cap": 900,
            "geolocation": "Romania, RO",
            "rentable": True,
            "dph_total": 14.74,
            "disk_space": 1838,
            "inet_down": 888,
        },
        {
            "id": 2,
            "machine_id": 155083,
            "gpu_name": "H200",
            "num_gpus": 4,
            "driver_version": "580.95.05",
            "compute_cap": 900,
            "geolocation": "Texas, US",
            "rentable": True,
            "dph_total": 20.79,
            "disk_space": 21172,
            "inet_down": 7266,
        },
    ]
    path = tmp_path / "offers.json"
    path.write_text(json.dumps(offers))
    script = _filter_script(tmp_path)

    def pick(min_inet: str) -> str:
        proc = subprocess.run(
            [sys.executable, str(script), str(path), "700", ""],
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "AA_MIN_INET_MBPS": min_inet},
        )
        assert proc.returncode == 0, proc.stderr
        return proc.stdout.strip()

    assert pick("2000").startswith("2|20.7900|H200|")
    assert "inet=7266Mbps" in pick("2000")
    # Without a floor the cheap slow host wins, which is the bug.
    assert pick("0").startswith("1|14.7400|H200|")


def test_a_short_rental_can_drop_input_lengths_and_shrink_the_sample(harness, tmp_path):
    # 32 prompts x 4,000 output tokens at c=1 outlasts a one-hour box. Both
    # knobs must still leave a plan run_plan.py accepts: the workload ids are
    # fixed in id and order, so a dropped length has to be marked NOT-AA.
    remote = run_launcher(harness, "--print-remote", env=launcher_env(harness))
    assert remote.returncode == 0, remote.stderr
    bodies = [
        block.split("\nPY\n", 1)[0]
        for block in remote.stdout.split("<<'PY'\n")[1:]
        if "AA_SWEEP_WORKLOADS" in block.split("\nPY\n", 1)[0]
    ]
    assert len(bodies) == 1, "one plan-rewrite block"
    rewrite = tmp_path / "plan_rewrite.py"
    rewrite.write_text(bodies[0])
    out = tmp_path / "sweep-plan.json"
    deadline = time.time() + 3600
    result = subprocess.run(
        [
            sys.executable,
            str(rewrite),
            str(REPO / "tools/sweep/plan.json"),
            str(out),
            str(deadline),
            "70",
            "120",
            "10",
            "20",
            "27",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        env={
            **os.environ,
            "AA_SWEEP_OUTPUT_LEN": "4000",
            "AA_SWEEP_HEADLINE_ONLY": "1",
            "AA_SWEEP_MAX_ERROR_RATE": "0",
            "AA_SWEEP_WORKLOADS": "1k,10k",
            "AA_SWEEP_NUM_PROMPTS": "10",
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "dropped=['100k']" in result.stdout
    assert "num_prompts=10" in result.stdout
    # The sweep's own timeout must end inside the box's window, not at the
    # plan's 165 minutes.
    assert "SWEEP-PLAN: budget_min=50 (was 165" in result.stdout
    plan = json.loads(out.read_text())
    runnable = [w for w in plan["aa"]["workloads"] if not w.get("not_aa")]
    assert [w["id"] for w in runnable] == ["1k", "10k"]
    assert [w["num_prompts"] for w in runnable] == [10, 10]
    assert [w["output_len"] for w in runnable] == [4000, 4000]
    assert plan["aa"]["concurrency"] == [1, 10]
    assert plan["budget_min"] == 50
    # And run_plan.py still accepts it.
    check = subprocess.run(
        [
            sys.executable,
            str(REPO / "tools/sweep/run_plan.py"),
            "--plan",
            str(out),
            "--out",
            str(tmp_path / "sweepout"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert check.returncode == 0, check.stdout + check.stderr
    assert "PLAN: workloads=4 runnable=2" in check.stdout
    assert "cells=4" in check.stdout


def test_the_default_image_is_the_official_vllm_cuda13_image(harness):
    # AGENTS.md section 3: benchmark on the project's own image. A
    # nvidia/cuda:*-base image has no nvcc, which killed two paid serve runs.
    result = run_launcher(harness, "--dry-run", env=launcher_env(harness))
    assert result.returncode == 0, result.stderr
    create = next(
        line for line in result.stdout.splitlines() if "vastai create instance" in line
    )
    assert "--image vllm/vllm-openai:" in create
    assert "nvidia/cuda:" not in create
    remote = run_launcher(harness, "--print-remote", env=launcher_env(harness))
    assert "SETUP-PKGS: image already has" in remote.stdout


def test_print_remote_emits_only_the_remote_script(harness):
    result = run_launcher(harness, "--print-remote", env=launcher_env(harness))
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("#!/usr/bin/env bash\n")
    assert result.stdout.rstrip().endswith('echo "REMOTE: DONE $(date -u +%FT%TZ)"')
    assert "CLEANUP:" not in result.stdout
    assert "\nPLAN: " not in result.stdout
    assert '--root "$REPO"' in result.stdout
    assert "--profile aa --concurrency 10 --max-error-rate 0.01" in result.stdout
    assert "--price-profile deepseek-v4.1-flash-1017" in result.stdout
    assert "--max-error-rate 0.01 --price-profile" in result.stdout
    assert "^(AA-SHAPED|AA-V3): " in result.stdout
    script = harness.tmp / "remote.sh"
    script.write_text(result.stdout)
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    assert calls(harness, "vastai") == []


def test_print_deadman_emits_the_on_box_stop_script(harness):
    result = run_launcher(harness, "--print-deadman", env=launcher_env(harness))
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("#!/usr/bin/env bash")
    assert "vastai" in result.stdout and "stop instance" in result.stdout
    assert "vastai==1.11.0" in result.stdout
    assert "DEADMAN: PASS" in result.stdout
    assert calls(harness, "vastai") == []


def test_success_creates_runs_evidence_and_destroys_in_order(harness):
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "AA-SESSION-DONE" in result.stdout
    assert "EVIDENCE:" in result.stdout and "OK" in result.stdout
    assert "CLEANUP: DESTROYED" in result.stdout
    log = calls(harness, "vastai")
    create = next(i for i, line in enumerate(log) if "create instance" in line)
    destroy = next(i for i, line in enumerate(log) if "destroy instance" in line)
    # cleanup looks the label up before destroying, then verifies afterwards
    listed_after = max(i for i, line in enumerate(log) if "show instances" in line)
    assert create < destroy < listed_after
    assert "OFFER: id=111" in result.stdout  # the NVL row is filtered out
    assert "CREDIT: $500.00; cap $9.80; OK" in result.stdout


def test_a_remote_step_failure_still_pulls_evidence_and_destroys(harness):
    result = run_launcher(
        harness, "--yes", env=launcher_env(harness, AA_FAKE_STATUS="1")
    )
    assert result.returncode != 0
    assert "remote rc=1" in result.stderr
    assert any("destroy instance" in line for line in calls(harness, "vastai"))
    assert (harness.out / "run/evidence/suite/summary.json").is_file()


def test_sigint_destroys_the_instance(harness):
    env = launcher_env(
        harness, AA_POLL_SECONDS="1", AA_DEADLINE_SECONDS="60", AA_FAKE_STATUS="hold"
    )
    process = subprocess.Popen(
        [
            "bash",
            str(LAUNCHER),
            "--max-min",
            "20",
            "--pack",
            str(harness.pack),
            "--out-dir",
            str(harness.out),
            "--run-id",
            "run",
            "--full-suite",
            "--yes",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if any("create instance" in line for line in calls(harness, "vastai")):
                break
            time.sleep(0.05)
        time.sleep(0.5)
        process.send_signal(signal.SIGINT)
        out, _ = process.communicate(timeout=60)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
    assert process.returncode != 0
    assert any("destroy instance" in line for line in calls(harness, "vastai"))
    assert "CLEANUP: DESTROYED" in out


def test_watchdog_destroys_when_the_run_hangs(harness):
    env = launcher_env(
        harness,
        AA_POLL_SECONDS="1",
        AA_DEADLINE_SECONDS="4",
        AA_WATCHDOG_SECONDS="1",
        AA_FAKE_STATUS="hold",
    )
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    local = (harness.out / "run/local.log").read_text()
    assert "WATCHDOG: destroy instance=123456" in local
    assert "CLEANUP: DESTROYED" in result.stdout


def test_a_failed_destroy_reports_leaked_and_exits_nonzero(harness):
    env = launcher_env(harness, AA_FAKE_DESTROY_FAIL="1")
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode == 5
    assert "CLEANUP: LEAKED instance=123456" in result.stdout + result.stderr


def test_no_matching_offer_refuses_before_create(harness):
    offers = harness.tmp / "offers.json"
    offers.write_text(
        '[{"id": 9, "num_gpus": 4, "gpu_name": "NVIDIA H200 NVL",'
        ' "driver_version": "580.65.06", "compute_cap": 90, "geolocation": "US",'
        ' "rentable": true, "disk_space": 2000, "dph_total": 19.0,'
        ' "inet_down": 6000}]\n'
    )
    result = run_launcher(
        harness, "--yes", env=launcher_env(harness, AA_FAKE_OFFERS=str(offers))
    )
    assert result.returncode != 0
    assert "no 4x H200 SXM offer" in result.stderr
    assert not any("create instance" in line for line in calls(harness, "vastai"))


def test_insufficient_credit_refuses_before_create(harness):
    result = run_launcher(
        harness, "--yes", env=launcher_env(harness, AA_FAKE_CREDIT="1.0")
    )
    assert result.returncode != 0
    assert "INSUFFICIENT" in result.stdout
    assert not any("create instance" in line for line in calls(harness, "vastai"))


def test_notifier_starts_with_the_wall_start(harness):
    result = run_launcher(harness, "--yes", "--notify", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SUPERINFER_RUN_STARTED_AT=" in result.stdout
    notify = harness.out / "run/notify.out"
    assert notify.is_file() and notify.read_text().strip()


def _gnu_host() -> bool:
    tar = subprocess.run(["tar", "--version"], capture_output=True, text=True)
    sed = subprocess.run(["sed", "--version"], capture_output=True, text=True)
    return "GNU tar" in tar.stdout and "GNU sed" in sed.stdout


@pytest.mark.skipif(_gnu_host(), reason="a GNU host can build the pack locally")
def test_a_non_gnu_host_refuses_before_renting_without_pack(harness):
    result = subprocess.run(
        [
            "bash",
            str(LAUNCHER),
            "--max-min",
            "20",
            "--out-dir",
            str(harness.out),
            "--run-id",
            "run",
            "--yes",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=launcher_env(harness),
    )
    assert result.returncode != 0
    assert "pack_overlay.sh needs GNU" in result.stderr
    assert calls(harness, "vastai") == []


def test_create_error_destroys_the_label_instance(harness):
    env = launcher_env(harness, AA_FAKE_CREATE_ERROR="1")
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert "DESTROY-ORPHAN: 123456" in result.stdout
    log = calls(harness, "vastai")
    assert any("show instances" in line for line in log)
    # Exactly one destroy: the create-error path owns it and cleanup only checks.
    destroys = [line for line in calls(harness, "vastai") if "destroy instance" in line]
    assert destroys == ["vastai destroy instance 123456 -y"], destroys
    assert "CLEANUP: DESTROYED instance=123456" in result.stdout


def test_success_destroys_exactly_once(harness):
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout + result.stderr
    destroys = [line for line in calls(harness, "vastai") if "destroy instance" in line]
    assert destroys == ["vastai destroy instance 123456 -y"], destroys
    # One destroy, one CLEANUP line: cleanup must not repeat check_gone's line.
    said = [
        line
        for line in result.stdout.splitlines()
        if line.startswith("CLEANUP: DESTROYED")
    ]
    assert said == ["CLEANUP: DESTROYED instance=123456"], said


def test_the_deadman_starts_before_any_payload_upload(harness):
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout + result.stderr
    ssh_lines = calls(harness, "ssh")
    deadman = next(
        i for i, line in enumerate(ssh_lines) if "nohup bash /data/deadman.sh" in line
    )
    launch = next(i for i, line in enumerate(ssh_lines) if "nohup timeout" in line)
    assert deadman < launch
    assert "DEADMAN-STARTED" in result.stdout


def test_an_offer_above_the_usd_cap_is_refused_before_create(harness):
    result = run_launcher(harness, "--yes", "--max-usd", "5", env=launcher_env(harness))
    assert result.returncode != 0
    assert "COST-CAP:" in result.stdout and "REFUSED" in result.stdout
    assert "exceeds --max-usd" in result.stderr
    assert not any("create instance" in line for line in calls(harness, "vastai"))


def test_a_pack_without_overlay_list_is_refused_before_renting(harness):
    bad = harness.tmp / "bad-pack.tgz"
    bad.write_text("not a pack\n")
    subprocess.run(
        ["tar", "czf", str(bad), "-C", str(harness.tmp), "bad-pack.tgz"],
        check=True,
    )
    result = run_launcher(
        harness,
        "--yes",
        "--pack",
        str(bad),
        env=launcher_env(harness),
    )
    assert result.returncode != 0
    assert "no superinfer/align/overlay.list" in result.stderr
    assert calls(harness, "vastai") == []


def test_the_preflight_rejects_a_dataset_with_the_image_token(harness):
    # DeepSeek V4.1 400s on <|deepseek_image|> in message text; a poisoned
    # dataset must fail here, before anything is rented.
    poisoned = build_tools_pack(
        harness.tmp, name="poisoned-tools.tgz", poison="victim.jsonl"
    )
    env = launcher_env(harness, AA_TOOLS_TGZ=str(poisoned))
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert "PACK-PREFLIGHT: FAIL image-token" in result.stdout
    assert "tools/benchsuite/data/victim.jsonl" in result.stdout
    assert not any("create instance" in line for line in calls(harness, "vastai"))


def test_the_preflight_rejects_a_poisoned_task_subset(harness):
    subset = harness.tmp / "subset.json"
    subset.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "workloads": {"math": [0]},
                "note": "bad <｜deepseek_image｜>",
            }
        )
    )
    result = run_launcher(
        harness,
        "--yes",
        "--task-subset",
        str(subset),
        env=launcher_env(harness),
        full_suite=False,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "PACK-PREFLIGHT: FAIL image-token" in result.stdout
    assert str(subset) in result.stdout
    assert not any("create instance" in line for line in calls(harness, "vastai"))


def test_a_pack_from_another_commit_is_refused(harness):
    other = build_pack(harness.tmp, rev="deadbeef", name="other-pack.tgz")
    result = run_launcher(
        harness, "--yes", "--pack", str(other), env=launcher_env(harness)
    )
    assert result.returncode != 0
    assert "rebuild the pack from this commit" in result.stderr
    assert calls(harness, "vastai") == []


def test_a_tokenizer_that_does_not_match_the_manifest_is_refused(harness):
    env = launcher_env(harness)
    env.pop("AA_SKIP_TOKENIZER_CHECK")
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert "tokenizer sha256" in result.stdout + result.stderr
    assert calls(harness, "vastai") == []


def test_missing_evidence_with_status_zero_exits_nonzero(harness):
    # Neither the archive nor the raw directory exists: the fallback pull must
    # fail closed, not turn a missing evidence set into a passing session.
    import shutil

    shutil.rmtree(harness.remote / "evidence")
    result = run_launcher(
        harness, "--yes", env=launcher_env(harness, AA_FAKE_NO_EVIDENCE="1")
    )
    assert result.returncode != 0
    assert "EVIDENCE: missing" in result.stdout
    assert "evidence missing even though remote status=0" in result.stderr
    assert any("destroy instance" in line for line in calls(harness, "vastai"))


def test_an_unreachable_host_fails_after_consecutive_ssh_failures(harness):
    env = launcher_env(
        harness,
        AA_POLL_SECONDS="0",
        AA_DEADLINE_SECONDS="120",
        AA_FAKE_STATUS="hold",
        AA_FAKE_UNREACHABLE="1",
        AA_SSH_FAIL_LIMIT="3",
        AA_SSH_FAIL_LIMIT_RUNNING="3",
    )
    result = run_launcher(harness, "--yes", env=env, timeout=60)
    assert result.returncode != 0
    assert "REMOTE: unreachable after 3 consecutive ssh failures" in result.stdout
    assert "REMOTE: status=unreachable" in result.stdout
    assert any("destroy instance" in line for line in calls(harness, "vastai"))


def test_a_flaky_ssh_proxy_does_not_destroy_a_running_box(harness):
    # A $0.22/h box was torn down mid-run after five proxy failures while
    # `show instance` still said running. While the provider says running the
    # launcher tolerates more failures, and it re-resolves the endpoint.
    env = launcher_env(
        harness,
        AA_POLL_SECONDS="0",
        AA_DEADLINE_SECONDS="120",
        AA_FAKE_STATUS="hold",
        AA_FAKE_UNREACHABLE="1",
        AA_SSH_FAIL_LIMIT="3",
        AA_SSH_FAIL_LIMIT_RUNNING="9",
    )
    result = run_launcher(harness, "--yes", env=env, timeout=120)
    assert "REMOTE: ssh poll failed (3/9) provider=running" in result.stdout
    # It still ends rather than billing the whole cap.
    assert "REMOTE: unreachable after 9 consecutive ssh failures" in result.stdout
    assert any("destroy instance" in line for line in calls(harness, "vastai"))


def test_a_dead_remote_fails_fast_and_destroys(harness):
    env = launcher_env(
        harness,
        AA_POLL_SECONDS="0",
        AA_DEADLINE_SECONDS="60",
        AA_FAKE_STATUS="hold",
        AA_FAKE_REMOTE_DIES="1",
    )
    result = run_launcher(harness, "--yes", env=env, timeout=60)
    assert result.returncode != 0
    assert "REMOTE: died without STATUS" in result.stdout
    assert any("destroy instance" in line for line in calls(harness, "vastai"))


def test_the_liveness_probe_reads_the_remote_pid_file(harness):
    # pgrep -f '/data/run-remote.sh' matches the ssh command running it, so it
    # reported a dead remote as alive; the pid file plus /proc does not.
    env = launcher_env(
        harness,
        AA_POLL_SECONDS="0",
        AA_DEADLINE_SECONDS="10",
        AA_FAKE_STATUS="hold",
    )
    run_launcher(harness, "--yes", env=env, timeout=60)
    ssh_calls = calls(harness, "ssh")
    assert any("run-remote.pid" in line for line in ssh_calls)
    assert not any("pgrep" in line for line in ssh_calls)


def test_missing_tokenizer_refuses_before_renting(harness):
    env = launcher_env(harness, AA_TOKENIZER=str(harness.tmp / "missing.json"))
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert "tokenizer not found" in result.stderr
    assert calls(harness, "vastai") == []


def test_allow_unverified_replay_passes_the_flag(harness):
    result = run_launcher(
        harness, "--yes", "--allow-unverified-replay", env=launcher_env(harness)
    )
    assert result.returncode == 0, result.stdout + result.stderr
    launches = [line for line in calls(harness, "ssh") if "nohup timeout" in line]
    assert launches and "AA_ALLOW_NO_VERIFY='1'" in launches[0]
    assert (harness.out / "run/pack.sha256").is_file()


def test_a_missing_tgz_falls_back_to_the_raw_evidence_directory(harness):
    # collect can be KILLed before it writes the archive; the raw directory is
    # still worth pulling, and the scorecard can mark it NO-DATA on its own.
    env = launcher_env(harness, AA_FAKE_NO_EVIDENCE="1")
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "EVIDENCE: tgz missing; pulled raw /data/evidence" in result.stdout
    assert (harness.out / "run/evidence/suite/summary.json").exists()
    assert "SCORECARD: PASS" in result.stdout


def test_collect_writes_the_archive_before_the_slow_teardown():
    # The archive must exist before stop_serving: timeout's kill-after can land
    # while the server is shutting down, and the run should still be pullable.
    result = subprocess.run(
        ["bash", str(LAUNCHER), "--print-remote"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    body = result.stdout
    start = body.index("collect() {")
    end = body.index("\ntrap 'exit 143' TERM INT", start)
    collect = body[start:end]
    assert collect.index("tar czf /data/evidence.tgz") < collect.index(
        "\n  stop_serving\n"
    )
    assert "/data/evidence.tgz.new" in collect


def test_an_evidence_sha_mismatch_exits_nonzero(harness):
    env = launcher_env(harness, AA_FAKE_EVIDENCE_SHA_BAD="1")
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert "evidence sha256 mismatch" in result.stderr
    assert any("destroy instance" in line for line in calls(harness, "vastai"))


def test_success_records_the_pack_sha(harness):
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout + result.stderr
    sha = (harness.out / "run/pack.sha256").read_text().split()[0]
    assert len(sha) == 64 and "PACK: sha256=" + sha in result.stdout


def test_ctrl_c_during_create_destroys_the_label_instance_once(harness):
    env = launcher_env(
        harness,
        AA_FAKE_CREATE_SLEEP="30",
        AA_FAKE_STATUS="hold",
        AA_DEADLINE_SECONDS="120",
    )
    process = spawn_launcher(harness, "--yes", env=env)
    try:
        assert wait_for(lambda: (harness.remote / "instance").exists())
        out, _ = interrupt(process)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
    assert "CLEANUP: DESTROYED instance=123456" in out
    assert destroy_ids(harness) == ["123456"]


def test_ctrl_c_while_waiting_for_ssh_destroys_once(harness):
    env = launcher_env(
        harness,
        AA_FAKE_SSH_REFUSED="1",
        AA_SSH_READY_RETRIES="1000",
        AA_SSH_READY_WAIT="1",
        AA_DEADLINE_SECONDS="120",
    )
    process = spawn_launcher(harness, "--yes", env=env)
    try:
        assert wait_for(lambda: any(" true" in line for line in calls(harness, "ssh")))
        time.sleep(0.3)
        out, _ = interrupt(process)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
    assert "CLEANUP: DESTROYED instance=123456" in out
    assert destroy_ids(harness) == ["123456"]


def test_ctrl_c_during_upload_leaves_the_deadman_running(harness):
    env = launcher_env(
        harness,
        AA_FAKE_SCP_SLEEP="30",
        AA_FAKE_STATUS="hold",
        AA_DEADLINE_SECONDS="120",
    )
    process = spawn_launcher(harness, "--yes", env=env)
    try:
        assert wait_for(
            lambda: any("deadman.sh" in line for line in calls(harness, "ssh"))
        )
        time.sleep(0.3)
        out, _ = interrupt(process)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
    assert "CLEANUP: DESTROYED instance=123456" in out
    assert destroy_ids(harness) == ["123456"]


def test_a_killed_launcher_leaves_the_deadman_watching(harness):
    env = launcher_env(
        harness,
        AA_FAKE_SCP_SLEEP="30",
        AA_FAKE_STATUS="hold",
        AA_DEADLINE_SECONDS="120",
    )
    process = spawn_launcher(harness, "--yes", env=env)
    try:
        assert wait_for(
            lambda: any("deadman.sh" in line for line in calls(harness, "ssh"))
        )
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=30)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
    # No local cleanup can run after SIGKILL; the on-box deadman was the only
    # protection started, and it was started before any payload upload.
    assert (harness.remote / "instance").exists()
    assert not (harness.remote / "destroy.log").exists()


def test_a_reentrant_cleanup_destroys_only_once(harness):
    env = launcher_env(
        harness,
        AA_POLL_SECONDS="1",
        AA_DEADLINE_SECONDS="120",
        AA_FAKE_STATUS="hold",
        AA_FAKE_DESTROY_SLEEP="2",
    )
    process = spawn_launcher(harness, "--yes", env=env)
    try:
        assert wait_for(
            lambda: any("nohup timeout" in line for line in calls(harness, "ssh"))
        )
        time.sleep(0.3)
        os.killpg(process.pid, signal.SIGINT)
        time.sleep(0.3)
        os.killpg(process.pid, signal.SIGINT)
        out, _ = process.communicate(timeout=90)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
    assert "CLEANUP: DESTROYED" in out
    assert destroy_ids(harness) == ["123456"]


def test_the_direct_public_ip_is_preferred_over_ssh_url(harness):
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SSH: root@127.0.0.1:2222 (show instance)" in result.stdout
    assert not any("ssh-url" in line for line in calls(harness, "vastai"))


def test_ssh_url_is_the_fallback_without_a_public_ip(harness):
    result = run_launcher(
        harness, "--yes", env=launcher_env(harness, AA_FAKE_NO_PUBLIC_IP="1")
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SSH: root@127.0.0.1:2222 (ssh-url fallback)" in result.stdout


def test_an_instance_reported_exited_is_a_bad_host(harness):
    result = run_launcher(
        harness, "--yes", env=launcher_env(harness, AA_FAKE_EXITED="1")
    )
    assert result.returncode == 6
    assert "BAD-HOST: instance=123456 actual=exited intended=stopped" in result.stdout
    assert (harness.out / "run/vastai-logs.txt").is_file()
    assert destroy_ids(harness) == ["123456"]
    bad = (harness.out / "bad-hosts.txt").read_text().split()
    assert bad == ["7"]


def test_the_excluded_machine_is_not_offered_again(harness):
    result = run_launcher(
        harness, "--yes", env=launcher_env(harness, AA_FAKE_EXITED="1")
    )
    assert result.returncode == 6
    creates = [line for line in calls(harness, "vastai") if "create instance" in line]
    assert len(creates) == 1
    retry = run_launcher(
        harness,
        "--yes",
        "--run-id",
        "retry",
        env=launcher_env(harness),
    )
    assert retry.returncode != 0
    assert "no 4x H200 SXM offer" in retry.stderr
    assert (
        len([line for line in calls(harness, "vastai") if "create instance" in line])
        == 1
    )


def test_ssh_refused_after_running_exits_six_with_logs(harness):
    env = launcher_env(
        harness,
        AA_FAKE_SSH_REFUSED="1",
        AA_SSH_READY_RETRIES="2",
        AA_SSH_READY_WAIT="0",
    )
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode == 6
    assert "BAD-HOST:" in result.stdout
    assert (harness.out / "run/vastai-logs.txt").read_text().strip()
    assert destroy_ids(harness) == ["123456"]


def test_create_json_never_contains_the_instance_api_key(harness):
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout + result.stderr
    create = (harness.out / "run/create.json").read_text()
    assert "instance_api_key" not in create
    assert "SUPERSECRET" not in create
    assert "SUPERSECRET" not in result.stdout + result.stderr
    assert "CREATE: instance_api_key redacted" in result.stdout


def test_the_scorecard_runs_locally_after_destroy(harness):
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SCORECARD: PASS fixture" in result.stdout
    assert "SCORECARD: PASS out=" in result.stdout
    scorecard = harness.out / "run/evidence/scorecard"
    assert (scorecard / "scorecard.json").is_file()
    assert (scorecard / "scorecard.md").is_file()
    assert (harness.out / "run/scorecard.log").is_file()
    destroys = [line for line in calls(harness, "vastai") if "destroy instance" in line]
    assert destroys == ["vastai destroy instance 123456 -y"], destroys


def test_a_failing_scorecard_fails_the_session_after_destroy(harness):
    env = launcher_env(
        harness,
        AA_SCORECARD_PY=str(harness.bin / "aa_scorecard_fail.py"),
    )
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert "SCORECARD: FAIL fixture" in result.stdout
    assert "primary scorecard failed" in result.stderr
    assert destroy_ids(harness) == ["123456"]


def test_a_no_data_scorecard_is_not_reported_as_pass(harness):
    env = launcher_env(
        harness,
        AA_SCORECARD_PY=str(harness.bin / "aa_scorecard_no_data.py"),
    )
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert "SCORECARD: PASS" not in result.stdout
    assert "SCORECARD: NO-DATA out=" in result.stdout
    assert destroy_ids(harness) == ["123456"]


def test_a_missing_scorecard_tool_is_reported_and_fails(harness):
    env = launcher_env(harness, AA_SCORECARD_PY=str(harness.tmp / "no-scorer.py"))
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert "SCORECARD: NOT-RUN reason=missing" in result.stdout
    assert "primary scorecard failed or its tool is missing" in result.stderr


def test_the_replay_runs_at_both_concurrencies(harness):
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout + result.stderr
    launches = [line for line in calls(harness, "ssh") if "nohup timeout" in line]
    assert launches and "AA_REPLAY_CONCURRENCIES='1,10'" in launches[0]


def test_an_invalid_replay_concurrency_list_is_refused_before_renting(harness):
    result = run_launcher(
        harness,
        "--yes",
        "--replay-concurrency",
        "1,ten",
        env=launcher_env(harness),
    )
    assert result.returncode != 0
    assert "comma-separated list" in result.stderr
    assert calls(harness, "vastai") == []


def test_a_missing_task_subset_is_refused_before_renting(harness):
    result = run_launcher(
        harness,
        "--yes",
        "--task-subset",
        str(harness.tmp / "no-subset.json"),
        env=launcher_env(harness),
        full_suite=False,
    )
    assert result.returncode != 0
    assert "no such task subset" in result.stderr
    assert calls(harness, "vastai") == []


def test_a_task_subset_is_uploaded_and_passed_to_the_suite(harness):
    subset = harness.tmp / "subset.json"
    subset.write_text('{"schema_version": 1, "workloads": {"math": [0]}}\n')
    result = run_launcher(
        harness,
        "--yes",
        "--task-subset",
        str(subset),
        env=launcher_env(harness),
        full_suite=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    launches = [line for line in calls(harness, "ssh") if "nohup timeout" in line]
    assert launches and "AA_TASK_SUBSET='/data/task-subset.json'" in launches[0]
    uploads = [line for line in calls(harness, "scp") if "task-subset" in line]
    assert uploads


def test_full_suite_opts_out_of_the_default_subset(harness):
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout + result.stderr
    launches = [line for line in calls(harness, "ssh") if "nohup timeout" in line]
    assert launches and "AA_TASK_SUBSET=''" in launches[0]


def test_full_suite_and_task_subset_together_are_refused(harness):
    subset = harness.tmp / "subset.json"
    subset.write_text('{"schema_version": 1, "workloads": {"math": [0]}}\n')
    result = run_launcher(
        harness,
        "--yes",
        "--task-subset",
        str(subset),
        env=launcher_env(harness),
    )
    assert result.returncode != 0
    assert "mutually exclusive" in result.stderr
    assert calls(harness, "vastai") == []


DEFAULT_SUBSET = REPO / "tools/benchsuite/data/task-subset-aa-session.json"


@pytest.mark.skipif(DEFAULT_SUBSET.exists(), reason="the default subset is committed")
def test_the_default_subset_must_be_in_the_pack_before_renting(harness):
    result = run_launcher(harness, "--yes", env=launcher_env(harness), full_suite=False)
    assert result.returncode != 0
    assert "default task subset" in result.stdout + result.stderr
    assert "--full-suite" in result.stdout + result.stderr
    assert calls(harness, "vastai") == []


@pytest.mark.skipif(
    not DEFAULT_SUBSET.exists(), reason="the default subset is not committed yet"
)
def test_the_default_subset_is_passed_by_default(harness):
    result = run_launcher(harness, "--yes", env=launcher_env(harness), full_suite=False)
    assert result.returncode == 0, result.stdout + result.stderr
    launches = [line for line in calls(harness, "ssh") if "nohup timeout" in line]
    assert launches
    assert (
        "AA_TASK_SUBSET='tools/benchsuite/data/task-subset-aa-session.json'"
        in (launches[0])
    )


def test_the_vendored_encoder_is_the_manifest_encoder():
    # node_check rejects vllm/ files the overlay does not list, so tools.tgz
    # ships the replay encoder at tools/benchsuite/vendor/; it must stay
    # byte-identical to the canonical file and to the trace manifest's pin.
    import json

    vendor = (REPO / "tools/benchsuite/vendor/deepseek_v41_encoding.py").read_bytes()
    canonical = (REPO / "vllm/tokenizers/deepseek_v41_encoding.py").read_bytes()
    manifest = json.loads(
        (REPO / "tools/benchsuite/data/agentic-traces.manifest.json").read_text()
    )
    assert vendor == canonical
    assert hashlib.sha256(vendor).hexdigest() == manifest["inputs"]["encoder"]["sha256"]


# ---------------------------------------------------------------- final review fixes


def test_a_failed_create_with_a_known_id_is_always_destroyed(harness):
    # success:false can still have created a billing instance, and the label
    # listing can lag. The response id must be destroyed even when the listing
    # does not show it, and cleanup must not treat the empty listing as proof.
    env = launcher_env(
        harness,
        AA_FAKE_CREATE_OUT='{"success": false, "new_contract": 123456}',
        AA_FAKE_HIDE_N="1",
        AA_LABEL_WAIT="0",
    )
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert "DESTROY-ORPHAN: 123456" in result.stdout
    assert destroy_ids(harness) == ["123456"]
    assert "CLEANUP: DESTROYED instance=123456" in result.stdout
    assert "CLEANUP: LEAKED" not in result.stdout + result.stderr


def test_a_lost_create_response_retries_the_label_lookup(harness):
    # No id in the response; the first listing lags. A retry with backoff must
    # find and destroy the instance instead of leaking it.
    env = launcher_env(
        harness,
        AA_FAKE_CREATE_OUT="Error: timeout",
        AA_FAKE_CREATE_RC="1",
        AA_FAKE_HIDE_N="1",
        AA_LABEL_WAIT="0",
    )
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert destroy_ids(harness) == ["123456"]
    assert "CLEANUP: DESTROYED instance=123456" in result.stdout


def test_a_lost_create_that_never_shows_starts_a_late_reaper(harness):
    # No id in the response and the listing hides the instance for the whole
    # local search. The launcher must not claim "no instance": it leaves a
    # reaper polling the label and says the cleanup is unconfirmed.
    env = launcher_env(
        harness,
        AA_FAKE_CREATE_OUT="Error: timeout",
        AA_FAKE_CREATE_RC="1",
        AA_FAKE_HIDE_N="99",
        AA_LABEL_WAIT="0",
        AA_LABEL_TOTAL_S="1",
        AA_REAPER_TRIES="1",
        AA_REAPER_WAIT="0",
    )
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "CLEANUP: UNCONFIRMED (late reaper pid " in result.stdout
    assert "NO-INSTANCE" not in result.stdout + result.stderr
    assert destroy_ids(harness) == []
    reaper = harness.out / "run" / "late-reaper.sh"
    assert reaper.exists()
    text = reaper.read_text()
    assert "show instances" in text and "destroy instance" in text


def test_the_late_reaper_retries_a_failed_destroy_and_confirms(harness):
    # The instance appears only after the local search; the first destroy
    # fails. The reaper must retry, confirm via the listing, and only report
    # DESTROYED when the label is gone.
    env = launcher_env(
        harness,
        AA_FAKE_CREATE_OUT="Error: timeout",
        AA_FAKE_CREATE_RC="1",
        AA_FAKE_HIDE_N="3",
        AA_LABEL_WAIT="0",
        AA_LABEL_TOTAL_S="0",
        AA_REAPER_TRIES="40",
        AA_REAPER_WAIT="0.1",
        AA_FAKE_DESTROY_FAIL_N="1",
    )
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode == 1
    assert "CLEANUP: UNCONFIRMED" in result.stdout
    log_path = harness.out / "run/late-reaper.log"
    assert wait_for(
        lambda: log_path.exists() and "DESTROYED" in log_path.read_text(), 30
    ), log_path.read_text() if log_path.exists() else "no reaper log"
    text = log_path.read_text()
    assert text.count("destroy instance=123456") >= 2
    assert "destroy command failed instance=123456" in text
    assert wait_for(lambda: not (harness.remote / "instance").exists(), 10)
    assert destroy_ids(harness) == ["123456", "123456"]


def test_ctrl_c_during_create_with_a_lagging_listing_starts_the_reaper(harness):
    # Interrupt while `vastai create` is in flight and the label listing hides
    # the instance. Cleanup must not say NO-INSTANCE; it leaves the reaper.
    env = launcher_env(
        harness,
        AA_FAKE_CREATE_SLEEP="30",
        AA_FAKE_HIDE_N="99",
        AA_LABEL_WAIT="0",
        AA_REAPER_TRIES="5",
        AA_REAPER_WAIT="0.1",
        AA_DEADLINE_SECONDS="120",
    )
    process = spawn_launcher(harness, "--yes", env=env)
    try:
        assert wait_for(lambda: (harness.remote / "instance").exists())
        out, rc = interrupt(process)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
    assert rc == 130, rc
    assert "CLEANUP: UNCONFIRMED (late reaper pid " in out
    assert "CLEANUP: NO-INSTANCE" not in out
    log_path = harness.out / "run/late-reaper.log"
    assert wait_for(
        lambda: log_path.exists() and "done without finding" in log_path.read_text(), 20
    )


def test_a_known_create_id_is_destroyed_once_when_the_label_also_lists_it(harness):
    # The response id and the label listing name the same instance; the
    # normalised id set must destroy it once, not twice.
    env = launcher_env(
        harness,
        AA_FAKE_CREATE_OUT='{"success": false, "new_contract": 123456}',
        AA_LABEL_WAIT="0",
    )
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert destroy_ids(harness) == ["123456"]
    assert "CLEANUP: DESTROYED instance=123456" in result.stdout


def test_a_destroy_with_a_lagging_listing_is_not_issued_twice(harness):
    # The destroy is accepted but the listing shows the instance for two more
    # reads. The launcher must verify with retries, not send a second destroy.
    env = launcher_env(
        harness,
        AA_FAKE_CREATE_OUT='{"success": false, "new_contract": 123456}',
        AA_FAKE_DESTROY_LAG_N="2",
        AA_LABEL_WAIT="0",
    )
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert destroy_ids(harness) == ["123456"]
    assert "CLEANUP: DESTROYED instance=123456" in result.stdout
    assert "CLEANUP: LEAKED" not in result.stdout + result.stderr


def test_a_window_too_small_for_evidence_and_a_useful_run_is_refused(harness):
    # 20 minutes total cannot hold a 20-minute evidence margin plus a useful
    # run: refuse after the ssh check, before uploading, and destroy.
    env = launcher_env(harness, AA_EVIDENCE_MARGIN_S="1200", AA_MIN_USEFUL_S="600")
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert "LAUNCH: REFUSED" in result.stdout + result.stderr
    assert not any("nohup" in line for line in calls(harness, "ssh"))
    assert destroy_ids(harness) == ["123456"]


def test_a_wedged_scp_upload_is_bounded_and_fails_closed(harness):
    env = launcher_env(harness, AA_SCP_TIMEOUT="1", AA_FAKE_SCP_SLEEP="30")
    started = time.time()
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert time.time() - started < 25
    assert destroy_ids(harness) == ["123456"]


def test_the_deadman_is_started_with_the_instance_id(harness):
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout + result.stderr
    deadman = next(
        line for line in calls(harness, "ssh") if "nohup bash /data/deadman.sh" in line
    )
    assert "'123456'" in deadman, deadman


def test_scp_uses_server_alive_intervals(harness):
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout + result.stderr
    argv = calls(harness, "scp-argv")
    assert argv and all("ServerAliveInterval=30" in line for line in argv)


def test_the_offer_query_uses_an_underscore_for_the_gpu_name(harness):
    # vastai's query parser splits on spaces; `gpu_name=H200 SXM` raises
    # "Unknown operator" and searches nothing.
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout + result.stderr
    search = next(line for line in calls(harness, "vastai") if "search offers" in line)
    assert "gpu_name=H200 num_gpus=4" in search
    assert "H200_SXM" not in search


def _filter_script(tmp_path):
    result = subprocess.run(
        ["bash", str(LAUNCHER), "--dry-run"], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    body = result.stdout.split("FILTER-SCRIPT-BEGIN\n", 1)[1].split(
        "\nFILTER-SCRIPT-END", 1
    )[0]
    script = tmp_path / "filter.py"
    script.write_text(body)
    return script


def test_the_offer_filter_accepts_the_real_h200_shape(tmp_path):
    # Captured live shape: the SXM part is gpu_name "H200", the NVL part is
    # "H200 NVL", and driver_version is a dotted string.
    offers = [
        {
            "id": 1,
            "num_gpus": 4,
            "gpu_name": "H200",
            "driver_version": "550.54.14",
            "compute_cap": 900,
            "geolocation": "US",
            "rentable": True,
            "inet_down": 6000,
            "disk_space": 2000,
            "dph_total": 21.0,
            "machine_id": 11,
        },
        {
            "id": 2,
            "num_gpus": 4,
            "gpu_name": "H200 NVL",
            "driver_version": "580.65.06",
            "compute_cap": 900,
            "geolocation": "US",
            "rentable": True,
            "inet_down": 6000,
            "disk_space": 2000,
            "dph_total": 18.0,
            "machine_id": 12,
        },
        {
            "id": 3,
            "num_gpus": 4,
            "gpu_name": "H200",
            "driver_version": "580.65.06",
            "compute_cap": 900,
            "geolocation": "US",
            "rentable": True,
            "disk_space": 1500,
            "dph_total": 29.07,
            "machine_id": 13,
        },
        {
            "id": 4,
            "num_gpus": 8,
            "gpu_name": "H200",
            "driver_version": "580.65.06",
            "compute_cap": 900,
            "geolocation": "US",
            "rentable": True,
            "disk_space": 4000,
            "dph_total": 40.0,
            "machine_id": 14,
        },
    ]
    path = tmp_path / "offers.json"
    path.write_text(json.dumps(offers))
    script = _filter_script(tmp_path)
    result = subprocess.run(
        [sys.executable, str(script), str(path), "700"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    # id 1 fails driver 550, id 2 is NVL, id 4 has 8 GPUs; id 3 is the only match.
    assert result.stdout.split("|")[0] == "3"


def test_the_offer_filter_excludes_china_by_country_code(tmp_path):
    # Real Vast geolocations are "Region, CC" (for example "Guangdong, CN").
    # Comparing the whole string to "CN" would rent the cheaper Chinese host.
    base = {
        "num_gpus": 4,
        "gpu_name": "H200",
        "driver_version": "580.65.06",
        "compute_cap": 900,
        "rentable": True,
        "disk_space": 2000,
        "machine_id": 11,
    }
    offers = [
        {**base, "id": 1, "geolocation": "Guangdong, CN", "dph_total": 18.0},
        {**base, "id": 2, "geolocation": "US", "dph_total": 29.07},
        {**base, "id": 3, "geolocation": "California, US", "dph_total": 30.0},
    ]
    path = tmp_path / "offers.json"
    path.write_text(json.dumps(offers))
    script = _filter_script(tmp_path)
    result = subprocess.run(
        [sys.executable, str(script), str(path), "700"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split("|")[0] == "2"
    only_cn = [offers[0]]
    path.write_text(json.dumps(only_cn))
    result = subprocess.run(
        [sys.executable, str(script), str(path), "700"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 1


def test_the_offer_filter_compares_the_dotted_driver_string(tmp_path):
    offers = [
        {
            "id": 1,
            "num_gpus": 4,
            "gpu_name": "H200",
            "driver_version": "550.54.14",
            "compute_cap": 900,
            "geolocation": "US",
            "rentable": True,
            "inet_down": 6000,
            "disk_space": 2000,
            "dph_total": 21.0,
            "machine_id": 11,
        }
    ]
    path = tmp_path / "offers.json"
    path.write_text(json.dumps(offers))
    script = _filter_script(tmp_path)
    result = subprocess.run(
        [sys.executable, str(script), str(path), "700"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 1


def _offers(harness, **overrides):
    row = {
        "id": 111,
        "num_gpus": 4,
        "gpu_name": "H200",
        "driver_version": "580.65.06",
        "compute_cap": 90,
        "geolocation": "US",
        "rentable": True,
        "inet_down": 6000,
        "disk_space": 2000,
        "dph_total": 29.39,
        "machine_id": 7,
    }
    row.update(overrides)
    row = {key: value for key, value in row.items() if value is not None}
    path = harness.tmp / "offers.json"
    path.write_text(json.dumps([row]))
    return str(path)


def test_a_zero_dph_offer_is_refused_before_create(harness):
    env = launcher_env(harness, AA_FAKE_OFFERS=_offers(harness, dph_total=0))
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert not [line for line in calls(harness, "vastai") if "create instance" in line]


def test_an_offer_without_dph_is_refused_before_create(harness):
    env = launcher_env(harness, AA_FAKE_OFFERS=_offers(harness, dph_total=None))
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode != 0
    assert not [line for line in calls(harness, "vastai") if "create instance" in line]


def test_the_actual_dph_is_rechecked_after_rent_and_over_cap_fails(harness):
    # The search quote said 29.39/h (under the 10 USD cap for 20m); the rented
    # instance reports 39.39/h, which is over it. The launcher must destroy.
    env = launcher_env(harness, AA_FAKE_ACTUAL_DPH="39.39")
    result = run_launcher(harness, "--yes", "--max-usd", "10", env=env)
    assert result.returncode != 0
    assert "actual-dph-over-cap" in result.stdout
    assert destroy_ids(harness) == ["123456"]
    assert "CLEANUP: DESTROYED instance=123456" in result.stdout


def test_the_watchdog_runs_under_nohup(harness):
    text = LAUNCHER.read_text()
    assert "nohup bash -c" in text
    assert "WATCHDOG: destroy instance" in text


def test_the_remote_timeout_ends_before_the_deadman(harness):
    # Both clocks are durations. The remote's run ends EVIDENCE_MARGIN_S before
    # the deadman fires, so evidence.tgz is written and pulled while the box is
    # still up; a skewed box clock cannot move either boundary.
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout + result.stderr
    launch = next(line for line in calls(harness, "ssh") if "nohup timeout" in line)
    # collect gets 360s after TERM: 60s was not enough for stop_serving plus
    # the archive on a slow box.
    assert "nohup timeout -k 360 " in launch, launch
    run_seconds = int(launch.split("AA_RUN_SECONDS='")[1].split("'")[0])
    assert f"timeout -k 360 {run_seconds}s " in launch, launch
    deadman = next(
        line for line in calls(harness, "ssh") if "nohup bash /data/deadman.sh" in line
    )
    delay = int(deadman.split("/data/deadman.sh '")[1].split("'")[0])
    # The deadman is not handed an absolute epoch.
    assert delay < 420 * 60 + 5, deadman
    assert run_seconds + 480 <= delay + 5, (run_seconds, delay)
    assert run_seconds > 0


def test_the_replay_reserve_covers_both_arms():
    result = subprocess.run(
        ["bash", str(LAUNCHER), "--print-remote"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert (
        "REPLAY_RESERVE_MIN=${AA_REPLAY_RESERVE_MIN:-$((REPLAY_DEADLINE_MIN * 2))}"
        in (result.stdout.replace("\\$", "$"))
    )


RUNCRATE = r"""#!/usr/bin/env bash
R=${AA_FAKE_REMOTE:?}
echo "runcrate $*" >> "$R/runcrate.log"
case "$1 $2" in
  "instances types")
    echo '[{"id": "t-sxm", "gpu_type": "H200", "gpu_count": 4,
      "storage_gb": 2000, "region": "za/jnb/1", "deployment_type": "container",
      "hourly_rate": 21.0},
     {"id": "t-nvl", "gpu_type": "H200_nvl", "gpu_count": 4,
      "storage_gb": 2000, "region": "za/jnb/1", "deployment_type": "container",
      "hourly_rate": 15.0},
     {"id": "t-far", "gpu_type": "H200", "gpu_count": 4,
      "storage_gb": 2000, "region": "us/jxn/1", "deployment_type": "container",
      "hourly_rate": 18.0}]'
    ;;
  "billing balance") echo '{"creditsBalance": 123.82}' ;;
  "instances create")
    name=""
    prev=""
    for arg in "$@"; do
      [ "$prev" = "--name" ] && name=$arg
      prev=$arg
    done
    echo "$name" > "$R/rc_instance"
    # Runcrate's auto-stop: create time + --max-runtime, shifted for tests.
    minutes=$(printf '%s\n' "$*" | sed -n 's/.*--max-runtime \([0-9]*\)m.*/\1/p')
    python3 -c 'import datetime as d, sys, time
t = time.time() + int(sys.argv[1]) * 60 + int(sys.argv[2])
print(d.datetime.fromtimestamp(t, d.timezone.utc).isoformat().replace("+00:00", "Z"))' \
      "$minutes" "${AA_FAKE_RC_AUTO_STOP_SHIFT_S:-0}" > "$R/rc_auto_stop"
    [ "${AA_FAKE_RC_NO_AUTO_STOP:-0}" = 1 ] && echo null > "$R/rc_auto_stop"
    echo "{\"id\": \"rc-1\", \"name\": \"$name\", \"status\": \"deploying\"}"
    ;;
  "instances info")
    [ -f "$R/rc_instance" ] || exit 1
    printf '{"id": "rc-1", "name": "%s", "status": "running", "ip": "127.0.0.1", ' \
      "$(cat "$R/rc_instance")"
    stop=$(cat "$R/rc_auto_stop")
    [ "$stop" = null ] || stop="\"$stop\""
    printf '"cost_per_hour": 21.0, "gpu_type": "H200", "gpu_count": 4, '
    echo "\"auto_stop_at\": $stop}"
    ;;
  "ps --json")
    [ "${AA_FAKE_RC_PS_FAIL:-0}" = 1 ] && exit 1
    if [ -f "$R/rc_instance" ]; then
      printf '[{"id": "rc-1", "name": "%s", "status": "running"}]\n' \
        "$(cat "$R/rc_instance")"
    else
      echo '[]'
    fi
    ;;
  "instances delete")
    echo "$3" >> "$R/destroy.log"
    rm -f "$R/rc_instance"
    ;;
  "ssh rc-1")
    cmd="${!#}"
    # The API's transient "not found" for a running instance, once.
    if [ "${AA_FAKE_RC_FLAKY_SSH:-0}" = 1 ] && [ ! -f "$R/rc_flaked" ] &&
      [[ "$cmd" == *"mkdir -p /data/repo"* ]]; then
      touch "$R/rc_flaked"
      echo 'Error: instance "rc-1" not found' >&2
      printf 'Usage:\n  runcrate ssh <instance-name-or-id> [-- command] [flags]\n' >&2
      exit 1
    fi
    case "$cmd" in
      *runcrate-preflight.sh*)
        if [ "${AA_FAKE_PREFLIGHT_FAIL:-0}" = 1 ]; then
          echo "RUNCRATE-PREFLIGHT: FAIL gpu"
          exit 1
        fi
        echo "RUNCRATE-PREFLIGHT: PASS"
        exit 0
        ;;
    esac
    # Like the real CLI: ssh/scp come from PATH, where the shims sit first.
    exec ssh root@127.0.0.1 "$cmd"
    ;;
  cp\ *)
    shift
    args=()
    for a in "$@"; do
      case "$a" in
        rc-1:*) args+=("root@127.0.0.1:${a#rc-1:}") ;;
        *) args+=("$a") ;;
      esac
    done
    exec scp "${args[@]}"
    ;;
  *) echo "fake runcrate: unexpected $*" >&2; exit 2 ;;
esac
"""


def runcrate_env(h: SimpleNamespace, **extra: str) -> dict[str, str]:
    _write(h.bin / "runcrate", RUNCRATE)
    return launcher_env(
        h,
        AA_RC_BIN=str(h.bin / "runcrate"),
        AA_FAKE_BIN=str(h.bin),
        **extra,
    )


def test_runcrate_rents_with_a_server_side_cap_preflights_and_deletes(harness):
    result = run_launcher(
        harness, "--provider", "runcrate", "--yes", env=runcrate_env(harness)
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    rc = calls(harness, "runcrate")
    creates = [c for c in rc if c.startswith("runcrate instances create")]
    # The cheaper NVL and the out-of-region SXM are never picked.
    assert creates == [
        "runcrate instances create --name run --type-id t-sxm --gpu-count 4 "
        "--max-runtime 20m --json"
    ], rc
    assert any("runcrate-preflight.sh" in c for c in rc), rc
    assert "RUNCRATE-PREFLIGHT: PASS" in out
    # Runcrate's auto-stop stands in for the Vast deadman the remote requires.
    ssh = calls(harness, "ssh")
    assert any("DEADMAN: ARMED provider=runcrate" in c for c in ssh), ssh
    assert not any("deadman.sh" in c for c in ssh), ssh
    assert calls(harness, "destroy") == ["rc-1"]
    assert not (harness.remote / "rc_instance").exists()
    assert "CLEANUP: DESTROYED" in out


@pytest.mark.parametrize(
    "fault",
    [{"AA_FAKE_RC_NO_AUTO_STOP": "1"}, {"AA_FAKE_RC_AUTO_STOP_SHIFT_S": "-600"}],
    ids=["missing", "before-the-hard-deadline"],
)
def test_runcrate_without_a_usable_auto_stop_is_deleted_before_launch(harness, fault):
    result = run_launcher(
        harness, "--provider", "runcrate", "--yes", env=runcrate_env(harness, **fault)
    )
    out = result.stdout + result.stderr
    assert result.returncode != 0, out
    assert "STEP: runcrate_autostop FAIL" in out
    assert calls(harness, "destroy") == ["rc-1"]
    assert not any("nohup timeout" in c for c in calls(harness, "ssh"))


def test_runcrate_preflight_failure_deletes_and_marks_the_host_bad(harness):
    result = run_launcher(
        harness,
        "--provider",
        "runcrate",
        "--yes",
        env=runcrate_env(harness, AA_FAKE_PREFLIGHT_FAIL="1"),
    )
    out = result.stdout + result.stderr
    assert result.returncode != 0, out
    assert "STEP: runcrate_preflight FAIL" in out
    # A command that ran on the node and failed is not retried.
    rc = calls(harness, "runcrate")
    assert len([c for c in rc if "runcrate-preflight.sh '" in c]) == 1, rc
    assert calls(harness, "destroy") == ["rc-1"]
    assert not any("nohup timeout" in c for c in calls(harness, "ssh"))


def test_runcrate_cli_failure_before_connecting_is_retried(harness):
    result = run_launcher(
        harness,
        "--provider",
        "runcrate",
        "--yes",
        env=runcrate_env(harness, AA_FAKE_RC_FLAKY_SSH="1"),
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert "CLI failed before connecting (attempt 1); retrying" in out
    assert calls(harness, "destroy") == ["rc-1"]


def test_runcrate_failed_listing_is_not_read_as_gone(harness, tmp_path):
    shim = REPO / "scripts/providers/runcrate/vastai"
    env = runcrate_env(
        harness, AA_RC_STATE=str(tmp_path / "rc"), AA_FAKE_RC_PS_FAIL="1"
    )
    result = subprocess.run(
        ["bash", str(shim), "show", "instances", "--raw"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert result.returncode != 0
    assert result.stdout == ""


def test_minimal_preset_prints_the_aa_minimum_settings(harness):
    env = runcrate_env(harness)
    result = subprocess.run(
        ["bash", str(LAUNCHER), "--provider", "runcrate", "--minimal", "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert (
        "SETTINGS: provider=runcrate minimal=1 sweep_output_len=4000 "
        "sweep_headline_only=1 sweep_max_error_rate=0"
    ) in out
    assert "natural_replay=c0" in out
    assert "suite_subset=task-subset-aa-sxm-small.json" in out
    assert "hard cap 180m" in out


def test_a_stage_run_skips_the_scorecard_and_records_itself(harness):
    result = run_launcher(harness, "--stage", "setup", "--yes")
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    launch = [c for c in calls(harness, "ssh") if "nohup timeout" in c]
    assert launch and "AA_STAGE='setup'" in launch[0], launch
    assert "SCORECARD: SKIPPED stage=setup" in out
    assert "STAGE-DONE: stage=setup" in out
    ledger = (harness.out / "aa-stages.tsv").read_text().splitlines()
    assert [line.split("\t")[:3] for line in ledger] == [["setup", "PASS", "run"]]
    assert calls(harness, "destroy") == ["123456"]


def test_a_passed_stage_is_not_rented_again(harness):
    (harness.out / "aa-stages.tsv").write_text(
        "sweep\tPASS\tearlier-run\tabc\t2026-11-12T00:00:00Z\n"
    )
    result = run_launcher(harness, "--stage", "sweep", "--yes")
    out = result.stdout + result.stderr
    assert result.returncode != 0, out
    assert "stage sweep already passed (earlier-run)" in out
    assert not any("create instance" in c for c in calls(harness, "vastai"))
    # A different stage still runs.
    result = run_launcher(harness, "--stage", "setup", "--yes")
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_failed_stage_is_not_recorded(harness):
    result = run_launcher(
        harness,
        "--stage",
        "setup",
        "--yes",
        env=launcher_env(harness, AA_FAKE_STATUS="1"),
    )
    assert result.returncode != 0
    assert not (harness.out / "aa-stages.tsv").exists()


def test_ssh_waits_for_the_port_mapping_instead_of_guessing_22(harness):
    env = launcher_env(harness, AA_FAKE_PORTS_LATE_N="3", AA_FAKE_NO_SSH_URL="1")
    result = run_launcher(harness, "--yes", env=env)
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    ssh_lines = [line for line in out.splitlines() if line.startswith("SSH")]
    assert "SSH: root@127.0.0.1:2222 (show instance)" in ssh_lines, ssh_lines
    argv = calls(harness, "ssh-argv")
    assert argv and not any(" -p 22 " in f" {a} " for a in argv), argv
    assert "BAD-HOST: " not in out


def test_a_cheap_setup_host_rents_one_small_gpu(harness):
    offers = harness.tmp / "offers.json"
    offers.write_text(
        json.dumps(
            [
                {
                    "id": 111,
                    "num_gpus": 4,
                    "gpu_name": "H200",
                    "driver_version": "580.65.06",
                    "compute_cap": 90,
                    "geolocation": "US",
                    "rentable": True,
                    "inet_down": 6000,
                    "disk_space": 2000,
                    "dph_total": 29.39,
                    "machine_id": 7,
                },
                {
                    "id": 333,
                    "num_gpus": 1,
                    "gpu_name": "RTX 3060",
                    "driver_version": "580.178.04",
                    "compute_cap": 86,
                    "geolocation": "Ontario, CA",
                    "rentable": True,
                    "inet_down": 6000,
                    "disk_space": 200,
                    "dph_total": 0.075,
                    "machine_id": 9,
                },
            ]
        )
    )
    env = launcher_env(harness, AA_FAKE_OFFERS=str(offers))
    result = run_launcher(
        harness, "--stage", "setup", "--setup-host", "cheap", "--yes", env=env
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert "OFFER: id=333" in out
    search = [c for c in calls(harness, "vastai") if "search offers" in c]
    assert search and "num_gpus=1" in search[0], search
    create = [c for c in calls(harness, "vastai") if "create instance" in c]
    assert create and "create instance 333" in create[0] and "--disk 80" in create[0]


def test_create_fixes_root_ssh_permissions_at_container_start(harness):
    # Vast hosts that leave /root/.ssh with modes sshd rejects refuse every key.
    result = run_launcher(harness, "--yes")
    assert result.returncode == 0, result.stdout + result.stderr
    create = [c for c in calls(harness, "vastai") if "create instance" in c]
    assert create and "--onstart-cmd" in create[0], create
    assert "chmod 600 /root/.ssh/authorized_keys" in create[0]


def _onstart(*args):
    result = subprocess.run(
        ["bash", str(LAUNCHER), "--dry-run", *args],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.split("ONSTART-BEGIN\n", 1)[1].split("\nONSTART-END", 1)[0]


def test_the_onstart_is_valid_shell_and_keeps_the_ssh_permission_fix(tmp_path):
    # The onstart carries both the /root/.ssh permission fix and the weights
    # prefetch. A syntax error there costs a whole rental: the box boots,
    # bills, and never accepts ssh. So the generated string is checked, not
    # just the flag that selects it.
    onstart = _onstart()
    script = tmp_path / "onstart.sh"
    script.write_text(onstart)
    check = subprocess.run(
        ["bash", "-n", str(script)], capture_output=True, text=True, timeout=30
    )
    assert check.returncode == 0, check.stderr
    assert "chmod 600 /root/.ssh/authorized_keys" in onstart
    assert "snapshot_download" in onstart
    assert "/data/weights-prefetch.rc" in onstart


def test_turning_off_the_prefetch_still_fixes_the_ssh_permissions(tmp_path):
    onstart = _onstart("--no-weights-prefetch")
    assert "chmod 600 /root/.ssh/authorized_keys" in onstart
    assert "snapshot_download" not in onstart


def test_the_weights_step_gates_on_measured_download_rate(harness):
    # Waiting out a slow link at H200 rates buys nothing: the guard measures
    # what the host actually achieves and gives up on the host instead.
    result = run_launcher(harness, "--print-remote", env=launcher_env(harness))
    assert result.returncode == 0, result.stderr
    body = result.stdout
    assert "/data/prefetch_guard.sh" in body
    assert "AA_WEIGHTS_BUDGET_MIN:-15" in body
    assert "reason=slow-host" in body
    # Exit 7 is the signal, and it must be raised before the verify spends
    # half an hour hashing a partial download.
    assert "exit 7" in body
    assert body.index("prefetch_guard.sh") < body.index("run_step weights")
    # No fallback download on a host already judged too slow.
    assert "verifying anyway" not in body


def test_a_real_run_saves_the_remote_script_instead_of_flooding_stdout(harness):
    # The generated script is ~57 KB. Dumping it before the first ssh fills a
    # 64 KB pipe buffer and blocks the launcher against any consumer that is
    # not draining yet -- which is how seven cleanup tests started hanging
    # before ssh the moment the script grew.
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout[-1500:]
    assert "REMOTE-SCRIPT-BEGIN" not in result.stdout
    assert "REMOTE-SCRIPT: saved=" in result.stdout
    assert len(result.stdout) < 32768, len(result.stdout)
    saved = harness.out / "run/run-remote.sh"
    assert saved.is_file()
    assert saved.read_text().startswith("#!/usr/bin/env bash")


def test_the_serve_flags_are_checked_before_the_weights_are_fetched(harness):
    # A flag this vLLM renamed kills the server start -- which happens after
    # the 510 GB download. The CLI answers in ~8s, so ask before paying.
    remote = run_launcher(harness, "--print-remote", env=launcher_env(harness))
    assert remote.returncode == 0, remote.stderr
    body = remote.stdout
    assert "/data/check_serve_argv.py" in body
    # A real run must not skip it: the skip exists for the fake-venv rehearsal.
    assert "AA_SKIP_SERVE_ARGV:-0" in body
    assert body.index("run_step serve_argv") < body.index("run_step weights")
    assert body.index("run_step serve_argv") < body.index("run_step node_check")
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout[-1200:]
    uploads = [
        line for line in calls(harness, "scp-argv") if "check_serve_argv.py" in line
    ]
    assert uploads, calls(harness, "scp-argv")


def test_the_server_reports_where_its_startup_time_went(harness):
    # Engine init was ~10 of the ~40 paid bring-up minutes and has never been
    # measured: every paid attempt died inside it. The parser has to reach the
    # box, and has to run while the server is still up.
    remote = run_launcher(harness, "--print-remote", env=launcher_env(harness))
    assert remote.returncode == 0, remote.stderr
    assert "/data/serve_timing.py" in remote.stdout
    assert remote.stdout.index("serve: ready") < remote.stdout.index("serve_timing.py")
    result = run_launcher(harness, "--yes", env=launcher_env(harness))
    assert result.returncode == 0, result.stdout[-1200:]
    uploads = [line for line in calls(harness, "scp-argv") if "serve_timing.py" in line]
    assert uploads, calls(harness, "scp-argv")


def test_the_weights_budget_reaches_the_box(harness):
    # The guard reads AA_WEIGHTS_BUDGET_MIN from the remote environment, which
    # only has what the ssh launch line sets. An operator knob the box never
    # sees is the same bug AA_HF_HOME had.
    env = launcher_env(harness, AA_WEIGHTS_BUDGET_MIN="9")
    result = run_launcher(harness, "--yes", env=env)
    assert result.returncode == 0, result.stdout[-1500:] + result.stderr[-500:]
    launch = [line for line in calls(harness, "ssh") if "run-remote.sh" in line]
    assert launch, calls(harness, "ssh")[:5]
    assert any("AA_WEIGHTS_BUDGET_MIN='9'" in line for line in launch), launch


def test_the_rate_guard_counts_bytes_the_way_the_total_is_quoted(harness):
    # du -sb returns bytes and Hugging Face quotes 510.3 GB decimal. Converting
    # with 2**30 made a finished download read as 475.3 of 510.3 GB and the
    # gate 7.4% stricter than the number in --help.
    result = run_launcher(harness, "--print-remote", env=launcher_env(harness))
    assert result.returncode == 0, result.stderr
    begin = result.stdout.index("cat >/data/prefetch_guard.sh")
    guard = result.stdout[begin : result.stdout.index("\nGUARD\n", begin)]
    assert "1073741824" not in guard
    assert "1048576" not in guard
    assert guard.count("1000000000") == 2
    assert guard.count("1000000") == 4


def test_a_slow_host_is_destroyed_and_excluded_from_future_offers(harness):
    # Remote exit 7 = the weights cannot arrive inside the bring-up budget.
    # The instance must go at once, and the machine must not be rented again.
    result = run_launcher(
        harness, "--yes", env=launcher_env(harness, AA_FAKE_STATUS="7")
    )
    assert result.returncode != 0
    assert "SLOW-HOST: machine_id=" in result.stdout
    assert "could not fetch the weights inside the bring-up budget" in result.stderr
    assert any("destroy instance" in line for line in calls(harness, "vastai"))
    bad_hosts = harness.out / "bad-hosts.txt"
    assert bad_hosts.is_file(), sorted(p.name for p in harness.out.iterdir())
    assert bad_hosts.read_text().split()


def test_the_prefetch_and_the_verify_share_one_weights_cache(harness):
    # The onstart's HF_HOME is expanded by the launcher; the remote step used
    # to re-read AA_HF_HOME from the remote env, where it is not set. A custom
    # cache would then have been prefetched once and downloaded again.
    env = launcher_env(harness)
    env["AA_HF_HOME"] = "/mnt/big/hf"
    onstart = subprocess.run(
        ["bash", str(LAUNCHER), "--dry-run"],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert onstart.returncode == 0, onstart.stderr
    assert "HF_HOME=/mnt/big/hf" in onstart.stdout
    remote = run_launcher(harness, "--print-remote", env=env)
    assert remote.returncode == 0, remote.stderr
    assert "HF_HOME_DIR=/mnt/big/hf" in remote.stdout
    assert "/data/hf" not in remote.stdout
