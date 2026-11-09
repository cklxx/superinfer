# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local-side tests for scripts/aa-session-sxm.sh with fake vastai/ssh/scp."""

from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
LAUNCHER = REPO / "scripts/aa-session-sxm.sh"

VASTAI = r"""#!/usr/bin/env bash
R=${AA_FAKE_REMOTE:?}
echo "vastai $*" >> "$R/vastai.log"
case "$1 $2" in
  "search offers")
    if [ -n "${AA_FAKE_OFFERS:-}" ]; then cat "$AA_FAKE_OFFERS"; exit 0; fi
    cat <<JSON
[{"id": 111, "num_gpus": 4, "gpu_name": "NVIDIA H200 SXM",
  "driver_version": "580.65.06", "compute_cap": 90, "geolocation": "US",
  "rentable": true, "disk_space": 2000, "dph_total": 29.39},
 {"id": 222, "num_gpus": 4, "gpu_name": "NVIDIA H200 NVL",
  "driver_version": "580.65.06", "compute_cap": 90, "geolocation": "US",
  "rentable": true, "disk_space": 2000, "dph_total": 19.0}]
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
    printf '{"id": 123456, "label": "%s"}\n' "$label" > "$R/instance"
    if [ "${AA_FAKE_CREATE_ERROR:-0}" = 1 ]; then exit 1; fi
    echo '{"success": true, "new_contract": 123456}'
    ;;
  "attach ssh") exit 0 ;;
  "ssh-url "*) echo "ssh://root@127.0.0.1:2222" ;;
  "show instances")
    if [ -f "$R/instance" ]; then
      sed 's/^/[/; s/$/]/' "$R/instance"
    else
      echo '[]'
    fi
    ;;
  "destroy instance")
    if [ "${AA_FAKE_DESTROY_FAIL:-0}" = 1 ]; then exit 1; fi
    rm -f "$R/instance"
    exit 0
    ;;
  *) exit 0 ;;
esac
"""

SSH = r"""#!/usr/bin/env bash
R=${AA_FAKE_REMOTE:?}
cmd="${!#}"
echo "ssh $cmd" >> "$R/ssh.log"
case "$cmd" in
  *"cat /data/STATUS"*) [ -f "$R/STATUS" ] && cat "$R/STATUS"; exit 0 ;;
  *"tail -n 200 /data/run.log"*) [ -f "$R/run.log" ] && cat "$R/run.log"; exit 0 ;;
  *"test -f /data/evidence.tgz"*) [ -f "$R/evidence.tgz" ] && exit 0; exit 1 ;;
  *"touch /data/PULLED"*) touch "$R/PULLED"; exit 0 ;;
  *"pgrep -f"*)
    if [ "${AA_FAKE_REMOTE_DIES:-0}" = 1 ]; then echo gone; else echo alive; fi
    exit 0
    ;;
  *"test -f /data/STATUS"*) [ -f "$R/STATUS" ] && exit 0; exit 1 ;;
  *"nohup timeout"*)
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


def _write(path: Path, text: str, mode: int = 0o755) -> None:
    path.write_text(text)
    path.chmod(mode)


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

    pack = tmp_path / "fake-pack.tgz"
    pack.write_text("not a real pack\n")
    ssh_key = tmp_path / "key.pub"
    ssh_key.write_text("ssh-ed25519 AAAAtest\n")
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("{}\n")
    return SimpleNamespace(
        bin=bin_dir,
        remote=remote,
        out=out,
        pack=pack,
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
            "SSH_KEY": str(h.ssh_key),
        }
    )
    env.pop("SUPERINFER_NOTIFY_WEBHOOK", None)
    env.update(extra)
    return env


def run_launcher(
    h: SimpleNamespace, *args: str, env: dict | None = None, timeout: int = 120
) -> subprocess.CompletedProcess:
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


def test_dry_run_makes_no_vastai_call_and_prints_the_plan(harness):
    result = run_launcher(harness, "--dry-run", env=launcher_env(harness))
    assert result.returncode == 0, result.stderr
    assert calls(harness, "vastai") == []
    assert "COST-ESTIMATE: $29.39/h" in result.stdout
    assert "vastai create instance" in result.stdout
    assert "REMOTE-SCRIPT-BEGIN" in result.stdout
    assert "local watchdog" in result.stdout
    assert "\nCLEANUP: DESTROYED" not in result.stdout


def test_print_remote_emits_only_the_remote_script(harness):
    result = run_launcher(harness, "--print-remote", env=launcher_env(harness))
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("#!/usr/bin/env bash\n")
    assert result.stdout.rstrip().endswith('echo "REMOTE: DONE $(date -u +%FT%TZ)"')
    assert "CLEANUP:" not in result.stdout
    assert "\nPLAN: " not in result.stdout
    assert '--root "$REPO"' in result.stdout
    assert "--profile aa --concurrency 1,10 --max-error-rate 0.01" in result.stdout
    assert "--price-profile deepseek-v4.1-flash-1017" in result.stdout
    assert "--max-error-rate 0.01 --price-profile" in result.stdout
    assert "^(AA-SHAPED|AA-V3): " in result.stdout
    script = harness.tmp / "remote.sh"
    script.write_text(result.stdout)
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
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
    listed = next(i for i, line in enumerate(log) if "show instances" in line)
    assert create < destroy < listed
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
        ' "rentable": true, "disk_space": 2000, "dph_total": 19.0}]\n'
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
    assert any("destroy instance 123456" in line for line in log)
    assert not any("create instance" in line and "label" not in line for line in log)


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
