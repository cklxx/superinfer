from __future__ import annotations

import subprocess
import sys

import pytest

from superinfer.server.args import parse_args


def test_help_runs_without_gpu():
    out = subprocess.run([sys.executable, "-m", "superinfer.server", "--help"], capture_output=True, text=True, check=True)
    assert out.stdout.startswith("usage: python -m superinfer.server")
    assert "--engine {stub,deepinfer,mpk,router}" in out.stdout


def test_defaults():
    args = parse_args([])
    assert (args.engine, args.role.value, args.port) == ("stub", "unified", 30000)


@pytest.mark.parametrize(
    "argv",
    [
        ["--engine", "deepinfer"],
        ["--engine", "deepinfer", "--model", "m", "--role", "prefill"],
        ["--engine", "mpk", "--model", "m", "--role", "decode"],
        ["--engine", "router"],
        ["--engine", "router", "--unified-backends", "http://a", "--prefill-backends", "http://b"],
        ["--engine", "router", "--prefill-backends", "http://b"],
        ["--unified-backends", "http://a"],
    ],
)
def test_invalid_flag_combinations(argv):
    with pytest.raises(SystemExit) as exc:
        parse_args(argv)
    assert exc.value.code == 2


def test_router_url_list():
    args = parse_args(["--engine", "router", "--prefill-backends", "http://p1/, http://p2", "--decode-backends", "http://d"])
    assert args.prefill_backends == ("http://p1", "http://p2")


def test_dry_run_flags_are_cli_only():
    from superinfer.server.args import build_parser

    ns = build_parser().parse_args([])
    assert (ns.dry_run, ns.platform) == (False, "sm90")
    assert not hasattr(parse_args(["--engine", "deepinfer", "--model", "m", "--dry-run"]), "dry_run")


def test_dry_run_exits_with_its_code_before_building_a_runtime():
    from pathlib import Path

    model = Path(__file__).parent / "models" / "checkpoints" / "glm_5_3"
    out = subprocess.run([sys.executable, "-m", "superinfer.server", "--engine", "deepinfer", "--dry-run", "--model", str(model)],
                         capture_output=True, text=True)
    assert out.returncode == 2, out.stdout + out.stderr
    assert out.stdout.splitlines()[-1] == "DRY-RUN: CONFIG OK"


def test_dry_run_rejects_other_engines():
    out = subprocess.run([sys.executable, "-m", "superinfer.server", "--dry-run"], capture_output=True, text=True)
    assert out.returncode == 2
    assert "--dry-run is only valid with --engine deepinfer" in out.stderr
