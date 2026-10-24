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
