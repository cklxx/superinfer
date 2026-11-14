# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check every serve flag the plan renders against the pinned vLLM's own CLI.

`serve_config.py` turns `tools/sweep/plan.json` into an argv roughly two
minutes into a rental. The server that uses it starts after the 510 GB
download, so a flag this build renamed or dropped is only discovered once the
expensive part is already paid for. `vllm serve --help=all` answers the
question in about 8 seconds, before `node_check` and before the weights.

This checks flag *names*, which is what a version bump breaks. Values are
model-dependent and still fail at server start.

Usage::

    python scripts/check_serve_argv.py <serve.argv> <path-to-vllm>
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import regex as re

FLAG = re.compile(r"(?:^|[\s,])(--[a-z0-9][a-z0-9-]*)")


def flags_in_argv(text: str) -> list[str]:
    return sorted({line for line in text.splitlines() if line.startswith("--")})


def flags_in_help(text: str) -> set[str]:
    return set(FLAG.findall(text))


def check(argv_text: str, help_text: str) -> tuple[list[str], int, int]:
    used = flags_in_argv(argv_text)
    known = flags_in_help(help_text)
    # An empty help text means the probe itself failed; treating that as "every
    # flag is unknown" would abort a good run, and as "all fine" would defeat
    # the check. The caller distinguishes it by known == 0.
    unknown = [flag for flag in used if flag not in known] if known else []
    return unknown, len(used), len(known)


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("usage: check_serve_argv.py <serve.argv> <path-to-vllm>")
    argv_path, vllm = Path(sys.argv[1]), sys.argv[2]
    if not argv_path.is_file():
        print(f"SERVE-ARGV: FAIL reason=no-argv-file path={argv_path}")
        raise SystemExit(1)
    try:
        help_text = subprocess.run(
            [vllm, "serve", "--help=all"],
            capture_output=True,
            text=True,
            timeout=300,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"SERVE-ARGV: FAIL reason=help-probe-failed detail={type(exc).__name__}")
        raise SystemExit(1) from exc

    unknown, used, known = check(argv_path.read_text(), help_text)
    if not known:
        print(f"SERVE-ARGV: FAIL reason=no-flags-in-help flags={used}")
        raise SystemExit(1)
    print(f"SERVE-ARGV: flags={used} known={known} unknown={len(unknown)}")
    if unknown:
        print(f"SERVE-ARGV: FAIL unknown={' '.join(unknown)}")
        raise SystemExit(1)
    print("SERVE-ARGV: PASS")


if __name__ == "__main__":
    main()
