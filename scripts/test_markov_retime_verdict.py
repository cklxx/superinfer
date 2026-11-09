# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the MARKOV-RETIME verdict parser."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).with_name("markov_retime_verdict.py")
_spec = importlib.util.spec_from_file_location("markov_retime_verdict", SCRIPT)
vr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vr)

RUN25 = (
    "SAVING shard-fused vs stock: +93.41 us, 95% CI [+93.20, +93.62] "
    "(half-width 0.21, 10 paired blocks); minus exchange MODEL 19.5 us: "
    "+73.91 us, CI [+73.70, +74.12]\n"
    "SAVING shard-cublas vs stock: +98.64 us, 95% CI [+98.44, +98.83] "
    "(half-width 0.19, 10 paired blocks); minus exchange MODEL 19.5 us: "
    "+79.14 us, CI [+78.94, +79.33]\n"
)


def test_run25_misses_the_ninety_microsecond_gate():
    saving = vr.parse_saving(RUN25)
    assert saving == (79.14, 78.94, 79.33)
    line = vr.verdict_line(saving, 90)
    assert line == ("MARKOV-RETIME: saving=79.14 ci=[78.94,79.33] gate=90 -> EXCLUDE")


def test_a_saving_at_or_above_the_gate_includes():
    text = (
        "SAVING shard-cublas vs stock: +120.00 us, 95% CI [+118.00, +122.00] "
        "(half-width 2.00, 10 paired blocks); minus exchange MODEL 19.5 us: "
        "+100.50 us, CI [+98.50, +102.50]\n"
    )
    line = vr.verdict_line(vr.parse_saving(text), 90)
    assert "saving=100.50" in line
    assert "ci=[98.50,102.50]" in line
    assert line.endswith("-> INCLUDE")


def test_the_cublas_line_wins_over_the_fused_line():
    # RUN25 puts fused first; the gate is record 2, so the cublas number must be used.
    assert vr.parse_saving(RUN25)[0] == 79.14


def test_a_negative_saving_excludes():
    text = (
        "SAVING shard-cublas vs stock: -5.00 us, 95% CI [-6.00, -4.00] "
        "(half-width 1.00, 10 paired blocks); minus exchange MODEL 19.5 us: "
        "-24.50 us, CI [-25.50, -23.50]\n"
    )
    line = vr.verdict_line(vr.parse_saving(text), 90)
    assert line == (
        "MARKOV-RETIME: saving=-24.50 ci=[-25.50,-23.50] gate=90 -> EXCLUDE"
    )


def test_a_missing_line_is_an_exclude_not_a_crash():
    line = vr.verdict_line(vr.parse_saving("MARKOV-HARNESS DONE\n"), 90)
    assert "saving=n/a" in line and "EXCLUDE" in line
    assert "no shard-cublas SAVING line" in line


def test_the_gate_is_configurable():
    text = (
        "SAVING shard-cublas vs stock: +98.64 us, 95% CI [+98.44, +98.83] "
        "(half-width 0.19, 10 paired blocks); minus exchange MODEL 19.5 us: "
        "+79.14 us, CI [+78.94, +79.33]\n"
    )
    assert vr.verdict_line(vr.parse_saving(text), 75).endswith("-> INCLUDE")
