# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the agentic trace builder: assembly, prefix sharing, pins, hashes."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import regex as re

BUILDER = (
    Path(__file__).resolve().parents[2]
    / "tools/benchsuite/build/build_agentic_traces.py"
)
_spec = importlib.util.spec_from_file_location("build_agentic_traces", BUILDER)
bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bt)


class FakeTokenizer:
    """One token id per character; enough to make prefix sharing exact."""

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[ord(char) for char in text])


class FakeEncoder:
    @staticmethod
    def encode_messages(messages, **_kwargs):
        body = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return body + "<assistant>"


TOKENIZER = FakeTokenizer()
HISTORIES = {
    "trace-b": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},  # not selected
        {"role": "user", "content": "u3"},
        {"role": "assistant", "content": "a3"},
    ],
    "trace-a": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
    ],
}


def prompt_for(traj_id, message_index):
    return FakeEncoder.encode_messages(
        HISTORIES[traj_id][:message_index],
        thinking_mode="thinking",
        reasoning_effort="high",
    )


def request(traj_id, message_index):
    prompt = prompt_for(traj_id, message_index)
    content = HISTORIES[traj_id][message_index]["content"]
    output_tokens = len(TOKENIZER.encode(content).ids)
    return {
        "traj_id": traj_id,
        "message_index": message_index,
        "isl": len(TOKENIZER.encode(prompt).ids),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "recorded_output_tokens": output_tokens,
        "max_tokens": min(1024, output_tokens),
    }


def selection(*requests):
    return {"requests": list(requests)}


def build(*requests, cap=1024):
    return bt.build_sessions(
        HISTORIES, selection(*requests), TOKENIZER, FakeEncoder, output_cap=cap
    )


# ---------------------------------------------------------------- ordering
def test_sessions_are_sorted_and_turns_follow_message_order():
    sessions = build(
        request("trace-b", 6), request("trace-b", 2), request("trace-a", 2)
    )
    assert [s["traj_id"] for s in sessions] == ["trace-a", "trace-b"]
    assert [t["message_index"] for t in sessions[1]["turns"]] == [2, 6]
    assert [t["turn"] for t in sessions[1]["turns"]] == [0, 1]


def test_each_turn_records_the_frozen_input_identity_and_output_length():
    turn = build(request("trace-a", 2))[0]["turns"][0]
    assert turn["input_tokens"] == len(TOKENIZER.encode(prompt_for("trace-a", 2)).ids)
    assert (
        turn["input_sha256"]
        == hashlib.sha256(prompt_for("trace-a", 2).encode()).hexdigest()
    )
    assert turn["output_tokens"] == len(TOKENIZER.encode("a").ids)
    assert turn["replay_max_tokens"] == turn["output_tokens"]
    assert turn["acceptance_max_tokens"] == turn["output_tokens"]


def test_replay_uses_the_recorded_length_and_the_acceptance_cap_is_separate():
    long_output = "x" * 2000
    histories = {
        "long": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": long_output},
        ]
    }
    prompt = FakeEncoder.encode_messages(histories["long"][:1])
    manifest = selection(
        {
            "traj_id": "long",
            "message_index": 1,
            "isl": len(TOKENIZER.encode(prompt).ids),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "recorded_output_tokens": len(long_output),
        }
    )
    turn = bt.build_sessions(histories, manifest, TOKENIZER, FakeEncoder)[0]["turns"][0]
    assert turn["output_tokens"] == len(long_output)
    assert turn["replay_max_tokens"] == len(long_output)
    assert turn["acceptance_max_tokens"] == 1024


# ---------------------------------------------------------------- prefix sharing
def test_prefix_shared_tokens_is_the_exact_common_token_prefix():
    seconds = build(request("trace-b", 2), request("trace-b", 6))
    first, second = seconds[0]["turns"]
    assert first["prefix_shared_tokens"] == 0
    assert second["prefix_shared_tokens"] == first["input_tokens"]
    assert second["prefix_shared_fraction"] == round(
        first["input_tokens"] / second["input_tokens"], 6
    )
    totals = seconds[0]["totals"]
    assert totals["input_tokens"] == first["input_tokens"] + second["input_tokens"]
    assert totals["prefix_shared_tokens"] == first["input_tokens"]
    assert totals["new_input_tokens"] == second["input_tokens"]
    assert (
        totals["processed_tokens"] == totals["input_tokens"] + totals["output_tokens"]
    )


def test_common_prefix_len_stops_at_the_first_difference():
    assert bt.common_prefix_len([], [1]) == 0
    assert bt.common_prefix_len([1, 2, 3], [1, 2, 4]) == 2
    assert bt.common_prefix_len([1, 2], [1, 2, 3]) == 2


# ---------------------------------------------------------------- fail closed
def test_a_frozen_input_count_mismatch_fails_the_build():
    bad = request("trace-a", 2)
    bad["isl"] += 1
    with pytest.raises(bt.TraceError, match="input tokens"):
        build(bad)


def test_a_frozen_prompt_hash_mismatch_fails_the_build():
    bad = request("trace-a", 2)
    bad["prompt_sha256"] = "0" * 64
    with pytest.raises(bt.TraceError, match="prompt sha256"):
        build(bad)


def test_a_recorded_output_mismatch_fails_the_build():
    bad = request("trace-a", 2)
    bad["recorded_output_tokens"] += 1
    with pytest.raises(bt.TraceError, match="output tokens"):
        build(bad)


def test_a_non_assistant_target_fails_the_build():
    bad = request("trace-a", 2)
    bad["message_index"] = 1
    with pytest.raises(bt.TraceError, match="not assistant"):
        build(bad)


# ---------------------------------------------------------------- summary and io
def test_summarize_counts_turns_and_prefix_reuse():
    stats = bt.summarize(
        build(request("trace-a", 2), request("trace-b", 2), request("trace-b", 6))
    )
    assert stats["sessions"] == 2
    assert stats["turns"] == 3
    assert stats["turns_per_session"]["max"] == 2
    assert 0.0 < stats["prefix_reuse_fraction"] < 1.0
    assert stats["prefix_shared_tokens"] > 0


def test_p50_and_p90_are_linear_interpolated():
    assert bt.percentile([1, 2, 3], 50) == 2
    assert bt.percentile([0, 10], 90) == pytest.approx(9.0)
    assert bt.percentile([7], 90) == 7


def test_token_bands_use_half_open_intervals():
    assert bt.band_counts([0, 31, 32, 512], (0, 32, 128, 512, 513)) == {
        "0-31": 2,
        "32-127": 1,
        "128-511": 0,
        "512-512": 1,
    }


def test_jsonl_writes_are_byte_identical_and_sha_matches(tmp_path):
    sessions = build(
        request("trace-a", 2), request("trace-b", 2), request("trace-b", 6)
    )
    first = tmp_path / "a.jsonl"
    second = tmp_path / "b.jsonl"
    sha = bt.write_jsonl(sessions, first)
    assert bt.write_jsonl(sessions, second) == sha
    assert first.read_bytes() == second.read_bytes()
    assert hashlib.sha256(first.read_bytes()).hexdigest() == sha
    assert len(first.read_text().splitlines()) == 2


def test_the_report_states_the_aa_comparison_and_the_output_sha():
    sessions = build(
        request("trace-a", 2), request("trace-b", 2), request("trace-b", 6)
    )
    stats = bt.summarize(sessions)
    meta = {
        "histories_sha256": "h",
        "selection_sha256": "s",
        "selection_encoder_sha256": "e",
        "tokenizer_name": "tok.json",
        "tokenizer_sha256": "t",
        "encoder_name": "encoder.py",
        "encoder_sha256": "x",
        "output_sha256": "deadbeef",
        "output_bytes": 123,
        "messages": 9,
        "capped_turns": 0,
        "single_turn_sessions": 1,
    }
    report = bt.render_report(stats, meta)
    assert "deadbeef" in report
    assert f"{bt.AA_V5_OUTPUT_TOKENS_PER_TASK_P50:,}" in report
    assert "AA-comparable" in report


# ---------------------------------------------------------------- shipped artifact
DATA = BUILDER.parents[1] / "data"


def test_the_shipped_trace_is_pinned_by_its_sidecar():
    trace = DATA / "agentic-traces.jsonl"
    manifest_path = DATA / "agentic-traces.manifest.json"
    if not trace.is_file():
        pytest.skip("agentic traces not built in this checkout")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert bt.sha256_file(trace) == manifest["output"]["sha256"]
    lines = [
        json.loads(line)
        for line in trace.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(lines) == manifest["output"]["sessions"]
    assert (
        sum(len(session["turns"]) for session in lines) == manifest["output"]["turns"]
    )
    for session in lines:
        assert session["session_id"] == f"swe-smith:{session['traj_id']}"
        assert (
            session["messages_source"]["sha256"]
            == manifest["inputs"]["histories"]["sha256"]
        )
        indices = [turn["message_index"] for turn in session["turns"]]
        assert indices == sorted(indices)
        assert session["turns"][0]["prefix_shared_tokens"] == 0
        assert all(
            turn["replay_max_tokens"] == turn["output_tokens"]
            and turn["acceptance_max_tokens"] == min(1024, turn["output_tokens"])
            for turn in session["turns"]
        )


SPECIAL_TOKEN_RE = re.compile(r"<｜[^｜>]{1,40}｜>")


def test_the_shipped_trace_and_histories_have_no_deepseek_special_tokens():
    trace = DATA / "agentic-traces.jsonl"
    if not trace.is_file():
        pytest.skip("agentic traces not built in this checkout")
    match = SPECIAL_TOKEN_RE.search(trace.read_text(encoding="utf-8"))
    assert match is None, f"agentic-traces.jsonl has {match.group(0)!r}"

    histories_path = (
        DATA.parents[2] / "superinfer/reports/data/real-load/histories.json.gz"
    )
    if not histories_path.is_file():
        pytest.skip("histories archive not present in this checkout")
    with gzip.open(histories_path, "rt", encoding="utf-8") as handle:
        histories = json.load(handle)
    for traj_id, messages in histories.items():
        for message in messages:
            match = SPECIAL_TOKEN_RE.search(json.dumps(message, ensure_ascii=False))
            assert match is None, f"histories[{traj_id}] has {match.group(0)!r}"
