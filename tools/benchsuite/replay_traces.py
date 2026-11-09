# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay agentic speed traces against an OpenAI-compatible chat endpoint.

Sessions run concurrently; turns inside a session run strictly in order. Two modes:

- ``closed-loop`` (default): turn ``k`` is the trace's system/user messages plus the
  server's actual assistant replies for turns ``< k``. The trace's next user message is
  appended after each reply. This is the workload a real agent session sees, so prompt
  caching can realize the prefix it shares with the previous turn.
- ``open-loop``: turn ``k`` sends the recorded prefix
  ``histories[traj_id][:message_index]``. The server's replies never enter the next
  request, which keeps every input frozen but understates the cache hit.

Every request uses ``max_tokens=replay_max_tokens``, ``ignore_eos=true``, streaming and
temperature 0. Per turn the client records TTFT, wall time, usage, cached prompt tokens,
finish reason and the assistant content length. Usage is never guessed: a missing field
stays ``None``.

Metrics follow AA v3. A failed turn (error, 429, timeout, missing usage, shape miss,
prompt mismatch, missing TTFT) contributes zero output tokens and its request time stays
in the session denominator. A session with any failed turn is a failed session. The
cache hit rate is ``cached_tokens / prompt_tokens`` over the session, from usage, and is
``None`` when any turn omits it. Cost uses the suite price profile (input, cached input,
output USD per Mtok); it prints ``UNPRICED`` when every price is zero.

``--timeout`` is a real per-request deadline, not just a socket timeout.
``--deadline-min`` is a whole-run deadline. On deadline or SIGINT the client stops
sending, lets in-flight turns abort, writes ``turns.jsonl``, ``sessions.jsonl`` and
``summary.json``, and exits nonzero.

Input verification: in open loop every turn is re-rendered with the pinned encoder and
tokenizer and checked against the trace. In closed loop only turn 1 has a frozen prefix;
later prefixes depend on model output, so only that turn is checked. ``--no-verify``
skips the render check (archive and trace SHA256 pins are still checked).

    .venv/bin/python tools/benchsuite/replay_traces.py \\
        --url http://127.0.0.1:8000 --model deepseek-ai/DeepSeek-V4.1-Flash \\
        --tokenizer ~/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json \\
        --out /data/tmp/agentic-replay --concurrency 1
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import (
    FIRST_COMPLETED,
    ThreadPoolExecutor,
    wait,
)
from http.client import IncompleteRead
from pathlib import Path
from types import ModuleType

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sse_delta import delta_has_output  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACES = REPO_ROOT / "tools/benchsuite/data/agentic-traces.jsonl"
DEFAULT_HISTORIES = REPO_ROOT / "superinfer/reports/data/real-load/histories.json.gz"
DEFAULT_ENCODER = REPO_ROOT / "vllm/tokenizers/deepseek_v41_encoding.py"

PRICE_PROFILES = {
    "deepseek-v4.1-flash-1017": {
        "input": 0.30,
        "cached_input": 0.006,
        "output": 1.20,
        "cache_write": None,
    },
    "unpriced": {
        "input": 0.0,
        "cached_input": 0.0,
        "output": 0.0,
        "cache_write": None,
    },
}

MODES = ("closed-loop", "open-loop")


class ReplayError(RuntimeError):
    """The trace, archive, tokenizer or endpoint contract does not hold."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def load_traces(path: Path) -> list[dict]:
    sessions = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not sessions:
        raise ReplayError(f"no sessions in {path}")
    return sessions


def load_histories(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def load_tokenizer(path: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


def load_encoder(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("replay_native_encoder", path)
    if spec is None or spec.loader is None:
        raise ReplayError(f"cannot import encoder from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_pins(
    traces_path: Path,
    sessions: list[dict],
    histories_path: Path,
    tokenizer_path: Path | None,
    manifest_path: Path | None,
) -> dict:
    """Verify the trace and archive pins, and the tokenizer pin when available."""
    pins = {"trace_sha256": sha256_file(traces_path), "histories_sha256": None}
    if manifest_path is not None and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest["output"]["sha256"]
        if pins["trace_sha256"] != expected:
            raise ReplayError(
                f"trace sha256 {pins['trace_sha256']} != manifest {expected}"
            )
        if tokenizer_path is not None:
            tokenizer_sha = sha256_file(tokenizer_path)
            expected = manifest["inputs"]["tokenizer"]["sha256"]
            if tokenizer_sha != expected:
                raise ReplayError(
                    f"tokenizer sha256 {tokenizer_sha} != manifest {expected}"
                )
    archive_sha = sha256_file(histories_path)
    pins["histories_sha256"] = archive_sha
    for session in sessions:
        expected = session.get("messages_source", {}).get("sha256")
        if expected is not None and expected != archive_sha:
            raise ReplayError(
                f"{session['session_id']}: archive sha256 {archive_sha} != {expected}"
            )
    return pins


def verify_turns(
    sessions: list[dict],
    histories: dict,
    tokenizer,
    encoder: ModuleType,
    mode: str,
    stop_event: threading.Event | None = None,
) -> None:
    """Re-render every frozen prefix and fail closed on any mismatch.

    Closed-loop later turns depend on the model's own output, so only turn 1 is
    frozen and checked.
    """
    checked = 0
    total = sum(
        len(session["turns"]) if mode == "open-loop" else min(1, len(session["turns"]))
        for session in sessions
    )
    for session in sessions:
        if stop_event is not None and stop_event.is_set():
            print(f"VERIFY ABORTED: turns={checked}/{total}", flush=True)
            return
        source = histories[session["traj_id"]]
        turns = session["turns"] if mode == "open-loop" else session["turns"][:1]
        for turn in turns:
            if stop_event is not None and stop_event.is_set():
                print(f"VERIFY ABORTED: turns={checked}/{total}", flush=True)
                return
            prompt = encoder.encode_messages(
                source[: turn["message_index"]],
                thinking_mode="thinking",
                reasoning_effort="high",
            )
            token_count = len(tokenizer.encode(prompt, add_special_tokens=False).ids)
            if token_count != turn["input_tokens"]:
                raise ReplayError(
                    f"{session['session_id']}:m{turn['message_index']} tokens "
                    f"{token_count} != trace {turn['input_tokens']}"
                )
            if sha256_text(prompt) != turn["input_sha256"]:
                raise ReplayError(
                    f"{session['session_id']}:m{turn['message_index']} "
                    "prompt sha256 != trace"
                )
            checked += 1
            if checked % 50 == 0 or checked == total:
                print(f"VERIFY: turns={checked}/{total}", flush=True)
    print(f"VERIFY PASS: turns={checked} mode={mode}", flush=True)


def _merge_tool_call(accumulator: dict[int, dict], delta: dict) -> None:
    index = delta.get("index", 0)
    slot = accumulator.setdefault(
        index,
        {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
    )
    if delta.get("id"):
        slot["id"] = delta["id"]
    if delta.get("type"):
        slot["type"] = delta["type"]
    function = delta.get("function") or {}
    if isinstance(function.get("name"), str):
        slot["function"]["name"] += function["name"]
    if isinstance(function.get("arguments"), str):
        slot["function"]["arguments"] += function["arguments"]


def _error_kind(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return f"http_{exc.code}"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, IncompleteRead):
        return "incomplete_read"
    if isinstance(exc, ReplayError):
        return "malformed_stream"
    if isinstance(exc, urllib.error.URLError):
        return "network"
    return "error"


def _failed_result(
    started: float,
    ended: float,
    error: str,
    kind: str,
    *,
    aborted: bool = False,
    http_status: int | None = None,
) -> dict:
    return {
        "ttft_s": None,
        "wall_s": None,
        "request_s": max(0.0, ended - started),
        "usage": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "cached_tokens": None,
        "finish_reason": None,
        "error": error,
        "error_kind": kind,
        "http_status": http_status,
        "aborted": aborted,
        "assistant_message": {"role": "assistant", "content": ""},
    }


def _stream_once(
    url: str, model: str, messages: list[dict], max_tokens: int, timeout_s: int
) -> dict:
    """Send one request and return measured fields; never guess usage."""
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 0,
            "n": 1,
        }
    ).encode()
    request = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    first_token: float | None = None
    last_token: float | None = None
    usage = None
    finish_reason = None
    error = None
    error_kind = None
    http_status = None
    content_parts: list[str] = []
    tool_calls: dict[int, dict] = {}
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError as exc:
                    raise ReplayError(f"malformed SSE chunk: {payload[:120]}") from exc
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    if delta_has_output(delta):
                        now = time.monotonic()
                        if first_token is None:
                            first_token = now
                        last_token = now
                    if isinstance(delta.get("content"), str):
                        content_parts.append(delta["content"])
                    for call in delta.get("tool_calls") or []:
                        _merge_tool_call(tool_calls, call)
    except Exception as exc:  # every failure is a turn result
        error = f"{type(exc).__name__}: {exc}"
        error_kind = _error_kind(exc)
        if isinstance(exc, urllib.error.HTTPError):
            http_status = exc.code
    ended = time.monotonic()

    prompt_tokens = completion_tokens = cached_tokens = None
    if usage is not None:
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        details = usage.get("prompt_tokens_details") or {}
        if isinstance(details, dict):
            cached_tokens = details.get("cached_tokens")
    assistant_message = {"role": "assistant", "content": "".join(content_parts)}
    if tool_calls:
        assistant_message["tool_calls"] = [
            tool_calls[index] for index in sorted(tool_calls)
        ]
    return {
        "ttft_s": None if first_token is None else first_token - started,
        "wall_s": None if last_token is None else last_token - started,
        "request_s": ended - started,
        "usage": usage,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "finish_reason": finish_reason,
        "error": error,
        "error_kind": error_kind,
        "http_status": http_status,
        "aborted": False,
        "assistant_message": assistant_message,
    }


def stream_turn(
    url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    timeout_s: int,
    stop_event: threading.Event | None = None,
    hard_deadline: float | None = None,
) -> dict:
    """Send one turn behind a real request deadline and a whole-run stop flag."""
    started = time.monotonic()
    box: dict = {}

    def send() -> None:
        try:
            box["result"] = _stream_once(url, model, messages, max_tokens, timeout_s)
        except Exception as exc:  # pragma: no cover - defensive
            box["result"] = _failed_result(
                started,
                time.monotonic(),
                f"{type(exc).__name__}: {exc}",
                "error",
            )

    worker = threading.Thread(target=send, name="replay-request", daemon=True)
    worker.start()
    request_deadline = started + timeout_s
    while worker.is_alive():
        now = time.monotonic()
        if stop_event is not None and stop_event.is_set():
            return _failed_result(
                started,
                now,
                "Aborted: run stopped",
                "aborted",
                aborted=True,
            )
        if hard_deadline is not None and now >= hard_deadline:
            return _failed_result(
                started,
                now,
                "Aborted: deadline reached",
                "aborted",
                aborted=True,
            )
        if now >= request_deadline:
            return _failed_result(
                started,
                request_deadline,
                f"TimeoutError: request exceeded {timeout_s}s",
                "timeout",
            )
        wait_for = min(0.1, request_deadline - now)
        if hard_deadline is not None:
            wait_for = min(wait_for, hard_deadline - now)
        worker.join(max(0.0, wait_for))
    return box["result"]


def _turn_row(
    session: dict,
    session_index: int,
    turn: dict,
    turn_position: int,
    measured: dict,
    mode: str,
) -> dict:
    completion_tokens = measured["completion_tokens"]
    prompt_tokens = measured["prompt_tokens"]
    cached_tokens = measured["cached_tokens"]
    shape_ok = (
        None
        if completion_tokens is None
        else completion_tokens == turn["replay_max_tokens"]
    )
    if mode == "closed-loop" and turn_position > 0:
        prompt_ok = None
        prompt_check = "not_comparable"
    else:
        prompt_ok = (
            None if prompt_tokens is None else prompt_tokens == turn["input_tokens"]
        )
        prompt_check = "trace"
    cache_ok = (
        None
        if cached_tokens is None or prompt_tokens is None
        else 0 <= cached_tokens <= prompt_tokens
    )
    assistant_message = measured["assistant_message"]
    return {
        "session_id": session["session_id"],
        "session_index": session_index,
        "traj_id": session["traj_id"],
        "turn": turn["turn"],
        "message_index": turn["message_index"],
        "mode": mode,
        "input_tokens": turn["input_tokens"],
        "replay_max_tokens": turn["replay_max_tokens"],
        "ttft_s": measured["ttft_s"],
        "wall_s": measured["wall_s"],
        "request_s": measured["request_s"],
        "usage": measured["usage"],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "uncached_tokens": (
            None
            if cached_tokens is None or prompt_tokens is None
            else prompt_tokens - cached_tokens
        ),
        "finish_reason": measured["finish_reason"],
        "error": measured["error"],
        "error_kind": measured["error_kind"],
        "http_status": measured["http_status"],
        "aborted": measured["aborted"],
        "shape_ok": shape_ok,
        "prompt_ok": prompt_ok,
        "prompt_check": prompt_check,
        "cache_ok": cache_ok,
        "assistant_chars": len(assistant_message.get("content") or ""),
        "tool_call_count": len(assistant_message.get("tool_calls") or []),
    }


def _turn_valid(row: dict) -> bool:
    return (
        not row["aborted"]
        and row["error"] is None
        and row["usage"] is not None
        and row["shape_ok"] is True
        and row["prompt_ok"] is not False
        and row["ttft_s"] is not None
        and row["wall_s"] is not None
        and row["cache_ok"] is not False
    )


def _prices_unset(prices: dict) -> bool:
    return all(
        prices.get(name) in (None, 0) for name in ("input", "cached_input", "output")
    )


def _session_cost(
    prompt_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    prices: dict,
    usage_complete: bool,
    cache_complete: bool,
) -> tuple[float | None, str]:
    if _prices_unset(prices):
        return None, "UNPRICED"
    if not usage_complete:
        return None, "UNKNOWN(missing_usage)"
    if not cache_complete:
        return None, "UNKNOWN(missing_cached_tokens)"
    uncached = prompt_tokens - cached_input_tokens
    if uncached < 0:
        return None, "UNKNOWN(cached_tokens_exceed_prompt)"
    cost = (
        uncached * prices["input"]
        + cached_input_tokens * prices["cached_input"]
        + output_tokens * prices["output"]
    ) / 1_000_000
    return cost, "MEASURED"


def replay_session(
    session: dict,
    session_index: int,
    histories: dict,
    url: str,
    model: str,
    timeout_s: int,
    mode: str,
    prices: dict,
    stop_event: threading.Event | None = None,
    hard_deadline: float | None = None,
) -> dict:
    """Replay one session's turns strictly in order; never pipeline turns."""
    source = histories[session["traj_id"]]
    turns = session["turns"]
    conversation = list(source[: turns[0]["message_index"]]) if turns else []
    rows: list[dict] = []
    stopped_reason = None
    for position, turn in enumerate(turns):
        if stop_event is not None and stop_event.is_set():
            stopped_reason = "stopped"
            break
        if hard_deadline is not None and time.monotonic() >= hard_deadline:
            stopped_reason = "deadline"
            break
        messages = (
            conversation if mode == "closed-loop" else source[: turn["message_index"]]
        )
        measured = stream_turn(
            url,
            model,
            messages,
            turn["replay_max_tokens"],
            timeout_s,
            stop_event,
            hard_deadline,
        )
        row = _turn_row(session, session_index, turn, position, measured, mode)
        rows.append(row)
        if row["error"] is not None:
            print(
                f"REPLAY-ERROR: session={session['session_id']} "
                f"turn={turn['turn']} {row['error']}",
                flush=True,
            )
        else:
            ttft_ms = "n/a" if row["ttft_s"] is None else round(row["ttft_s"] * 1000, 2)
            print(
                f"REPLAY: session={session['session_id']} turn={turn['turn']} "
                f"ttft_ms={ttft_ms} "
                f"wall_ms={round(row['request_s'] * 1000, 2)} "
                f"out={row['completion_tokens']} shape_ok={row['shape_ok']} "
                f"prompt_ok={row['prompt_ok']} cached={row['cached_tokens']}",
                flush=True,
            )
        if measured["aborted"]:
            error = (measured["error"] or "").lower()
            stopped_reason = "deadline" if "deadline" in error else "stopped"
            break
        if mode == "closed-loop":
            if not _turn_valid(row):
                stopped_reason = "failed_turn"
                break
            conversation.append(measured["assistant_message"])
            if position + 1 < len(turns):
                start = turn["message_index"] + 1
                end = turns[position + 1]["message_index"]
                conversation.extend(source[start:end])

    attempted = len(rows)
    valid_rows = [row for row in rows if _turn_valid(row)]
    failed_rows = [row for row in rows if not _turn_valid(row)]
    prompt_tokens = sum(
        row["prompt_tokens"] for row in rows if row["prompt_tokens"] is not None
    )
    cached_input_tokens = sum(
        row["cached_tokens"] for row in rows if row["cached_tokens"] is not None
    )
    output_tokens = sum(row["completion_tokens"] or 0 for row in rows)
    scored_output = sum(row["completion_tokens"] or 0 for row in valid_rows)
    usage_complete = attempted > 0 and all(row["usage"] is not None for row in rows)
    cache_complete = attempted > 0 and all(
        row["cached_tokens"] is not None for row in rows
    )
    uncached_input_tokens = (
        prompt_tokens - cached_input_tokens
        if usage_complete and cache_complete
        else None
    )
    wall = 0.0
    for row in rows:
        if _turn_valid(row):
            wall += row["wall_s"]
        else:
            wall += row["request_s"] or 0.0
    aborted = stopped_reason in ("stopped", "deadline")
    valid = bool(turns) and attempted == len(turns) and not failed_rows
    # AA counts a multi-turn session as one request: if any turn fails, the
    # session's output speed is zero even if earlier turns produced tokens.
    output_speed = scored_output / wall if wall > 0 and valid else 0.0
    cache_hit_fraction = (
        cached_input_tokens / prompt_tokens
        if cache_complete and prompt_tokens > 0
        else None
    )
    cost, cost_status = _session_cost(
        prompt_tokens,
        cached_input_tokens,
        output_tokens,
        prices,
        usage_complete,
        cache_complete,
    )
    print(
        f"REPLAY-SESSION: session={session['session_id']} "
        f"turns={attempted}/{len(turns)} valid={valid} failed={len(failed_rows)} "
        f"wall_s={wall:.3f} out={scored_output} speed={output_speed:.3f} "
        f"cache={_fmt(cache_hit_fraction, 4)} cost={_fmt(cost, 9)} "
        f"cost_status={cost_status} stop_reason={stopped_reason}",
        flush=True,
    )
    return {
        "session_id": session["session_id"],
        "session_index": session_index,
        "traj_id": session["traj_id"],
        "mode": mode,
        "turns": rows,
        "turns_total": len(turns),
        "turns_attempted": attempted,
        "turns_valid": len(valid_rows),
        "failed_turns": len(failed_rows),
        "skipped_turns": len(turns) - attempted,
        "wall_s": wall,
        "prompt_tokens": prompt_tokens,
        "cached_input_tokens": cached_input_tokens,
        "uncached_input_tokens": uncached_input_tokens,
        "output_tokens": output_tokens,
        "scored_output_tokens": scored_output,
        "output_speed_tok_s": output_speed,
        "cache_hit_fraction": cache_hit_fraction,
        "usage_complete": usage_complete,
        "cache_complete": cache_complete,
        "cost_usd": cost,
        "cost_status": cost_status,
        "cost_partial": attempted < len(turns),
        "valid": valid,
        "aborted": aborted,
        "stop_reason": stopped_reason,
        "error": ("Aborted: run stopped" if aborted else None),
    }


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _money(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.9f}"


def summarize(
    sessions: list[dict],
    run_id: str,
    verification: str,
    parallelism: int,
    mode: str,
    prices: dict,
    price_profile: str,
    aborted_run: bool,
    stop_reason: str | None,
) -> dict:
    rows = [row for session in sessions for row in session["turns"]]
    attempted_turns = len(rows)
    total_turns = sum(session["turns_total"] for session in sessions)
    valid_turns = sum(_turn_valid(row) for row in rows)
    failed_turns = attempted_turns - valid_turns
    errors = sum(row["error"] is not None for row in rows)
    missing_usage = sum(row["usage"] is None and row["error"] is None for row in rows)
    shape_misses = sum(row["shape_ok"] is False for row in rows)
    prompt_mismatches = sum(row["prompt_ok"] is False for row in rows)
    missing_ttft = sum(
        row["ttft_s"] is None and row["usage"] is not None for row in rows
    )
    cache_inconsistent = sum(row["cache_ok"] is False for row in rows)
    aborted_turns = sum(row["aborted"] for row in rows)
    valid_sessions = sum(session["valid"] for session in sessions)
    aborted_sessions = sum(session["aborted"] for session in sessions)
    reason_parts = []
    for name, count in (
        ("errors", errors),
        ("missing_usage", missing_usage),
        ("shape_misses", shape_misses),
        ("prompt_mismatches", prompt_mismatches),
        ("missing_ttft", missing_ttft),
        ("cache_inconsistent", cache_inconsistent),
    ):
        if count:
            reason_parts.append(f"{name}={count}")

    session_speeds = [session["output_speed_tok_s"] for session in sessions]
    session_walls = [session["wall_s"] for session in sessions]
    total_wall = sum(session_walls)
    total_scored = sum(session["scored_output_tokens"] for session in sessions)
    valid_scored = sum(
        session["scored_output_tokens"] for session in sessions if session["valid"]
    )
    ttfts = [row["ttft_s"] * 1000 for row in rows if _turn_valid(row)]

    cache_sessions = [
        session for session in sessions if session["cache_hit_fraction"] is not None
    ]
    pooled_cached = sum(session["cached_input_tokens"] for session in cache_sessions)
    pooled_prompt = sum(session["prompt_tokens"] for session in cache_sessions)

    known_costs = [
        session["cost_usd"] for session in sessions if session["cost_usd"] is not None
    ]
    if _prices_unset(prices):
        cost_status = "UNPRICED"
    elif len(known_costs) == len(sessions):
        cost_status = "MEASURED"
    else:
        cost_status = "PARTIAL"

    summary = {
        "run_id": run_id,
        "mode": mode,
        "verification": verification,
        "concurrency": parallelism,
        "sessions": len(sessions),
        "turns_total": total_turns,
        "turns_attempted": attempted_turns,
        "turns_valid": valid_turns,
        "failed_turns": failed_turns,
        "skipped_turns": total_turns - attempted_turns,
        "valid_sessions": valid_sessions,
        "failed_sessions": len(sessions) - valid_sessions,
        "aborted_sessions": aborted_sessions,
        "errors": errors,
        "aborted_turns": aborted_turns,
        "missing_usage": missing_usage,
        "shape_misses": shape_misses,
        "prompt_mismatches": prompt_mismatches,
        "missing_ttft": missing_ttft,
        "cache_inconsistent": cache_inconsistent,
        "error_rate": errors / attempted_turns if attempted_turns else None,
        "endpoint_error_rate": (
            (len(sessions) - valid_sessions) / len(sessions) if sessions else None
        ),
        "failure_reason": ",".join(reason_parts) or None,
        "metrics_status": "ABORTED" if aborted_run else "MEASURED",
        "stop_reason": stop_reason,
        "output_speed_tok_s_p50": percentile(session_speeds, 50),
        "output_speed_tok_s_p90": percentile(session_speeds, 90),
        "output_speed_tok_s_pooled": (
            valid_scored / total_wall if total_wall > 0 else None
        ),
        "time_per_session_s_p50": percentile(session_walls, 50),
        "time_per_session_s_p90": percentile(session_walls, 90),
        "ttft_ms_p50": percentile(ttfts, 50),
        "ttft_ms_p90": percentile(ttfts, 90),
        "ttft_turns": len(ttfts),
        "prompt_tokens": sum(session["prompt_tokens"] for session in sessions),
        "cached_input_tokens": sum(
            session["cached_input_tokens"] for session in sessions
        ),
        "uncached_input_tokens": (
            sum(session["uncached_input_tokens"] for session in sessions)
            if all(
                session["uncached_input_tokens"] is not None
                for session in sessions
                if session["turns_attempted"]
            )
            and any(session["turns_attempted"] for session in sessions)
            else None
        ),
        "output_tokens": sum(session["output_tokens"] for session in sessions),
        "scored_output_tokens": total_scored,
        "valid_session_output_tokens": valid_scored,
        "usage_complete_sessions": sum(
            session["usage_complete"] for session in sessions
        ),
        "cache_reporting_sessions": len(cache_sessions),
        "cache_reporting_turns": sum(
            row["cached_tokens"] is not None and row["prompt_tokens"] is not None
            for row in rows
        ),
        "cache_hit_fraction": (
            pooled_cached / pooled_prompt if pooled_prompt else None
        ),
        "cache_hit_fraction_p50": percentile(
            [session["cache_hit_fraction"] for session in cache_sessions], 50
        ),
        "cache_hit_fraction_p90": percentile(
            [session["cache_hit_fraction"] for session in cache_sessions], 90
        ),
        "cache_status": (
            "MEASURED"
            if cache_sessions
            else "NOT-AA reason=server did not report cached tokens for every session"
        ),
        "price_profile": price_profile,
        "price_input_per_mtok": prices.get("input"),
        "price_cached_input_per_mtok": prices.get("cached_input"),
        "price_output_per_mtok": prices.get("output"),
        "price_cache_write_per_mtok": None,
        "price_cache_write_status": "UNKNOWN",
        "cost_status": cost_status,
        "cost_sessions_priced": len(known_costs),
        "cost_usd_total": sum(known_costs) if known_costs else None,
        "cost_per_session_usd_p50": percentile(known_costs, 50),
        "cost_per_session_usd_p90": percentile(known_costs, 90),
    }
    return summary


def dry_run_lines(sessions: list[dict], concurrency: int, mode: str) -> list[str]:
    lines = []
    total_input = total_new = total_output = 0
    for session in sessions:
        input_tokens = sum(turn["input_tokens"] for turn in session["turns"])
        new_tokens = sum(
            turn["input_tokens"] - turn["prefix_shared_tokens"]
            for turn in session["turns"]
        )
        output_tokens = sum(turn["replay_max_tokens"] for turn in session["turns"])
        total_input += input_tokens
        total_new += new_tokens
        total_output += output_tokens
        lines.append(
            f"PLAN: session={session['session_id']} "
            f"turns={len(session['turns'])} input={input_tokens} "
            f"new_input={new_tokens} output={output_tokens}"
        )
    lines.append(
        f"AA-V3: replay plan sessions={len(sessions)} "
        f"turns={sum(len(session['turns']) for session in sessions)} "
        f"input_tokens={total_input} new_input_tokens={total_new} "
        f"output_tokens={total_output} concurrency={concurrency} mode={mode} "
        "NOT-RUN(dry-run)"
    )
    return lines


def verdict_lines(summary: dict) -> list[str]:
    run = summary["run_id"]
    if summary["metrics_status"] == "ABORTED":
        return [
            (
                f"AA-V3: replay ABORTED reason={summary['stop_reason']} "
                f"sessions={summary['sessions']} "
                f"turns={summary['turns_attempted']}/{summary['turns_total']} "
                f"failed_sessions={summary['failed_sessions']} "
                f"errors={summary['errors']} outputs written"
            )
        ]
    lines = [
        (
            f"AA-V3: replay output_speed_tok_s "
            f"p50={_fmt(summary['output_speed_tok_s_p50'])} "
            f"p90={_fmt(summary['output_speed_tok_s_p90'])} "
            f"pooled={_fmt(summary['output_speed_tok_s_pooled'])} "
            f"sessions={summary['valid_sessions']}/{summary['sessions']} "
            f"failed_sessions={summary['failed_sessions']} MEASURED(run={run})"
        ),
        (
            f"AA-V3: replay time_per_session_s "
            f"p50={_fmt(summary['time_per_session_s_p50'])} "
            f"p90={_fmt(summary['time_per_session_s_p90'])} "
            f"sessions={summary['valid_sessions']}/{summary['sessions']} "
            f"MEASURED(run={run})"
        ),
        (
            f"AA-V3: replay ttft_ms p50={_fmt(summary['ttft_ms_p50'])} "
            f"p90={_fmt(summary['ttft_ms_p90'])} "
            f"turns={summary['ttft_turns']}/{summary['turns_attempted']} "
            f"MEASURED(run={run})"
        ),
    ]
    if summary["cache_status"].startswith("NOT-AA"):
        cache_reason = summary["cache_status"].split("reason=", 1)[1]
        lines.append(f"AA-V3: replay cache_hit_fraction NOT-AA reason={cache_reason}")
    else:
        lines.append(
            f"AA-V3: replay cache_hit_fraction="
            f"{_fmt(summary['cache_hit_fraction'], 4)} "
            f"p50={_fmt(summary['cache_hit_fraction_p50'], 4)} "
            f"p90={_fmt(summary['cache_hit_fraction_p90'], 4)} "
            f"sessions={summary['cache_reporting_sessions']}/"
            f"{summary['sessions']} MEASURED(run={run})"
        )
    if summary["cost_status"] == "UNPRICED":
        lines.append(
            f"AA-V3: replay cost_per_session_usd UNPRICED "
            f"price_profile={summary['price_profile']}"
        )
    else:
        lines.append(
            f"AA-V3: replay cost_per_session_usd "
            f"p50={_money(summary['cost_per_session_usd_p50'])} "
            f"p90={_money(summary['cost_per_session_usd_p90'])} "
            f"total={_money(summary['cost_usd_total'])} "
            f"sessions={summary['cost_sessions_priced']}/{summary['sessions']} "
            f"status={summary['cost_status']} "
            f"price_profile={summary['price_profile']} MEASURED(run={run})"
        )
    lines.append(
        f"AA-V3: replay endpoint_error_rate="
        f"{_fmt(summary['endpoint_error_rate'], 4)} "
        f"error_rate={_fmt(summary['error_rate'], 4)} "
        f"errors={summary['errors']} failed_turns={summary['failed_turns']} "
        f"turns={summary['turns_attempted']}/{summary['turns_total']} "
        f"failed_sessions={summary['failed_sessions']} MEASURED(run={run})"
    )
    return lines


def write_outputs(out_dir: Path, sessions: list[dict], summary: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    turns_path = out_dir / "turns.jsonl"
    with turns_path.open("w", encoding="utf-8") as handle:
        for session in sessions:
            for row in session["turns"]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out_dir / "sessions.jsonl").open("w", encoding="utf-8") as handle:
        for session in sessions:
            handle.write(json.dumps(session, ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8"
    )


def _placeholder_session(
    session: dict,
    session_index: int,
    mode: str,
    error: str,
    stop_reason: str | None,
) -> dict:
    return {
        "session_id": session["session_id"],
        "session_index": session_index,
        "traj_id": session["traj_id"],
        "mode": mode,
        "turns": [],
        "turns_total": len(session["turns"]),
        "turns_attempted": 0,
        "turns_valid": 0,
        "failed_turns": 0,
        "skipped_turns": len(session["turns"]),
        "wall_s": 0.0,
        "prompt_tokens": 0,
        "cached_input_tokens": 0,
        "uncached_input_tokens": None,
        "output_tokens": 0,
        "scored_output_tokens": 0,
        "output_speed_tok_s": 0.0,
        "cache_hit_fraction": None,
        "usage_complete": False,
        "cache_complete": False,
        "cost_usd": None,
        "cost_status": "UNKNOWN(not_run)",
        "cost_partial": True,
        "valid": False,
        "aborted": True,
        "stop_reason": stop_reason,
        "error": error,
    }


def _collect(
    future,
    futures: dict,
    results: dict[int, dict],
    sessions: list[dict],
    mode: str,
) -> None:
    index = futures[future]
    try:
        results[index] = future.result()
    except Exception as exc:  # one broken session must not lose the outputs
        results[index] = _placeholder_session(
            sessions[index],
            index,
            mode,
            f"{type(exc).__name__}: {exc}",
            None,
        )


def resolve_prices(args) -> dict:
    profile = PRICE_PROFILES[args.price_profile]
    prices = {
        "input": profile["input"],
        "cached_input": profile["cached_input"],
        "output": profile["output"],
        "cache_write": profile["cache_write"],
    }
    for name, value in (
        ("input", args.price_input_per_mtok),
        ("cached_input", args.price_cached_input_per_mtok),
        ("output", args.price_output_per_mtok),
    ):
        if value is not None:
            prices[name] = value
    return prices


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACES)
    parser.add_argument("--histories", type=Path, default=DEFAULT_HISTORIES)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="trace sidecar; defaults to <traces>.manifest.json when present",
    )
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--encoder", type=Path, default=DEFAULT_ENCODER)
    parser.add_argument("--mode", choices=MODES, default="closed-loop")
    parser.add_argument("--url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--sessions", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--deadline-min", type=float, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--price-profile",
        choices=sorted(PRICE_PROFILES),
        default="deepseek-v4.1-flash-1017",
    )
    parser.add_argument("--price-input-per-mtok", type=float, default=None)
    parser.add_argument("--price-cached-input-per-mtok", type=float, default=None)
    parser.add_argument("--price-output-per-mtok", type=float, default=None)
    args = parser.parse_args(argv)

    if args.concurrency < 1:
        raise ReplayError("--concurrency must be >= 1")
    if args.timeout < 1:
        raise ReplayError("--timeout must be >= 1")
    if args.deadline_min is not None and args.deadline_min <= 0:
        raise ReplayError("--deadline-min must be > 0")
    if not args.no_verify and not args.dry_run and args.tokenizer is None:
        raise ReplayError("--tokenizer is required unless --no-verify or --dry-run")

    sessions = load_traces(args.traces)
    if args.sessions is not None:
        sessions = sessions[: args.sessions]
    if not sessions:
        raise ReplayError("--sessions selected no sessions")
    histories = load_histories(args.histories)
    manifest = args.manifest
    if manifest is None:
        candidate = args.traces.with_suffix(".manifest.json")
        manifest = candidate if candidate.exists() else None
    pins = check_pins(args.traces, sessions, args.histories, args.tokenizer, manifest)

    run_started = time.monotonic()
    deadline = None
    if args.deadline_min is not None:
        deadline = run_started + args.deadline_min * 60.0
    stop_event = threading.Event()
    stop_reason: dict[str, str | None] = {"value": None}

    def _on_sigint(_signum, _frame) -> None:
        if stop_reason["value"] is None:
            stop_reason["value"] = "sigint"
        stop_event.set()

    previous_sigint = signal.signal(signal.SIGINT, _on_sigint)
    try:
        verification = "SKIPPED"
        if args.tokenizer is not None and not args.no_verify:
            verify_turns(
                sessions,
                histories,
                load_tokenizer(args.tokenizer),
                load_encoder(args.encoder.resolve()),
                args.mode,
                stop_event,
            )
            if stop_event.is_set():
                verification = "ABORTED"
            else:
                verification = (
                    "PASS" if args.mode == "open-loop" else "PASS(first-turn)"
                )
        print(
            f"REPLAY-LOAD: sessions={len(sessions)} "
            f"turns={sum(len(session['turns']) for session in sessions)} "
            f"mode={args.mode} trace_sha256={pins['trace_sha256'][:16]} "
            f"histories_sha256={pins['histories_sha256'][:16]} "
            f"verification={verification}",
            flush=True,
        )

        if args.dry_run:
            for line in dry_run_lines(sessions, args.concurrency, args.mode):
                print(line)
            return 1 if stop_event.is_set() else 0

        if args.url is None or args.model is None or args.out is None:
            raise ReplayError("--url, --model and --out are required for a replay")
        url, model, out = args.url, args.model, args.out
        prices = resolve_prices(args)
        run_id = args.run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())

        if deadline is not None and time.monotonic() >= deadline:
            stop_reason["value"] = "deadline"
            stop_event.set()

        results: dict[int, dict] = {}
        if not stop_event.is_set():
            pool = ThreadPoolExecutor(max_workers=args.concurrency)
            try:
                futures = {
                    pool.submit(
                        replay_session,
                        session,
                        index,
                        histories,
                        url,
                        model,
                        args.timeout,
                        args.mode,
                        prices,
                        stop_event,
                        deadline,
                    ): index
                    for index, session in enumerate(sessions)
                }
                pending = set(futures)
                while pending:
                    if deadline is not None and time.monotonic() >= deadline:
                        if stop_reason["value"] is None:
                            stop_reason["value"] = "deadline"
                        stop_event.set()
                    if stop_event.is_set():
                        break
                    done, pending = wait(
                        pending, timeout=0.2, return_when=FIRST_COMPLETED
                    )
                    for future in done:
                        _collect(future, futures, results, sessions, args.mode)
                if stop_event.is_set() and pending:
                    done, _ = wait(pending, timeout=2.0)
                    for future in done:
                        _collect(future, futures, results, sessions, args.mode)
                for future in futures:
                    future.cancel()
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

        for index, session in enumerate(sessions):
            results.setdefault(
                index,
                _placeholder_session(
                    session,
                    index,
                    args.mode,
                    "Aborted: run stopped before this session finished",
                    stop_reason["value"] or "stopped",
                ),
            )
        ordered = [results[index] for index in range(len(sessions))]
        aborted_run = stop_event.is_set()
        if not aborted_run:
            for session in ordered:
                if session["aborted"]:
                    aborted_run = True
                    if stop_reason["value"] is None:
                        stop_reason["value"] = session["stop_reason"] or "aborted"
                    break
        summary = summarize(
            ordered,
            run_id,
            verification,
            args.concurrency,
            args.mode,
            prices,
            args.price_profile,
            aborted_run,
            stop_reason["value"],
        )
        summary.update(
            {
                "trace_sha256": pins["trace_sha256"],
                "histories_sha256": pins["histories_sha256"],
            }
        )
        write_outputs(out, ordered, summary)
        for line in verdict_lines(summary):
            print(line)
        print(f"REPLAY-DONE: out={out} run={run_id}")
        return 1 if aborted_run else 0
    finally:
        signal.signal(signal.SIGINT, previous_sigint)


if __name__ == "__main__":
    sys.exit(main())
