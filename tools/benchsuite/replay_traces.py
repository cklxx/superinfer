# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay the agentic speed traces against an OpenAI-compatible chat endpoint.

For every session the client sends turn `k` only after turn `k-1` has finished, with
the recorded message prefix, `max_tokens=replay_max_tokens`, `ignore_eos=true`,
streaming and temperature 0. Sessions run concurrently; turns inside a session never do.

Per turn it records TTFT, wall time, usage, cached prompt tokens and finish reason. It
never guesses a missing usage: a turn without usage is invalid, not zero. A turn whose
`completion_tokens` differs from `replay_max_tokens` is a shape miss, following the
sweep's NOT-AA rule. A turn whose `prompt_tokens` differs from the trace's
`input_tokens` means the server rendered a different prefix and is also invalid.

The replay prints AA-v3 lines. `MEASURED(run=<id>)` means every contributing turn was
valid. If any turn is a shape miss, has missing usage, has missing TTFT, errored, or
mismatched its prompt, every aggregate metric — output speed, time per session, TTFT and
cache-hit fraction — prints `NOT-AA` with the reason, because the aggregate would mix
turns that answered a different output length. Per-turn rows keep their own TTFT and
wall value for inspection. A malformed stream or an incomplete read is recorded as that
turn's error and the session continues, so one bad turn does not abort the run or lose
the outputs. The cache-hit fraction prints `NOT-AA` when the server reports no cached
prompt tokens.

Input verification: by default every turn is re-rendered with the pinned native encoder
and tokenizer, and `input_tokens` / `input_sha256` are checked before any request is
sent, so the measured run cannot silently replay a different prefix. `--no-verify`
skips the render check and marks the run `verification=SKIPPED`; the archive and trace
SHA256 pins are still checked.

    .venv/bin/python tools/benchsuite/replay_traces.py \
        --url http://127.0.0.1:8000 --model deepseek-ai/DeepSeek-V4.1-Flash \
        --tokenizer ~/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json \
        --out /data/tmp/agentic-replay --concurrency 1
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import IncompleteRead
from pathlib import Path
from types import ModuleType

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sse_delta import delta_has_output  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACES = REPO_ROOT / "tools/benchsuite/data/agentic-traces.jsonl"
DEFAULT_HISTORIES = REPO_ROOT / "superinfer/reports/data/real-load/histories.json.gz"
DEFAULT_ENCODER = REPO_ROOT / "vllm/tokenizers/deepseek_v41_encoding.py"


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
) -> None:
    """Re-render every turn and fail closed on any count or hash mismatch."""
    total = sum(len(session["turns"]) for session in sessions)
    checked = 0
    for session in sessions:
        source = histories[session["traj_id"]]
        for turn in session["turns"]:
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
    print(f"VERIFY PASS: turns={total}", flush=True)


def stream_turn(
    url: str, model: str, messages: list[dict], max_tokens: int, timeout_s: int
) -> dict:
    """Send one streamed turn and return the measured fields; never guess usage."""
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
                    if delta_has_output(choice.get("delta") or {}):
                        now = time.monotonic()
                        if first_token is None:
                            first_token = now
                        last_token = now
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        TimeoutError,
        OSError,
    ) as exc:
        error = f"{type(exc).__name__}: {exc}"
    ended = time.monotonic()

    prompt_tokens = completion_tokens = cached_tokens = None
    if usage is not None:
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        details = usage.get("prompt_tokens_details") or {}
        if isinstance(details, dict):
            cached_tokens = details.get("cached_tokens")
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
    }


def replay_session(
    session: dict,
    session_index: int,
    histories: dict,
    url: str,
    model: str,
    timeout_s: int,
) -> dict:
    """Replay one session's turns strictly in order; never pipeline turns."""
    messages = histories[session["traj_id"]]
    rows = []
    for turn in session["turns"]:
        try:
            measured = stream_turn(
                url,
                model,
                messages[: turn["message_index"]],
                turn["replay_max_tokens"],
                timeout_s,
            )
        except (ReplayError, IncompleteRead) as exc:
            error = f"{type(exc).__name__}: {exc}"
            rows.append(
                {
                    "session_id": session["session_id"],
                    "session_index": session_index,
                    "traj_id": session["traj_id"],
                    "turn": turn["turn"],
                    "message_index": turn["message_index"],
                    "input_tokens": turn["input_tokens"],
                    "replay_max_tokens": turn["replay_max_tokens"],
                    "ttft_s": None,
                    "wall_s": None,
                    "request_s": None,
                    "usage": None,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "cached_tokens": None,
                    "finish_reason": None,
                    "shape_ok": None,
                    "prompt_ok": None,
                    "error": error,
                }
            )
            print(
                f"REPLAY-ERROR: session={session['session_id']} "
                f"turn={turn['turn']} {error}",
                flush=True,
            )
            continue
        completion_tokens = measured["completion_tokens"]
        prompt_tokens = measured["prompt_tokens"]
        shape_ok = (
            None
            if completion_tokens is None
            else completion_tokens == turn["replay_max_tokens"]
        )
        prompt_ok = (
            None if prompt_tokens is None else prompt_tokens == turn["input_tokens"]
        )
        rows.append(
            {
                "session_id": session["session_id"],
                "session_index": session_index,
                "traj_id": session["traj_id"],
                "turn": turn["turn"],
                "message_index": turn["message_index"],
                "input_tokens": turn["input_tokens"],
                "replay_max_tokens": turn["replay_max_tokens"],
                **measured,
                "shape_ok": shape_ok,
                "prompt_ok": prompt_ok,
            }
        )
        ttft_ms = (
            "n/a" if measured["ttft_s"] is None else round(measured["ttft_s"] * 1000, 2)
        )
        print(
            f"REPLAY: session={session['session_id']} turn={turn['turn']} "
            f"ttft_ms={ttft_ms} "
            f"wall_ms={round(measured['request_s'] * 1000, 2)} "
            f"out={completion_tokens} shape_ok={shape_ok}",
            flush=True,
        )
    completion = [row["completion_tokens"] for row in rows if row["completion_tokens"]]
    wall = sum(row["wall_s"] for row in rows if row["wall_s"] is not None)
    return {
        "session_id": session["session_id"],
        "session_index": session_index,
        "traj_id": session["traj_id"],
        "turns": rows,
        "wall_s": wall,
        "output_tokens": sum(completion),
        "valid": all(_turn_valid(row) for row in rows),
    }


def _turn_valid(row: dict) -> bool:
    return (
        row["error"] is None
        and row["usage"] is not None
        and row["shape_ok"] is True
        and row["prompt_ok"] is not False
        and row["ttft_s"] is not None
        and row["wall_s"] is not None
    )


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


def summarize(
    sessions: list[dict], run_id: str, verification: str, parallelism: int
) -> dict:
    rows = [row for session in sessions for row in session["turns"]]
    errors = sum(row["error"] is not None for row in rows)
    missing_usage = sum(row["usage"] is None and row["error"] is None for row in rows)
    shape_misses = sum(row["shape_ok"] is False for row in rows)
    prompt_mismatches = sum(row["prompt_ok"] is False for row in rows)
    missing_ttft = sum(
        row["ttft_s"] is None and row["usage"] is not None for row in rows
    )
    valid_turns = [row for row in rows if _turn_valid(row)]
    valid_sessions = [session for session in sessions if session["valid"]]
    reason_parts = []
    for name, count in (
        ("errors", errors),
        ("missing_usage", missing_usage),
        ("shape_misses", shape_misses),
        ("prompt_mismatches", prompt_mismatches),
        ("missing_ttft", missing_ttft),
    ):
        if count:
            reason_parts.append(f"{name}={count}")
    reason = ",".join(reason_parts) or "no_valid_turns"

    summary = {
        "run_id": run_id,
        "verification": verification,
        "concurrency": parallelism,
        "sessions": len(sessions),
        "turns": len(rows),
        "valid_sessions": len(valid_sessions),
        "valid_turns": len(valid_turns),
        "errors": errors,
        "missing_usage": missing_usage,
        "shape_misses": shape_misses,
        "prompt_mismatches": prompt_mismatches,
        "missing_ttft": missing_ttft,
        "error_rate": errors / len(rows) if rows else None,
        "invalid_reason": None if not reason_parts else reason,
    }

    if errors or prompt_mismatches or not valid_turns:
        summary["metrics_status"] = f"NOT-AA reason={reason}"
        return summary

    session_speeds = [
        session["output_tokens"] / session["wall_s"]
        for session in valid_sessions
        if session["wall_s"] > 0
    ]
    session_walls = [session["wall_s"] for session in valid_sessions]
    ttfts = [row["ttft_s"] * 1000 for row in valid_turns]
    total_wall = sum(session_walls)
    total_tokens = sum(session["output_tokens"] for session in valid_sessions)
    summary.update(
        {
            "output_speed_tok_s_p50": percentile(session_speeds, 50),
            "output_speed_tok_s_p90": percentile(session_speeds, 90),
            "output_speed_tok_s_pooled": (
                total_tokens / total_wall if total_wall > 0 else None
            ),
            "time_per_session_s_p50": percentile(session_walls, 50),
            "time_per_session_s_p90": percentile(session_walls, 90),
            "ttft_ms_p50": percentile(ttfts, 50),
            "ttft_ms_p90": percentile(ttfts, 90),
        }
    )
    reporting = [
        row
        for row in valid_turns
        if row["cached_tokens"] is not None and row["prompt_tokens"]
    ]
    cached = sum(row["cached_tokens"] for row in reporting)
    prompted = sum(row["prompt_tokens"] for row in reporting)
    summary["cache_reporting_turns"] = len(reporting)
    summary["cache_hit_fraction"] = cached / prompted if prompted else None
    if not reporting:
        summary["cache_status"] = "NOT-AA reason=server did not report cached tokens"
    else:
        summary["cache_status"] = "MEASURED"
    if shape_misses or missing_usage or missing_ttft:
        summary["metrics_status"] = (
            f"NOT-AA reason={reason} (aggregate metrics suppressed)"
        )
    else:
        summary["metrics_status"] = "MEASURED"
    return summary


def dry_run_lines(sessions: list[dict], concurrency: int) -> list[str]:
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
        f"output_tokens={total_output} concurrency={concurrency} NOT-RUN(dry-run)"
    )
    return lines


def verdict_lines(summary: dict) -> list[str]:
    run = summary["run_id"]
    if summary["metrics_status"].startswith("NOT-AA"):
        reason = summary["metrics_status"].split("reason=", 1)[1].split(" ", 1)[0]
        return [
            f"AA-V3: replay output_speed_tok_s NOT-AA reason={reason}",
            f"AA-V3: replay time_per_session_s NOT-AA reason={reason}",
            f"AA-V3: replay ttft_ms NOT-AA reason={reason}",
            f"AA-V3: replay cache_hit_fraction NOT-AA reason={reason}",
            f"AA-V3: replay error_rate={_fmt(summary['error_rate'], 4)} "
            f"errors={summary['errors']} turns={summary['turns']} MEASURED(run={run})",
        ]
    lines = [
        f"AA-V3: replay output_speed_tok_s "
        f"p50={_fmt(summary['output_speed_tok_s_p50'])} "
        f"p90={_fmt(summary['output_speed_tok_s_p90'])} "
        f"pooled={_fmt(summary['output_speed_tok_s_pooled'])} "
        f"sessions={summary['valid_sessions']}/{summary['sessions']} "
        f"MEASURED(run={run})",
        f"AA-V3: replay time_per_session_s "
        f"p50={_fmt(summary['time_per_session_s_p50'])} "
        f"p90={_fmt(summary['time_per_session_s_p90'])} "
        f"sessions={summary['valid_sessions']}/{summary['sessions']} "
        f"MEASURED(run={run})",
        f"AA-V3: replay ttft_ms p50={_fmt(summary['ttft_ms_p50'])} "
        f"p90={_fmt(summary['ttft_ms_p90'])} "
        f"turns={summary['valid_turns']}/{summary['turns']} "
        f"MEASURED(run={run})",
    ]
    if summary["cache_status"].startswith("NOT-AA"):
        cache_reason = summary["cache_status"].split("reason=", 1)[1]
        lines.append(f"AA-V3: replay cache_hit_fraction NOT-AA reason={cache_reason}")
    else:
        lines.append(
            f"AA-V3: replay cache_hit_fraction="
            f"{_fmt(summary['cache_hit_fraction'], 4)} "
            f"reporting_turns={summary['cache_reporting_turns']}/{summary['turns']} "
            f"MEASURED(run={run})"
        )
    lines.append(
        f"AA-V3: replay error_rate={_fmt(summary['error_rate'], 4)} "
        f"errors={summary['errors']} turns={summary['turns']} MEASURED(run={run})"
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
    parser.add_argument("--url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--sessions", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.concurrency < 1:
        raise ReplayError("--concurrency must be >= 1")
    if not args.no_verify and not args.dry_run and args.tokenizer is None:
        raise ReplayError("--tokenizer is required unless --no-verify or --dry-run")

    sessions = load_traces(args.traces)
    if args.sessions is not None:
        sessions = sessions[: args.sessions]
    histories = load_histories(args.histories)
    manifest = args.manifest
    if manifest is None:
        candidate = args.traces.with_suffix(".manifest.json")
        manifest = candidate if candidate.exists() else None
    pins = check_pins(args.traces, sessions, args.histories, args.tokenizer, manifest)

    verification = "SKIPPED"
    if args.tokenizer is not None and not args.no_verify:
        verify_turns(
            sessions,
            histories,
            load_tokenizer(args.tokenizer),
            load_encoder(args.encoder.resolve()),
        )
        verification = "PASS"
    print(
        f"REPLAY-LOAD: sessions={len(sessions)} "
        f"turns={sum(len(session['turns']) for session in sessions)} "
        f"trace_sha256={pins['trace_sha256'][:16]} "
        f"histories_sha256={pins['histories_sha256'][:16]} "
        f"verification={verification}",
        flush=True,
    )

    if args.dry_run:
        for line in dry_run_lines(sessions, args.concurrency):
            print(line)
        return 0

    if args.url is None or args.model is None or args.out is None:
        raise ReplayError("--url, --model and --out are required for a replay")
    url, model, out = args.url, args.model, args.out
    run_id = args.run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    results = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(
                replay_session,
                session,
                index,
                histories,
                url,
                model,
                args.timeout,
            ): index
            for index, session in enumerate(sessions)
        }
        for future in as_completed(futures):
            index = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:  # one broken session must not lose the outputs
                session = sessions[index]
                results.append(
                    {
                        "session_id": session["session_id"],
                        "session_index": index,
                        "traj_id": session["traj_id"],
                        "turns": [],
                        "wall_s": 0.0,
                        "output_tokens": 0,
                        "valid": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    results.sort(key=lambda session: session["session_index"])
    summary = summarize(results, run_id, verification, args.concurrency)
    summary.update(
        {
            "trace_sha256": pins["trace_sha256"],
            "histories_sha256": pins["histories_sha256"],
            "concurrency": args.concurrency,
        }
    )
    write_outputs(out, results, summary)
    for line in verdict_lines(summary):
        print(line)
    print(f"REPLAY-DONE: out={out} run={run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
