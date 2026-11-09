# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build multi-turn agentic speed traces from the pinned SWE-smith corpus.

Each output line is one recorded session. Its turns are the assistant messages the
existing real-load selection already admitted, in message order. A turn's input is the
full message prefix before that assistant message, `histories[traj_id][:message_index]`;
the turn records the prefix token count and SHA256, the recorded output length, and the
tokens the prefix shares with the previous turn's prefix.

The message text is not duplicated here: `histories.json.gz` (SHA256-pinned below and in
the real-load manifest) is the single copy. A replay client slices that archive with
`traj_id` and `message_index`.

The recorded output length pins `max_tokens` with `ignore_eos=True`, so the amount of
work does not depend on what the model says: `replay_max_tokens` equals the recorded
length. `acceptance_max_tokens` additionally applies the existing real-load cap of 1024
for the acceptance hook.

Every advertised count is asserted against the frozen selection. A mismatch fails the
build instead of emitting a trace that disagrees with the corpus.

    .venv/bin/python tools/benchsuite/build/build_agentic_traces.py \\
        --tokenizer ~/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "superinfer/reports/data/real-load"
DEFAULT_HISTORIES = DATA_DIR / "histories.json.gz"
DEFAULT_SELECTION = DATA_DIR / "manifest.json"
DEFAULT_ENCODER = REPO_ROOT / "vllm/tokenizers/deepseek_v41_encoding.py"
DEFAULT_OUTPUT = REPO_ROOT / "tools/benchsuite/data/agentic-traces.jsonl"
DEFAULT_REPORT = REPO_ROOT / "tools/benchsuite/data/agentic-traces.md"
OUTPUT_CAP = 1024
AA_V5_OUTPUT_TOKENS_PER_TASK_P50 = 59_000
INPUT_BAND_EDGES = (0, 16384, 32768, 65536, 100000, 131072, 200000, 262145)
OUTPUT_BAND_EDGES = (0, 32, 128, 512, 1024, 4096, 16385)


class TraceError(RuntimeError):
    """The corpus, encoder, tokenizer and frozen selection do not agree."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_path(path: Path) -> str:
    """Repo-relative when possible, absolute otherwise."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path.resolve())


def load_tokenizer(path: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


def load_encoder(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("agentic_native_encoder", path)
    if spec is None or spec.loader is None:
        raise TraceError(f"cannot import encoder from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encode_ids(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False).ids


def render_prefix(encoder: ModuleType, messages: list[dict]) -> str:
    return encoder.encode_messages(
        messages, thinking_mode="thinking", reasoning_effort="high"
    )


def common_prefix_len(left: list[int], right: list[int]) -> int:
    """Number of leading token ids the two sequences share."""
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile; q is 0..100."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile of an empty sample")
    position = (len(ordered) - 1) * q / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def load_corpus(histories_path: Path, selection_path: Path) -> tuple[dict, dict]:
    with gzip.open(histories_path, "rt") as handle:
        histories = json.load(handle)
    selection = json.loads(selection_path.read_text())
    expected = selection["histories_sha256"]
    actual = sha256_file(histories_path)
    if actual != expected:
        raise TraceError(
            f"histories sha256 {actual} does not match manifest {expected}"
        )
    return histories, selection


def build_sessions(
    histories: dict,
    selection: dict,
    tokenizer,
    encoder: ModuleType,
    output_cap: int = OUTPUT_CAP,
) -> list[dict]:
    """Assemble one ordered turn list per selected trajectory."""
    by_trajectory: dict[str, list[dict]] = defaultdict(list)
    for request in selection["requests"]:
        by_trajectory[request["traj_id"]].append(request)

    sessions = []
    for traj_id in sorted(by_trajectory):
        requests = sorted(
            by_trajectory[traj_id], key=lambda request: request["message_index"]
        )
        source = histories[traj_id]
        turns = []
        previous_ids: list[int] | None = None
        input_total = new_input_total = shared_total = 0
        output_total = replay_output_total = acceptance_output_total = 0

        for turn_index, request in enumerate(requests):
            message_index = request["message_index"]
            if not 0 < message_index < len(source):
                raise TraceError(f"{traj_id}: bad message_index {message_index}")
            target = source[message_index]
            if target["role"] != "assistant":
                raise TraceError(f"{traj_id}: turn {message_index} is not assistant")

            prompt = render_prefix(encoder, source[:message_index])
            token_ids = encode_ids(tokenizer, prompt)
            prompt_sha = sha256_bytes(prompt.encode())
            if len(token_ids) != request["isl"]:
                raise TraceError(
                    f"{traj_id}:m{message_index} input tokens "
                    f"{len(token_ids)} != frozen {request['isl']}"
                )
            if prompt_sha != request["prompt_sha256"]:
                raise TraceError(
                    f"{traj_id}:m{message_index} prompt sha256 "
                    f"{prompt_sha} != frozen {request['prompt_sha256']}"
                )
            output_tokens = len(encode_ids(tokenizer, target["content"]))
            if output_tokens != request["recorded_output_tokens"]:
                raise TraceError(
                    f"{traj_id}:m{message_index} output tokens "
                    f"{output_tokens} != frozen {request['recorded_output_tokens']}"
                )

            shared = (
                common_prefix_len(previous_ids, token_ids)
                if previous_ids is not None
                else 0
            )
            turns.append(
                {
                    "turn": turn_index,
                    "message_index": message_index,
                    "input_tokens": len(token_ids),
                    "input_sha256": prompt_sha,
                    "output_tokens": output_tokens,
                    "replay_max_tokens": output_tokens,
                    "acceptance_max_tokens": min(output_cap, output_tokens),
                    "prefix_shared_tokens": shared,
                    "prefix_shared_fraction": round(shared / len(token_ids), 6),
                }
            )
            input_total += len(token_ids)
            new_input_total += len(token_ids) - shared
            shared_total += shared
            output_total += output_tokens
            replay_output_total += output_tokens
            acceptance_output_total += min(output_cap, output_tokens)
            previous_ids = token_ids

        sessions.append(
            {
                "session_id": f"swe-smith:{traj_id}",
                "traj_id": traj_id,
                "turns": turns,
                "totals": {
                    "turns": len(turns),
                    "input_tokens": input_total,
                    "new_input_tokens": new_input_total,
                    "prefix_shared_tokens": shared_total,
                    "output_tokens": output_total,
                    "replay_output_tokens": replay_output_total,
                    "acceptance_output_tokens": acceptance_output_total,
                    "processed_tokens": input_total + output_total,
                },
            }
        )
    return sessions


def summarize(sessions: list[dict]) -> dict:
    turns_per_session = [session["totals"]["turns"] for session in sessions]
    input_per_turn = [
        turn["input_tokens"] for session in sessions for turn in session["turns"]
    ]
    output_per_turn = [
        turn["output_tokens"] for session in sessions for turn in session["turns"]
    ]
    shared_per_turn = [
        turn["prefix_shared_tokens"]
        for session in sessions
        for turn in session["turns"]
    ]
    input_per_session = [session["totals"]["input_tokens"] for session in sessions]
    new_input_per_session = [
        session["totals"]["new_input_tokens"] for session in sessions
    ]
    output_per_session = [session["totals"]["output_tokens"] for session in sessions]
    replay_output_per_session = [
        session["totals"]["replay_output_tokens"] for session in sessions
    ]
    acceptance_output_per_session = [
        session["totals"]["acceptance_output_tokens"] for session in sessions
    ]
    processed_per_session = [
        session["totals"]["processed_tokens"] for session in sessions
    ]
    total_input = sum(input_per_turn)
    total_shared = sum(shared_per_turn)

    def block(values: list[float]) -> dict:
        return {
            "min": int(min(values)),
            "p50": percentile(values, 50),
            "p90": percentile(values, 90),
            "max": int(max(values)),
            "sum": int(sum(values)),
        }

    return {
        "sessions": len(sessions),
        "turns": len(input_per_turn),
        "turns_per_session": block(turns_per_session),
        "input_tokens_per_turn": block(input_per_turn),
        "output_tokens_per_turn": block(output_per_turn),
        "input_tokens_per_session": block(input_per_session),
        "new_input_tokens_per_session": block(new_input_per_session),
        "output_tokens_per_session": block(output_per_session),
        "replay_output_tokens_per_session": block(replay_output_per_session),
        "acceptance_output_tokens_per_session": block(acceptance_output_per_session),
        "processed_tokens_per_session": block(processed_per_session),
        "input_token_bands": band_counts(input_per_turn, INPUT_BAND_EDGES),
        "output_token_bands": band_counts(output_per_turn, OUTPUT_BAND_EDGES),
        "prefix_shared_tokens": total_shared,
        "prefix_reuse_fraction": total_shared / total_input if total_input else 0.0,
        "prefix_reuse_fraction_per_session_p50": percentile(
            [
                (total - new) / total if total else 0.0
                for total, new in zip(input_per_session, new_input_per_session)
            ],
            50,
        ),
    }


def band_counts(values: list[int], edges: tuple[int, ...]) -> dict[str, int]:
    """Count values in [edges[i], edges[i+1]) bands; the last edge is exclusive."""
    return {
        f"{edges[i]:,}-{edges[i + 1] - 1:,}": sum(
            edges[i] <= value < edges[i + 1] for value in values
        )
        for i in range(len(edges) - 1)
    }


def _fmt(value: float) -> str:
    return f"{value:,.0f}"


def _bands(counts: dict[str, int]) -> str:
    return ", ".join(f"{band}: {count}" for band, count in counts.items())


def _row(label: str, cells: list[str]) -> str:
    return "| " + label + " | " + " | ".join(cells) + " |"


def _stats_row(label: str, block: dict) -> str:
    return _row(
        label,
        [
            _fmt(block["min"]),
            _fmt(block["p50"]),
            _fmt(block["p90"]),
            _fmt(block["max"]),
            _fmt(block["sum"]),
        ],
    )


def render_report(stats: dict, meta: dict) -> str:
    turns = stats["turns_per_session"]
    inp = stats["input_tokens_per_turn"]
    out = stats["output_tokens_per_turn"]
    sess_in = stats["input_tokens_per_session"]
    sess_new = stats["new_input_tokens_per_session"]
    sess_out = stats["output_tokens_per_session"]
    sess_replay = stats["replay_output_tokens_per_session"]
    sess_accept = stats["acceptance_output_tokens_per_session"]
    sess_proc = stats["processed_tokens_per_session"]
    reuse = stats["prefix_reuse_fraction"]
    aa = AA_V5_OUTPUT_TOKENS_PER_TASK_P50
    ratio = aa / sess_out["p50"] if sess_out["p50"] else float("inf")

    provenance = "\n".join(
        [
            _row("Input", ["SHA256"]),
            _row("---", ["---"]),
            _row(
                f"`histories.json.gz` ({stats['sessions']} histories, MIT; "
                f"{meta['messages']:,} messages through the last turn)",
                [f"`{meta['histories_sha256']}`"],
            ),
            _row(
                "frozen selection `manifest.json`",
                [f"`{meta['selection_sha256']}`"],
            ),
            _row(
                f"tokenizer (`{meta['tokenizer_name']}`)",
                [f"`{meta['tokenizer_sha256']}`"],
            ),
            _row(
                f"native encoder (`{meta['encoder_name']}`)",
                [f"`{meta['encoder_sha256']}`"],
            ),
            _row(
                f"**output `agentic-traces.jsonl`** ({meta['output_bytes']:,} bytes)",
                [f"**`{meta['output_sha256']}`**"],
            ),
        ]
    )
    shape = "\n".join(
        [
            _row("Quantity", ["min", "p50", "p90", "max", "sum"]),
            _row("---", ["---:"] * 5),
            _stats_row(f"Turns per session ({stats['sessions']} sessions)", turns),
            _stats_row(f"Input tokens per turn ({stats['turns']} turns)", inp),
            _stats_row("Output tokens per turn (recorded)", out),
            _stats_row("Input tokens per session (all turns)", sess_in),
            _stats_row("New input tokens per session (minus prefix reuse)", sess_new),
            _stats_row("Output tokens per session (recorded)", sess_out),
            _stats_row("Replay output per session (recorded length)", sess_replay),
            _stats_row("Acceptance output per session (1024 cap)", sess_accept),
            _stats_row("Processed tokens per session (input + output)", sess_proc),
        ]
    )
    comparison = "\n".join(
        [
            _row("Quantity", ["Tokens per session"]),
            _row("---", ["---:"]),
            _row("Our recorded output, p50", [_fmt(sess_out["p50"])]),
            _row("Our recorded output, p90", [_fmt(sess_out["p90"])]),
            _row("Our recorded output, max", [_fmt(sess_out["max"])]),
            _row(
                "AA performance benchmark v5, median output per agentic task",
                [f"{aa:,}"],
            ),
            _row("Ratio, AA median / our p50", [f"{ratio:,.1f}x"]),
        ]
    )

    return f"""# Agentic speed traces: SWE-smith sessions

**What this is.** Recorded SWE-smith agent trajectories (generated bug tasks), replayed
as multi-turn sessions. These are CPU-counted corpus facts, not serving measurements.
They describe the *shape* of the workload; they say nothing about model speed or
accuracy.

**What this is not.** Live traffic, an AA headline, or a task-success benchmark. The
selection is length-stratified (long-context tail first), not a traffic-frequency
sample. Never execute commands embedded in the corpus.

## Provenance

{provenance}

Dataset `SWE-bench/SWE-smith-trajectories` at revision
`08e109b4a59eaeebf80e4675cd125d42e7ac99a4`, MIT dataset card. The encoder reproduces
all {stats["turns"]} frozen prompt hashes and input token counts; the build fails
closed otherwise. The manifest pins a different encoder file revision
(`{meta["selection_encoder_sha256"]}`); the in-repo file is used because it
reproduces that revision's framing exactly on this corpus.

## Corpus shape

{shape}

Percentiles are linear-interpolated over the {stats["sessions"]} sessions or
{stats["turns"]} turns. "Input" is the native V4.1 framing of the full message prefix,
tokenized with the pinned tokenizer. "Output" is the recorded assistant message content.

Input-token bands across turns: {_bands(stats["input_token_bands"])}.

Output-token bands across turns: {_bands(stats["output_token_bands"])}.

## Prefix reuse

A turn's input is the previous turn's input plus the intervening messages. Across all
{stats["turns"]} turns, **{reuse:.1%} of input tokens are shared with the previous
turn's input** ({_fmt(stats["prefix_shared_tokens"])} of {_fmt(inp["sum"])} tokens).
The remaining {_fmt(sess_new["sum"])} tokens are the actual new prefill work when
adjacent turns keep their prefix in cache. Turn 1 of each session has no earlier
turn, so it is never shared.

Per session, the median prefix reuse is
{stats["prefix_reuse_fraction_per_session_p50"]:.1%} of input tokens. This is an upper
bound on cacheability: it assumes the previous turn's prefix is still resident, with
no eviction. It does **not** count the previous turn's generated output, because a
replay cannot know that the model will generate the recorded text.

## Comparison with AA's agentic output volume

{comparison}

AA reports a median of {aa:,} output tokens per task for its multi-turn agentic
workload. These SWE-smith sessions are far shorter: even our longest session
({_fmt(sess_out["max"])} output tokens) is about {sess_out["max"] / aa:.2f}x AA's
median. **Do not read a time per session from this corpus as an AA-comparable
number.** It measures per-turn speed and prefix reuse on real long-context agent
histories; AA's agentic task duration is a different, much larger workload. The
corpus also has {meta["single_turn_sessions"]} single-turn session(s), which carry no
multi-turn behavior.

The speed replay uses the recorded output length (`replay_max_tokens`). The existing
acceptance hook additionally caps a turn at 1024 output tokens
(`acceptance_max_tokens`), which lowers the total from
{_fmt(sess_replay["sum"])} to {_fmt(sess_accept["sum"])} tokens;
{meta["capped_turns"]} of {stats["turns"]} turns exceed the cap. The uncapped length
is the work definition for these traces.

## Files and reproduce

- `agentic-traces.jsonl` — one session per line; each turn's input is
  `histories[traj_id][:message_index]`, and `messages_source` names the pinned archive.
- `agentic-traces.manifest.json` — input and output SHA256 pins, counts,
  replay fields.
- `agentic-traces-replay.md` — the replay loop, per-turn metrics, and
  fail-closed checks.

```bash
.venv/bin/python tools/benchsuite/build/build_agentic_traces.py \\
    --tokenizer ~/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json
```

The build re-renders every turn, asserts each frozen input count, prompt SHA256 and
recorded output length, and fails closed on any mismatch. It does not need a GPU.
"""


def write_jsonl(sessions: list[dict], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(
        json.dumps(session, ensure_ascii=False, separators=(",", ":")) + "\n"
        for session in sessions
    )
    path.write_bytes(body.encode())
    return sha256_bytes(body.encode())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histories", type=Path, default=DEFAULT_HISTORIES)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, default=DEFAULT_ENCODER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args(argv)

    histories_path = args.histories.resolve()
    selection_path = args.selection.resolve()
    histories, selection = load_corpus(histories_path, selection_path)
    tokenizer = load_tokenizer(args.tokenizer)
    encoder = load_encoder(args.encoder.resolve())

    histories_sha = sha256_file(histories_path)
    selection_sha = sha256_file(selection_path)
    encoder_sha = sha256_file(args.encoder.resolve())
    tokenizer_sha = sha256_file(args.tokenizer)
    if tokenizer_sha != selection["tokenizer_sha256"]:
        raise TraceError(
            f"tokenizer sha256 {tokenizer_sha} does not match frozen "
            f"{selection['tokenizer_sha256']}"
        )

    sessions = build_sessions(histories, selection, tokenizer, encoder)
    messages_source = {"path": display_path(histories_path), "sha256": histories_sha}
    for session in sessions:
        session["messages_source"] = messages_source
    stats = summarize(sessions)
    output_sha = write_jsonl(sessions, args.output)
    output_bytes = args.output.stat().st_size

    message_count = 0
    by_traj: dict[str, list[dict]] = defaultdict(list)
    for request in selection["requests"]:
        by_traj[request["traj_id"]].append(request)
    for requests in by_traj.values():
        last = max(request["message_index"] for request in requests)
        message_count += last + 1

    meta = {
        "histories_sha256": histories_sha,
        "selection_sha256": selection_sha,
        "selection_encoder_sha256": selection["encoder_sha256"],
        "tokenizer_name": args.tokenizer.name,
        "tokenizer_sha256": tokenizer_sha,
        "encoder_name": display_path(args.encoder),
        "encoder_sha256": encoder_sha,
        "output_sha256": output_sha,
        "output_bytes": output_bytes,
        "messages": message_count,
        "capped_turns": sum(
            1
            for session in sessions
            for turn in session["turns"]
            if turn["output_tokens"] > OUTPUT_CAP
        ),
        "single_turn_sessions": sum(
            1 for session in sessions if session["totals"]["turns"] == 1
        ),
    }
    report = render_report(stats, meta)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report)

    manifest_path = args.manifest or args.output.with_suffix(".manifest.json")
    manifest = {
        "kind": "swe-smith-agentic-speed-traces",
        "version": 1,
        "label": (
            "recorded SWE-smith agent trajectories replayed as multi-turn sessions "
            "(generated tasks), not live traffic; no serving measurement"
        ),
        "dataset": selection["dataset"],
        "revision": selection["revision"],
        "license": selection["license"],
        "inputs": {
            "histories": {
                "path": display_path(histories_path),
                "sha256": histories_sha,
            },
            "selection": {
                "path": display_path(selection_path),
                "sha256": selection_sha,
            },
            "tokenizer": {
                "name": args.tokenizer.name,
                "sha256": tokenizer_sha,
            },
            "encoder": {
                "path": display_path(args.encoder),
                "sha256": encoder_sha,
            },
        },
        "output": {
            "path": display_path(args.output),
            "sha256": output_sha,
            "bytes": output_bytes,
            "sessions": stats["sessions"],
            "turns": stats["turns"],
        },
        "replay": {
            "turn_input": "histories[traj_id][:message_index]",
            "max_tokens_field": "replay_max_tokens",
            "max_tokens_definition": "recorded assistant output length",
            "acceptance_max_tokens_field": "acceptance_max_tokens",
            "acceptance_output_cap": OUTPUT_CAP,
            "ignore_eos": True,
            "counts_verified_against": "selection manifest isl, prompt_sha256, "
            "recorded_output_tokens",
        },
        "prefix_shared_tokens": (
            "exact common token prefix of this turn's rendered input and the previous "
            "turn's rendered input; 0 for the first turn"
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")

    for name in (
        "sessions",
        "turns",
        "turns_per_session",
        "input_tokens_per_turn",
        "output_tokens_per_turn",
        "input_tokens_per_session",
        "output_tokens_per_session",
        "replay_output_tokens_per_session",
        "acceptance_output_tokens_per_session",
        "processed_tokens_per_session",
        "prefix_shared_tokens",
        "prefix_reuse_fraction",
        "prefix_reuse_fraction_per_session_p50",
    ):
        print(f"AGENTIC-TRACE: {name}={json.dumps(stats[name])}")
    print(
        f"AGENTIC-TRACE: output={args.output} sha256={output_sha} "
        f"bytes={output_bytes} manifest={manifest_path} report={args.report}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
