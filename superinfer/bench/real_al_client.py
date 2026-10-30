# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real speculative acceptance on coding-agent content, against a running server.

Needs only the image's packages (runs under its python3 -I). Subcommands:

  snapshot URL FILE        save the server's spec-decode counters (/metrics)
  delta FILE_A FILE_B NAME print `REAL-AL: NAME ...` for the counters between two
                           snapshots (use around any load, e.g. agentx)
  run URL OUT NAME [--temperature T] [--seeds 0 1 2] [--max-tokens 1024]
                           send agent_prompts.py's conversations at concurrency
                           1 (streaming chat with tools, no ignore_eos), save
                           every output to OUT/NAME.jsonl and print REAL-AL with
                           the per-user decode tok/s. Each record keeps
                           prompt_token_ids and chunk_token_ids (the token ids
                           of each streamed chunk, via return_token_ids); a
                           chunk is one engine step unless the frontend merged
                           steps (CHUNKS line: tokens per chunk vs AL)

AL = 1 + accepted / drafts over the phase; per-position rates are accepted at
position i / drafts. The phase must be the server's only traffic.
"""

import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import regex as re

METRIC = re.compile(
    r"^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens|"
    r"accepted_tokens_per_pos)(?:_total)?(\{[^}]*\})? ([0-9.eE+-]+)$"
)


def snapshot(url: str) -> dict:
    text = urllib.request.urlopen(f"{url}/metrics", timeout=30).read().decode()
    counts: dict = {"pos": {}}
    for line in text.splitlines():
        m = METRIC.match(line)
        if not m:
            continue
        name, labels, value = m[1], m[2] or "", float(m[3])
        if name == "accepted_tokens_per_pos":
            pos = int(re.search(r'position="(\d+)"', labels)[1])
            counts["pos"][pos] = counts["pos"].get(pos, 0.0) + value
        else:
            counts[name] = counts.get(name, 0.0) + value
    if "drafts" not in counts:
        raise SystemExit("REAL-AL: no vllm:spec_decode_num_drafts_total in /metrics")
    return counts


def report(a: dict, b: dict, name: str, extra: str = "") -> None:
    drafts = b["drafts"] - a["drafts"]
    accepted = b["accepted_tokens"] - a["accepted_tokens"]
    rates = (
        [
            round((b["pos"][p] - a["pos"].get(p, 0.0)) / drafts, 3)
            for p in sorted(b["pos"])
        ]
        if drafts
        else []
    )
    al = 1 + accepted / drafts if drafts else float("nan")
    print(
        f"REAL-AL: {name} AL {al:.3f} over {drafts:.0f} drafts, "
        f"per-position {rates}{extra}",
        flush=True,
    )


def chat(url: str, model: str, messages, tools, args, seed: int) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": args["max_tokens"],
        "seed": seed,
        "return_token_ids": True,
    }
    if args["temperature"] is not None:
        body["temperature"] = args["temperature"]
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first = last = None
    text, reasoning, calls, usage = [], [], [], None
    prompt_ids, steps = None, []
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            prompt_ids = chunk.get("prompt_token_ids") or prompt_ids
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                if choice.get("token_ids"):
                    steps.append(choice["token_ids"])
                piece = [
                    delta.get("content"),
                    delta.get("reasoning_content") or delta.get("reasoning"),
                    json.dumps(delta["tool_calls"])
                    if delta.get("tool_calls")
                    else None,
                ]
                if any(piece):
                    now = time.perf_counter()
                    first = first or now
                    last = now
                for out, p in zip((text, reasoning, calls), piece):
                    if p:
                        out.append(p)
    tokens = usage["completion_tokens"] if usage else 0
    decode = (tokens - 1) / (last - first) if first and last > first else None
    return {
        "ttft_s": (first - start) if first else None,
        "tokens": tokens,
        "decode_tok_s": decode,
        "content": "".join(text),
        "reasoning": "".join(reasoning),
        "tool_calls": calls,
        "prompt_token_ids": prompt_ids,
        "chunk_token_ids": steps,
    }


def run(url: str, out: str, name: str, opts: list[str]) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import agent_prompts

    args = {"temperature": None, "seeds": [0], "max_tokens": 1024}
    i = 0
    while i < len(opts):
        key = opts[i].lstrip("-").replace("-", "_")
        if key == "seeds":
            j = i + 1
            while j < len(opts) and not opts[j].startswith("--"):
                j += 1
            args["seeds"] = [int(s) for s in opts[i + 1 : j]]
            i = j
        else:
            args[key] = float(opts[i + 1]) if key == "temperature" else int(opts[i + 1])
            i += 2
    model = json.load(urllib.request.urlopen(f"{url}/v1/models"))["data"][0]["id"]
    Path(out).mkdir(parents=True, exist_ok=True)
    before = snapshot(url)
    speeds, tokens, sizes = [], 0, []
    with open(f"{out}/{name}.jsonl", "w") as f:
        for seed in args["seeds"]:
            for conv, messages, tools, sources in agent_prompts.conversations():
                result = chat(url, model, messages, tools, args, seed)
                result.update(conversation=conv, seed=seed, sources=sources)
                f.write(json.dumps(result) + "\n")
                tokens += result["tokens"]
                sizes += [len(c) for c in result["chunk_token_ids"]]
                if result["decode_tok_s"]:
                    speeds.append(result["decode_tok_s"])
    after = snapshot(url)
    p50 = statistics.median(speeds) if speeds else float("nan")
    hist = {n: sizes.count(n) for n in sorted(set(sizes))}
    print(
        f"CHUNKS: {name} {len(sizes)} chunks, {sum(sizes)} tokens, "
        f"{sum(sizes) / max(len(sizes), 1):.3f} tokens/chunk, sizes {hist}",
        flush=True,
    )
    report(
        before,
        after,
        name,
        f"; {tokens} output tokens, decode tok/s/user p50 {p50:.1f} "
        f"(temperature {args['temperature']}, seeds {args['seeds']})",
    )


def main() -> None:
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "snapshot":
        Path(rest[1]).write_text(json.dumps(snapshot(rest[0])))
    elif cmd == "delta":
        a, b = (json.loads(Path(p).read_text()) for p in rest[:2])
        b["pos"] = {int(k): v for k, v in b["pos"].items()}
        a["pos"] = {int(k): v for k, v in a["pos"].items()}
        report(a, b, rest[2])
    elif cmd == "run":
        run(rest[0], rest[1], rest[2], rest[3:])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
