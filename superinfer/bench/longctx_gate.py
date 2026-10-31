# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Long-context accuracy gate for decode-path flags: key-value retrieval.

``run`` scores one server: per target length, haystacks of seeded random
``key: value`` lines; each item asks for one key's 8-digit value (exact match),
keys spread evenly over depth. The haystack is the prompt prefix, so after the
first item of a haystack vLLM's prefix cache leaves only the question and the
answer's decode steps. Greedy chat completions with thinking off, one request
at a time. Writes the JSON ``q1_gsm8k.py gate`` reads (labels carry each
prompt's hash, so the gate's same-questions check covers the haystacks).

Context the flags act on: decode/verify steps at full context, where layer
20's candidate blocks (> 2048 blocks of 8 above 16,384 tokens) and the
candidate consumers' top-512 are both non-trivial. Prompts fill 98% of each
length: the 131,072 one stays under the indexer-layer launch's 131,072-token
threshold, 262,144 and 307,200 (about 301K tokens) are past it.
"""

import argparse
import asyncio
import hashlib
import importlib.util
import json
import random
import time
from pathlib import Path

import regex as re

LENGTHS = (32_768, 131_072, 262_144, 307_200)
QUESTION = "\n\nWhat is the value of key {key}? Reply with the 8-digit number only."
CALIBRATION_LINES = 2000


def load_eval(path):
    spec = importlib.util.spec_from_file_location("gsm8k_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_lines(rng, n):
    lines, seen = [], set()
    while len(lines) < n:
        k = f"K-{rng.getrandbits(32):08x}"
        if k not in seen:
            seen.add(k)
            lines.append((k, f"{rng.randrange(10**7, 10**8)}"))
    return lines


def haystack(lines):
    return "".join(f"key {k}: {v}\n" for k, v in lines)


def build_items(tokens_per_line, args):
    """[(length, prompt, key, value)], deterministic for a tokens-per-line."""
    items = []
    for length in args.lengths:
        n = int(length * 0.98 / tokens_per_line)
        for h in range(args.haystacks):
            rng = random.Random(f"{args.seed}-{length}-{h}")
            lines = make_lines(rng, n)
            text = haystack(lines)
            for q in range(args.questions):
                # Evenly over depth, offset per haystack.
                k, v = lines[
                    int((q + 0.5 * (h + 1) / args.haystacks) * n / args.questions) % n
                ]
                items.append((length, text + QUESTION.format(key=k), k, v))
    return items


async def tokens_per_line(session, url, model):
    rng = random.Random("calibration")
    text = haystack(make_lines(rng, CALIBRATION_LINES))
    body = {"messages": [{"role": "user", "content": text}]}
    if model:
        body["model"] = model
    async with session.post(f"{url}/tokenize", json=body) as r:
        r.raise_for_status()
        return (await r.json())["count"] / CALIBRATION_LINES


def run(args):
    import aiohttp

    ev = load_eval(args.eval)

    async def go():
        timeout = aiohttp.ClientTimeout(total=args.request_timeout)
        connector = aiohttp.TCPConnector(limit=args.max_concurrency)
        async with aiohttp.ClientSession(
            timeout=timeout, connector=connector
        ) as session:
            tpl = await tokens_per_line(session, args.url, args.model)
            items = build_items(tpl, args)
            sem = asyncio.Semaphore(args.max_concurrency)
            walls = {}

            async def ask(item):
                async with sem:
                    t0 = time.monotonic()
                    out = await ev.call_vllm_chat_api(
                        session, args.model, item[1], 0.0, args.max_tokens,
                        url=args.url, seed=42,
                        chat_template_kwargs={"thinking": False},
                    )  # fmt: skip
                    walls[item[0]] = walls.get(item[0], 0.0) + time.monotonic() - t0
                    return out

            # In order: a haystack's first item fills the prefix cache.
            answers = []
            for i in range(0, len(items), args.max_concurrency):
                chunk = items[i : i + args.max_concurrency]
                answers += await asyncio.gather(*(ask(it) for it in chunk))
            return tpl, items, answers, walls

    tpl, items, answers, walls = asyncio.run(go())
    texts = [a[0] for a in answers]
    preds = [(re.findall(r"\d{8}", t) or [None])[0] for t in texts]
    correct = [p == it[3] for p, it in zip(preds, items)]
    per_len = {
        str(n): sum(c for c, it in zip(correct, items) if it[0] == n)
        / sum(it[0] == n for it in items)
        for n in args.lengths
    }
    result = {
        "label": args.label,
        "accuracy": sum(correct) / len(correct),
        "invalid": sum(p is None for p in preds),
        "correct": correct,
        "labels": [
            f"{hashlib.sha256(it[1].encode()).hexdigest()[:12]}:{it[3]}" for it in items
        ],
        "preds": preds,
        "texts": texts,
        "tokens": [a[1] for a in answers],
        "tokens_per_line": tpl,
        "per_length_accuracy": per_len,
        "wall_s": walls,
    }
    args.output.write_text(json.dumps(result))
    print(
        f"LONGCTX-RUN {args.label} accuracy={result['accuracy']:.4f} "
        f"invalid={result['invalid']} n={len(correct)} tokens/line={tpl:.2f} "
        + " ".join(f"{n}:{a:.3f}/{walls[int(n)]:.0f}s" for n, a in per_len.items()),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--eval", type=Path, required=True, help="path to gsm8k_eval.py")
    r.add_argument("--label", required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--url", default="http://127.0.0.1:8000")
    r.add_argument("--model", default=None)
    r.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    r.add_argument("--haystacks", type=int, default=2)
    r.add_argument("--questions", type=int, default=48, help="per haystack")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--max-tokens", type=int, default=32)
    r.add_argument("--max-concurrency", type=int, default=1)
    r.add_argument("--request-timeout", type=float, default=1800)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
