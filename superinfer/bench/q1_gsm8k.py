# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Q1 accuracy gate for serving flags: GSM8K, flags off vs on.

``run`` scores one server with vLLM's own GSM8K prompts, answer extraction and
chat request (tests/evals/gsm8k/gsm8k_eval.py): 5-shot, greedy unless
``--temperature`` is set (every request seeded 42), chat completions with thinking
off, and saves which questions were answered correctly.

``gate`` compares two flag-off runs and one flag-on run of the same questions.
Noise floor: the number of questions whose correctness differs between the two
flag-off runs (greedy decoding still varies with batching). For each flag-off
run, the flag-on run passes if its net change in correct answers is within the
larger of that floor and 2 sigma of the change expected from its own flips if
accuracy did not move (McNemar: 2 * sqrt(flips)). Mutant: the flag-on run with
5% of the questions turned wrong must fail.
"""

import argparse
import asyncio
import importlib.util
import json
import math
from pathlib import Path

MUTANT_DROP = 0.05
MIN_ACCURACY = 0.5  # below this the eval is not exercising the model


def load_eval(path):
    spec = importlib.util.spec_from_file_location("gsm8k_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(args):
    import aiohttp

    ev = load_eval(args.eval)
    prompts, labels = ev._build_gsm8k_prompts(args.num_questions, 5, "")

    async def answers():
        timeout = aiohttp.ClientTimeout(total=args.request_timeout)
        connector = aiohttp.TCPConnector(limit=args.max_concurrency)
        async with aiohttp.ClientSession(
            timeout=timeout, connector=connector
        ) as session:
            return await asyncio.gather(
                *(
                    ev.call_vllm_chat_api(
                        session, None, prompt, args.temperature, args.max_tokens,
                        url=args.url, seed=42,
                        chat_template_kwargs={"thinking": False},
                    )
                    for prompt in prompts
                )
            )  # fmt: skip

    texts, tokens = zip(*asyncio.run(answers()))
    preds = [ev.get_answer_value(t) for t in texts]
    correct = [p == label for p, label in zip(preds, labels)]
    result = {
        "label": args.label,
        "accuracy": sum(correct) / len(correct),
        "invalid": sum(p == ev.INVALID for p in preds),
        "correct": correct,
        "labels": labels,
        "preds": preds,
        "tokens": tokens,
        "texts": texts,
    }
    args.output.write_text(json.dumps(result))
    print(
        f"Q1-RUN {args.label} accuracy={result['accuracy']:.4f} "
        f"invalid={result['invalid']} n={len(correct)}",
        flush=True,
    )


def gate(args):
    off_a, off_b, on = (
        json.loads(p.read_text()) for p in (args.off_a, args.off_b, args.on)
    )
    assert off_a["labels"] == off_b["labels"] == on["labels"], "different questions"
    n = len(on["correct"])
    floor = sum(a != b for a, b in zip(off_a["correct"], off_b["correct"]))
    drop = math.ceil(MUTANT_DROP * n)
    mutant = list(on["correct"])
    for i in [i for i, c in enumerate(mutant) if c][:drop]:
        mutant[i] = False

    def verdict(correct):
        rows = []
        for off in (off_a, off_b):
            net = sum(correct) - sum(off["correct"])
            flips = sum(a != b for a, b in zip(correct, off["correct"]))
            bound = max(floor, 2 * math.sqrt(flips))
            rows.append((off["label"], net, flips, bound, abs(net) <= bound))
        return rows

    sane = min(off_a["accuracy"], off_b["accuracy"]) >= MIN_ACCURACY
    print(
        f"Q1 n={n} {off_a['label']}={off_a['accuracy']:.4f} "
        f"{off_b['label']}={off_b['accuracy']:.4f} {on['label']}={on['accuracy']:.4f} "
        f"invalid={off_a['invalid']}/{off_b['invalid']}/{on['invalid']} "
        f"floor={floor} (off-vs-off correctness flips)"
    )
    rows = {"on": verdict(on["correct"]), "mutant": verdict(mutant)}
    for name, verdicts in rows.items():
        for off, net, flips, bound, ok in verdicts:
            print(
                f"  {name} vs {off}: net={net:+d} flips={flips} bound={bound:.1f} {ok}"
            )
    passed = sane and all(r[-1] for r in rows["on"])
    caught = not all(r[-1] for r in rows["mutant"])
    print(f"MUTANT drop{drop} {'FAIL_EXPECTED' if caught else 'NOT_CAUGHT'}")
    if not sane:
        print(f"flag-off accuracy below {MIN_ACCURACY}: the eval is not working")
    print(f"Q1-GATE {'PASS' if passed and caught else 'FAIL'}")
    raise SystemExit(0 if passed and caught else 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--eval", type=Path, required=True, help="path to gsm8k_eval.py")
    r.add_argument("--label", required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--url", default="http://127.0.0.1:8000")
    r.add_argument("--num-questions", type=int, default=250)
    r.add_argument("--max-tokens", type=int, default=512)
    r.add_argument("--temperature", type=float, default=0.0)
    # at most 8 rows keeps every decode step on the flagged paths' row limits
    r.add_argument("--max-concurrency", type=int, default=8)
    r.add_argument("--request-timeout", type=float, default=1800)
    g = sub.add_parser("gate")
    g.add_argument("off_a", type=Path)
    g.add_argument("off_b", type=Path)
    g.add_argument("on", type=Path)
    args = p.parse_args()
    run(args) if args.cmd == "run" else gate(args)


if __name__ == "__main__":
    main()
