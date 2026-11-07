# SPDX-License-Identifier: Apache-2.0
"""Turn the recorded agent histories into the trace JSONL the replays consume.

Input is `superinfer/reports/data/real-load/histories.json.gz`: a map of
trajectory id to a list of `{role, content}` messages, the same 93 trajectories
the 862-request real-load runs were drawn from. Output is one JSON object per
line, `{"prompt_ids", "output_ids"}`, which `suffix_lookup.py` reads.

The split follows the plan: the prompt is everything before the trajectory's
last assistant turn, the output is that turn. One record per trajectory, so the
replay covers 93 of the 862 served requests -- the final turn of each.

Chat rendering is the DeepSeek V3/V4 marker convention, since the tokenizer we
were given is `tokenizer.json` alone and carries no chat template:

    <|begin_of_sentence|> {sys}  <|User|>{c}  <|Assistant|>{c}<|end_of_sentence|>

The assistant turn under test contributes its `<|Assistant|>` marker to the
prompt and its content to the output, which is what the drafter sees at serving
time.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
USER = "<｜User｜>"
ASSISTANT = "<｜Assistant｜>"
SYSTEM = "<｜System｜>"


def last_assistant_index(messages: list[dict]) -> int | None:
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "assistant":
            return i
    return None


def render_prefix(messages: list[dict]) -> str:
    """Render the turns before the one under test, ending at the assistant marker."""
    parts = [BOS]
    for message in messages:
        role = message.get("role")
        content = message.get("content") or ""
        if role == "system":
            parts.append(SYSTEM + content)
        elif role == "assistant":
            parts.append(ASSISTANT + content + EOS)
        else:
            # tool and unknown roles carry as user content; the drafter sees text.
            parts.append(USER + content)
    parts.append(ASSISTANT)
    return "".join(parts)


def build_records(histories: dict[str, list[dict]], encode) -> list[dict]:
    records = []
    for traj_id in sorted(histories):
        messages = histories[traj_id]
        cut = last_assistant_index(messages)
        if cut is None:
            continue
        target = messages[cut].get("content") or ""
        if not target.strip():
            continue
        output_ids = encode(target)
        if not output_ids:
            continue
        records.append(
            {
                "traj_id": traj_id,
                "prompt_ids": encode(render_prefix(messages[:cut])),
                "output_ids": output_ids,
            }
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("histories", type=Path, help="histories.json.gz")
    parser.add_argument("--tokenizer", type=Path, required=True, help="tokenizer.json")
    parser.add_argument("--out", type=Path, required=True, help="trace JSONL to write")
    parser.add_argument(
        "--limit", type=int, default=0, help="first N trajectories only"
    )
    args = parser.parse_args()

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False).ids

    opener = gzip.open if args.histories.suffix == ".gz" else open
    with opener(args.histories, "rt") as handle:
        histories = json.load(handle)
    if args.limit:
        histories = {k: histories[k] for k in sorted(histories)[: args.limit]}

    records = build_records(histories, encode)
    with args.out.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

    prompts = sorted(len(r["prompt_ids"]) for r in records)
    outputs = sorted(len(r["output_ids"]) for r in records)
    print(
        "TRACE-BUILD: records={n} prompt_p50={pp} prompt_max={pm} "
        "output_p50={op} output_total={ot}".format(
            n=len(records),
            pp=prompts[len(prompts) // 2],
            pm=prompts[-1],
            op=outputs[len(outputs) // 2],
            ot=sum(outputs),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
