# SPDX-License-Identifier: Apache-2.0
"""Turn the recorded real-load histories into the token traces the replay reads.

`superinfer/reports/data/real-load/histories.json.gz` holds 93 recorded agent histories as
`{role, content}` messages, because that is what the serving harness replays. The suffix-lookup
replay needs token ids, so this script does the one conversion and nothing else:

* prompt = every message before the last assistant turn, rendered with the DeepSeek chat markers
  and ending at the `<｜Assistant｜>` marker that cues the turn under test,
* output = that last assistant turn's content.

The prompt is kept whole by default. A suffix lookup at serving time indexes the full context, so
truncating it removes most of what the lookup can match (`--max-prompt 1024` cuts served AL from
1.417 to 1.168 on the real load). `tokenizer.json` carries no chat template, hence the explicit
V3/V4 marker convention below.

It needs the model's `tokenizer.json` (`pip install tokenizers`) and is therefore a build-time
tool, not a runtime dependency: the replay itself stays stdlib-only.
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


def render_prefix(messages: list[dict]) -> str:
    """The turns before the one under test, ending at the assistant marker."""
    parts = [BOS]
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False) if content else ""
        if role == "system":
            parts.append(SYSTEM + content)
        elif role == "assistant":
            parts.append(ASSISTANT + content + EOS)
        else:
            parts.append(USER + content)  # tool output reaches the model as user content
    parts.append(ASSISTANT)
    return "".join(parts)


def last_assistant_index(messages: list[dict]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "assistant":
            return index
    return None


def build(histories: dict, encode, max_prompt: int = 0, max_output: int = 0) -> list[dict]:
    """One record per history; `max_prompt` / `max_output` of 0 keep everything."""
    records = []
    for name in sorted(histories):
        messages = histories[name]
        if not isinstance(messages, list) or not messages:
            continue
        cut = last_assistant_index(messages)
        if cut is None:
            continue  # a history that never answered anything has no acceptance to measure
        target = messages[cut].get("content")
        if not isinstance(target, str) or not target.strip():
            continue
        prompt_ids = encode(render_prefix(messages[:cut]))
        output_ids = encode(target)
        if max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
        if max_output:
            output_ids = output_ids[:max_output]
        if not output_ids:
            continue
        records.append({"name": name, "prompt_ids": prompt_ids, "output_ids": output_ids})
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("histories", type=Path, help="histories.json.gz")
    parser.add_argument("tokenizer", type=Path, help="tokenizer.json of the served model")
    parser.add_argument("out", type=Path, help="JSONL to write")
    parser.add_argument("--max-prompt", type=int, default=0, help="keep the last N (0 = all)")
    parser.add_argument("--max-output", type=int, default=0, help="keep the first N (0 = all)")
    parser.add_argument("--limit", type=int, default=0, help="stop after N histories (0 = all)")
    args = parser.parse_args()

    from tokenizers import Tokenizer  # the only non-stdlib import, and only here

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids  # noqa: E731

    opener = gzip.open if args.histories.suffix == ".gz" else open
    with opener(args.histories, "rt") as handle:
        histories = json.load(handle)
    records = build(histories, encode, args.max_prompt, args.max_output)
    if args.limit:
        records = records[: args.limit]
    if not records:
        raise SystemExit("TRACE-BUILD: FAIL no usable histories")
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    prompts = sorted(len(r["prompt_ids"]) for r in records)
    outputs = sum(len(r["output_ids"]) for r in records)
    print(
        f"TRACE-BUILD: PASS records={len(records)} prompt_tokens={sum(prompts)} "
        f"prompt_p50={prompts[len(prompts) // 2]} prompt_max={prompts[-1]} "
        f"output_tokens={outputs} max_prompt={args.max_prompt} max_output={args.max_output} "
        f"out={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
