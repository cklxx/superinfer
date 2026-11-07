# SPDX-License-Identifier: Apache-2.0
"""Turn the recorded real-load histories into the token traces the replay reads.

`superinfer/reports/data/real-load/histories.json.gz` holds 93 recorded agent histories as
`{role, content}` messages, because that is what the serving harness replays. The suffix-lookup
replay needs token ids, so this script does the one conversion and nothing else:

* prompt = every message before the last assistant turn, joined,
* output = that last assistant turn,
* prompt truncated to its **last** `--max-prompt` tokens, because the lookup only ever reads the
  tail of the context.

It needs the model's `tokenizer.json` (`pip install tokenizers`) and is therefore a build-time
tool, not a runtime dependency: the replay itself stays stdlib-only.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

ROLE_PREFIX = {"system": "[system] ", "user": "[user] ", "assistant": "[assistant] ", "tool": "[tool] "}


def render(messages: list[dict]) -> str:
    parts = []
    for message in messages:
        role = str(message.get("role", ""))
        content = message.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        parts.append(ROLE_PREFIX.get(role, f"[{role}] ") + content)
    return "\n".join(parts)


def split_last_assistant(messages: list[dict]) -> tuple[list[dict], dict]:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "assistant":
            return messages[:index], messages[index]
    raise ValueError("no assistant turn to hold out")


def build(histories: dict, encode, max_prompt: int, max_output: int) -> list[dict]:
    records = []
    for name in sorted(histories):
        messages = histories[name]
        if not isinstance(messages, list) or not messages:
            continue
        try:
            prompt_messages, answer = split_last_assistant(messages)
        except ValueError:
            continue  # a history that never answered anything has no acceptance to measure
        prompt_ids = encode(render(prompt_messages))[-max_prompt:]
        output_ids = encode(str(answer.get("content", "")))[:max_output]
        if not prompt_ids or not output_ids:
            continue
        records.append({"name": name, "prompt_ids": prompt_ids, "output_ids": output_ids})
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("histories", type=Path, help="histories.json.gz")
    parser.add_argument("tokenizer", type=Path, help="tokenizer.json of the served model")
    parser.add_argument("out", type=Path, help="JSONL to write")
    parser.add_argument("--max-prompt", type=int, default=1024)
    parser.add_argument("--max-output", type=int, default=256)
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
    tokens = sum(len(r["prompt_ids"]) for r in records)
    outputs = sum(len(r["output_ids"]) for r in records)
    print(
        f"TRACE-BUILD: PASS records={len(records)} prompt_tokens={tokens} output_tokens={outputs} "
        f"max_prompt={args.max_prompt} max_output={args.max_output} out={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
