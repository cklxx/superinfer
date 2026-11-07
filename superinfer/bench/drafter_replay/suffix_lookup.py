# SPDX-License-Identifier: Apache-2.0
"""Suffix-lookup drafter, replayed offline on recorded token traces.

This answers one question without a GPU: if the drafter were a pure suffix lookup over the
context (no training, no weights), what acceptance length would it earn on our real agent
traces? It is the "no-training drafter" arm of the plan, and it is deliberately the simplest
proposer that can be written down:

* build an index from the token history that is visible at the step (prompt + everything
  generated so far),
* propose `k` tokens by the longest suffix match, backing off to shorter suffixes,
* accept the longest prefix of the proposal that equals the model's own continuation.

The replay is exact: the continuation is the recorded output, so acceptance is not a model of
acceptance, it is the count of tokens that would have matched.

Numbers this prints are MEASURED on the trace file it is given, and nothing else.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

# A suffix lookup proposes from history, so the shortest suffix it may match is 1 token; longer
# suffixes are more reliable. The table below caps how much of the tail is searched, which is the
# only knob that changes cost and acceptance.
MIN_SUFFIX = 1


@dataclass
class SuffixIndex:
    """Maps every suffix that ends at the last token to the tokens that followed it."""

    history: list[int] = field(default_factory=list)

    def append(self, token: int) -> None:
        self.history.append(token)

    def propose(self, k: int, max_suffix: int = 16) -> list[int]:
        """Draft `k` tokens by longest-suffix match with backoff.

        The lookup walks suffixes of the history tail from long to short and takes the first one
        that has a recorded continuation, then extends greedily while the continuation agrees with
        itself. Nothing here consults the future, so the proposal is legal at serving time.
        """
        if k <= 0 or len(self.history) < MIN_SUFFIX + 1:
            return []
        length = min(max_suffix, len(self.history) - 1)
        while length >= MIN_SUFFIX:
            needle = self.history[-length:]
            follow = self._continuations(needle)
            if follow:
                draft = self._extend(needle, follow, k, max_suffix)
                if draft:
                    return draft
            length -= 1
        return []

    def _continuations(self, needle: list[int]) -> list[int]:
        """Tokens that followed `needle` anywhere in history, most recent occurrence first."""
        n = len(needle)
        out = []
        for start in range(len(self.history) - n - 1, -1, -1):
            if self.history[start : start + n] == needle:
                out.append(self.history[start + n])
                if len(out) >= 4:
                    break
        return out

    def _extend(self, needle: list[int], follow: list[int], k: int, max_suffix: int) -> list[int]:
        """Extend the match token by token, re-matching on the grown suffix each time."""
        draft: list[int] = []
        for _ in range(k):
            context = needle + draft
            if len(context) + 1 > len(self.history):
                break
            length = min(max_suffix, len(context))
            drafted = None
            while length >= MIN_SUFFIX:
                tail = context[-length:]
                options = self._continuations(tail)
                if options:
                    drafted = options[0]
                    break
                length -= 1
            if drafted is None:
                break
            draft.append(drafted)
        return draft


def acceptance(draft: list[int], truth: list[int]) -> int:
    """Longest prefix of `draft` that equals the continuation."""
    n = 0
    for got, want in zip(draft, truth):
        if got != want:
            break
        n += 1
    return n


def replay(trace: list[dict], k: int, max_suffix: int = 16) -> dict:
    """Replay every recorded generation step and count what the lookup would have accepted."""
    steps = 0
    accepted = 0
    proposed = 0
    positions = [0] * k
    drafts_made = 0
    for record in trace:
        context = list(record["prompt_ids"])
        output = list(record["output_ids"])
        index = SuffixIndex(history=list(context))
        for i, truth in enumerate(output):
            draft = index.propose(k, max_suffix)
            if draft:
                drafts_made += 1
                proposed += len(draft)
                got = acceptance(draft, output[i:])
                accepted += got
                for position in range(got):
                    positions[position] += 1
            steps += 1
            index.append(truth)
    return {
        "steps": steps,
        "drafts": drafts_made,
        "proposed_tokens": proposed,
        "accepted_tokens": accepted,
        "acceptance_length": (accepted / steps) if steps else 0.0,
        "accept_rate": (accepted / proposed) if proposed else 0.0,
        "per_position": positions,
        "k": k,
    }


def load_trace(path: Path) -> list[dict]:
    """One JSON object per line: {"prompt_ids": [...], "output_ids": [...]}."""
    records = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        for key in ("prompt_ids", "output_ids"):
            if key not in record or not isinstance(record[key], list):
                raise ValueError(f"{path}:{number}: missing {key}")
        records.append(record)
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def verdict_line(result: dict) -> str:
    return (
        "DRAFTER-REPLAY: k={k} steps={steps} drafts={drafts} acceptance_length={al:.3f} "
        "accept_rate={ar:.3f} per_position={pp}".format(
            k=result["k"],
            steps=result["steps"],
            drafts=result["drafts"],
            al=result["acceptance_length"],
            ar=result["accept_rate"],
            pp=result["per_position"],
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help='JSONL of {"prompt_ids", "output_ids"}')
    parser.add_argument("--k", type=int, default=5, help="draft length to propose")
    parser.add_argument("--max-suffix", type=int, default=16)
    parser.add_argument("--json", action="store_true", help="print the raw result as JSON")
    args = parser.parse_args()
    result = replay(load_trace(args.trace), args.k, args.max_suffix)
    print(json.dumps(result, sort_keys=True) if args.json else verdict_line(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
