# SPDX-License-Identifier: Apache-2.0
"""Suffix-lookup drafter, replayed offline on recorded token traces.

This answers one question without a GPU: if the drafter were a pure suffix lookup over the
context (no training, no weights), what acceptance length would it earn on our real agent
traces? It is the "no-training drafter" arm of the plan, and it is deliberately the simplest
proposer that can be written down:

* index the token history that is visible at the step (prompt + everything generated so far),
* propose `k` tokens by the longest suffix match, backing off to shorter suffixes,
* accept the longest prefix of the proposal that equals the model's own continuation.

The replay is exact: the continuation is the recorded output, so acceptance is not a model of
acceptance, it is the count of tokens that would have matched.

The index is incremental (one dictionary per suffix length, updated on append), because the
naive version rescans the whole history at every step and turns a 1k-token trace into a minute
of Python.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

MIN_SUFFIX = 1
DEFAULT_MAX_SUFFIX = 16
KEEP_CONTINUATIONS = 4  # the most recent few; the drafter only ever takes the first


@dataclass
class SuffixIndex:
    """Maps every suffix that ends at the last token to the tokens that followed it."""

    history: list[int] = field(default_factory=list)
    max_suffix: int = DEFAULT_MAX_SUFFIX
    _index: dict[tuple[int, ...], list[int]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        seed = list(self.history)
        self.history = []
        self._index = defaultdict(list)
        for token in seed:
            self.append(token)

    def append(self, token: int) -> None:
        for length in range(1, min(self.max_suffix, len(self.history)) + 1):
            key = tuple(self.history[-length:])
            following = self._index[key]
            following.insert(0, token)  # most recent occurrence first
            del following[KEEP_CONTINUATIONS:]
        self.history.append(token)

    def propose(self, k: int) -> list[int]:
        """Draft `k` tokens by longest-suffix match with backoff.

        Nothing here consults the future, so the proposal is legal at serving time.
        """
        if k <= 0 or len(self.history) < MIN_SUFFIX:
            return []
        draft: list[int] = []
        context = list(self.history)
        for _ in range(k):
            token = self._next_token(context)
            if token is None:
                break
            draft.append(token)
            context.append(token)
        return draft

    def _next_token(self, context: list[int]) -> int | None:
        length = min(self.max_suffix, len(context))
        while length >= MIN_SUFFIX:
            following = self._index.get(tuple(context[-length:]))
            if following:
                return following[0]
            length -= 1
        return None


def acceptance(draft: list[int], truth: list[int]) -> int:
    """Longest prefix of `draft` that equals the continuation."""
    n = 0
    for got, want in zip(draft, truth):
        if got != want:
            break
        n += 1
    return n


def replay(trace: list[dict], k: int, max_suffix: int = DEFAULT_MAX_SUFFIX) -> dict:
    """Replay every recorded generation step and count what the lookup would have accepted."""
    steps = 0
    accepted = 0
    proposed = 0
    positions = [0] * k
    drafts_made = 0
    for record in trace:
        index = SuffixIndex(history=list(record["prompt_ids"]), max_suffix=max_suffix)
        output = list(record["output_ids"])
        for position_in_output, truth in enumerate(output):
            draft = index.propose(k)
            if draft:
                drafts_made += 1
                proposed += len(draft)
                got = acceptance(draft, output[position_in_output:])
                accepted += got
                for position in range(got):
                    positions[position] += 1
            steps += 1
            index.append(truth)
    verify_steps = served_verify_steps(trace, k, max_suffix)
    return {
        "steps": steps,
        "drafts": drafts_made,
        "proposed_tokens": proposed,
        "accepted_tokens": accepted,
        "acceptance_length": (accepted / steps) if steps else 0.0,
        "accept_rate": (accepted / proposed) if proposed else 0.0,
        "per_position": positions,
        "verify_steps": verify_steps,
        "served_acceptance_length": (steps / verify_steps) if verify_steps else 0.0,
        "k": k,
    }


def served_verify_steps(trace: list[dict], k: int, max_suffix: int) -> int:
    """Verify steps a served loop would take: each emits the accepted drafts plus one token.

    `acceptance_length` above drafts at every output position, so one long match is credited at
    each position it spans. The served AL (tokens / verify steps, bonus token included) is what
    the spec-decode counters report and what DSpark's AL is quoted in.
    """
    verify_steps = 0
    for record in trace:
        index = SuffixIndex(history=list(record["prompt_ids"]), max_suffix=max_suffix)
        output = record["output_ids"]
        i = 0
        while i < len(output):
            advance = min(acceptance(index.propose(k), output[i:]) + 1, len(output) - i)
            for token in output[i : i + advance]:
                index.append(token)
            i += advance
            verify_steps += 1
    return verify_steps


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
        if not record["output_ids"]:
            raise ValueError(f"{path}:{number}: empty output_ids")
        records.append(record)
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def verdict_line(result: dict) -> str:
    return (
        "DRAFTER-REPLAY: k={k} steps={steps} drafts={drafts} acceptance_length={al:.3f} "
        "verify_steps={vs} served_al={sal:.3f} accept_rate={ar:.3f} per_position={pp}".format(
            k=result["k"],
            steps=result["steps"],
            drafts=result["drafts"],
            al=result["acceptance_length"],
            vs=result["verify_steps"],
            sal=result["served_acceptance_length"],
            ar=result["accept_rate"],
            pp=result["per_position"],
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help='JSONL of {"prompt_ids", "output_ids"}')
    parser.add_argument("--k", type=int, default=5, help="draft length to propose")
    parser.add_argument("--max-suffix", type=int, default=DEFAULT_MAX_SUFFIX)
    parser.add_argument("--json", action="store_true", help="print the raw result as JSON")
    args = parser.parse_args()
    result = replay(load_trace(args.trace), args.k, args.max_suffix)
    print(json.dumps(result, sort_keys=True) if args.json else verdict_line(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
