# SPDX-License-Identifier: Apache-2.0
"""Replay the shipped suffix-tree drafter (Arctic) on the recorded token traces.

`suffix_lookup.py` measures a hand-written suffix lookup. This measures the proposer
vLLM actually ships in `vllm/v1/spec_decode/suffix_decoding.py`, which wraps Snowflake's
`arctic_inference.suffix_decoding.SuffixDecodingCache`: a per-prompt suffix tree plus a
global cache of responses, speculation length bounded by the match, and an optional tree
draft whose `parents` let a verifier accept several branches in one step.

The replay is exact about acceptance: the continuation is the recorded output, so
a token is "matched" only if the draft tree contains it on the true path. The served
loop follows the simulator in the same package: each verify step emits the accepted
draft tokens plus one bonus token. `served_al` is therefore tokens / steps, what the
spec-decode counters report.

It is CPU-only but needs the optional dependency, which is the implementation under
test:

    uv pip install arctic-inference numpy

The trace is the one `build_trace.py` writes:

    build_trace.py histories.json.gz tokenizer.json /tmp/trace.jsonl
    suffix_tree_replay.py /tmp/trace.jsonl --k 5 --tree --cache

Every record is replayed in order so the global cache sees only earlier responses.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

MAX_TREE_DEPTH = 24  # vllm.config.speculative.SpeculativeConfig default
MAX_SPEC_FACTOR = 1.0  # shipped default
MIN_TOKEN_PROB = 0.1  # shipped default


def _children_by_parent(parents: list[int]) -> dict[int, list[int]]:
    children: dict[int, list[int]] = {}
    for index, parent in enumerate(parents):
        children.setdefault(parent, []).append(index)
    return children


def _accepted_path(draft, truth: list[int]) -> int:
    """Length of the true continuation that lies on the draft's tree.

    The draft is a forest rooted at -1; at each depth the true token picks its child if
    present. This is the tree verifier's accept rule (same walk as
    arctic_inference.suffix_decoding.simulator.suffix_decode).
    """
    children = _children_by_parent(draft.parents)
    node = -1
    matched = 0
    for token in truth:
        hit = None
        for child in children.get(node, ()):
            if draft.token_ids[child] == token:
                hit = child
                break
        if hit is None:
            break
        node = hit
        matched += 1
    return matched


def replay(
    trace: list[dict],
    k: int,
    tree: bool,
    cache: bool,
    max_depth: int = MAX_TREE_DEPTH,
    dedupe_outputs: bool = False,
    warm_from: int = 0,
) -> dict:
    import numpy as np
    from arctic_inference.suffix_decoding import SuffixDecodingCache

    if dedupe_outputs:
        seen = set()
        unique = []
        for record in trace:
            key = tuple(record["output_ids"])
            if key not in seen:
                seen.add(key)
                unique.append(record)
        trace = unique
    if not 0 <= warm_from <= len(trace):
        raise ValueError("warm_from must be within the trace")
    warm = trace[:warm_from]
    measured = trace[warm_from:]

    suffix_cache = SuffixDecodingCache(
        max_tree_depth=max_depth,
        max_cached_requests=10000 if cache else 0,
    )
    for index, record in enumerate(warm):
        prompt = np.asarray(record["prompt_ids"], dtype=np.int32)
        suffix_cache.start_request(index, prompt)
        suffix_cache.add_active_response(index, record["output_ids"])
        suffix_cache.stop_request(index)

    steps = 0
    matched = 0
    emitted = 0
    proposed = 0
    match_lens: list[int] = []
    matched_per_step: list[int] = []
    for offset, record in enumerate(measured):
        req_id = warm_from + offset
        prompt = np.asarray(record["prompt_ids"], dtype=np.int32)
        truth = list(record["output_ids"])
        suffix_cache.start_request(req_id, prompt)

        response: list[int] = []
        position = 0
        while position < len(truth):
            context = (
                np.concatenate([prompt, np.asarray(response, dtype=np.int32)])
                if response
                else prompt
            )
            draft = suffix_cache.speculate(
                req_id,
                context,
                max_spec_tokens=k,
                max_spec_factor=MAX_SPEC_FACTOR,
                min_token_prob=MIN_TOKEN_PROB,
                use_tree_spec=tree,
            )
            accepted = _accepted_path(draft, truth[position:])
            new_tokens = truth[position : position + accepted]
            if position + accepted < len(truth):
                new_tokens = new_tokens + [truth[position + accepted]]
            suffix_cache.add_active_response(req_id, new_tokens)

            steps += 1
            matched += accepted
            emitted += len(new_tokens)
            proposed += len(draft.token_ids)
            match_lens.append(draft.match_len)
            matched_per_step.append(accepted)

            response.extend(new_tokens)
            position += len(new_tokens)

        suffix_cache.stop_request(req_id)

    return {
        "tree": tree,
        "cache": cache,
        "k": k,
        "max_depth": max_depth,
        "dedupe_outputs": dedupe_outputs,
        "records": len(measured),
        "warm_records": len(warm),
        "steps": steps,
        "matched_tokens": matched,
        "emitted_tokens": emitted,
        "proposed_tokens": proposed,
        "served_al": (emitted / steps) if steps else 0.0,
        "match_rate": (matched / proposed) if proposed else 0.0,
        "empty_steps": sum(1 for value in matched_per_step if value == 0),
        "matched_per_step_mean": (matched / steps) if steps else 0.0,
        "match_len_p50": statistics.median(match_lens) if match_lens else 0,
        "match_len_mean": (sum(match_lens) / len(match_lens)) if match_lens else 0.0,
        "matched_histogram": {
            str(value): matched_per_step.count(value)
            for value in sorted(set(matched_per_step))
        },
    }


def verdict_line(result: dict) -> str:
    return (
        "SUFFIX-TREE: mode={mode} cache={cache} k={k} depth={depth} records={records} "
        "steps={steps} matched_tokens={matched} served_al={al:.3f} "
        "match_rate={rate:.3f} "
        "empty_steps={empty} matched_per_step={mean:.3f} match_len_p50={p50} "
        "match_len_mean={lmean:.1f}".format(
            mode="tree" if result["tree"] else "path",
            cache="on" if result["cache"] else "off",
            k=result["k"],
            depth=result["max_depth"],
            records=result["records"],
            steps=result["steps"],
            matched=result["matched_tokens"],
            al=result["served_al"],
            rate=result["match_rate"],
            empty=result["empty_steps"],
            mean=result["matched_per_step_mean"],
            p50=result["match_len_p50"],
            lmean=result["match_len_mean"],
        )
    )


def load_trace(path: Path) -> list[dict]:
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trace", type=Path, help='JSONL of {"prompt_ids", "output_ids"}'
    )
    parser.add_argument("--k", type=int, default=5, help="max speculative tokens")
    parser.add_argument(
        "--tree", action="store_true", help="use the tree draft (parents)"
    )
    parser.add_argument(
        "--cache", action="store_true", help="enable the global response cache"
    )
    parser.add_argument("--max-depth", type=int, default=MAX_TREE_DEPTH)
    parser.add_argument(
        "--dedupe-outputs",
        action="store_true",
        help="keep one record per distinct output_ids",
    )
    parser.add_argument(
        "--warm-from",
        type=int,
        default=0,
        help="process the first N records as cache warmers, not measured",
    )
    parser.add_argument(
        "--json", action="store_true", help="print the raw result as JSON"
    )
    args = parser.parse_args()
    result = replay(
        load_trace(args.trace),
        args.k,
        args.tree,
        args.cache,
        args.max_depth,
        dedupe_outputs=args.dedupe_outputs,
        warm_from=args.warm_from,
    )
    print(json.dumps(result, sort_keys=True) if args.json else verdict_line(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
