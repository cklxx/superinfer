# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select unique frozen prefixes, prioritizing the real long-context tail."""

import argparse
import gzip
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--deps", help="Optional trusted installed dependency directory")
p.add_argument("--output", type=Path, required=True)
p.add_argument("--shard-dir", type=Path, action="append", required=True)
p.add_argument("--model-seconds", type=float, default=1120)
p.add_argument("inventories", type=Path, nargs="+")
a = p.parse_args()
if a.deps:
    sys.path.append(a.deps)
import pyarrow.parquet as pq  # noqa: E402

inventories = [json.loads(path.read_text()) for path in a.inventories]
rows = [r for inv in inventories for r in inv["prefixes"] if r["max_tokens"] >= 32]
# Stable content deduplication across duplicate published histories.
unique = {}
for r in rows:
    unique.setdefault(r["prompt_sha256"], r)
rows = list(unique.values())
# These are reference-derived assumptions, not a speed prediction for SWE-smith.
REFERENCE_TOK_S = 381.6613922315026
REFERENCE_PREFILL_TOK_S = 19558.69355554197
HOST_SECONDS_PER_REQUEST = 0.05
PREP_SECONDS = 30


def seconds(selected):
    by_trace = defaultdict(list)
    for r in selected:
        by_trace[r["traj_id"]].append(r)
    # Monotonic frozen histories, warmed only by earlier selected requests.
    # Approximate block rounding / suffix replacement by 256 tokens per turn.
    new_tokens = sum(
        max(r["isl"] for r in rs) + 256 * (len(rs) - 1) for rs in by_trace.values()
    )
    return (
        new_tokens / REFERENCE_PREFILL_TOK_S
        + sum(r["max_tokens"] for r in selected) / REFERENCE_TOK_S
        + HOST_SECONDS_PER_REQUEST * len(selected)
        + PREP_SECONDS
    )


# Include the genuinely long tail first, not artificial length multipliers.
selected = [r for r in rows if r["isl"] >= 131072]
remaining = [r for r in rows if r["isl"] < 131072]
# Prefer long prefixes of already admitted histories, then deterministic row order.
known = {r["traj_id"] for r in selected}
remaining.sort(
    key=lambda r: (
        r["isl"] < 65536,
        r["traj_id"] not in known,
        r["shard"],
        r["row"],
        r["message_index"],
    )
)
# Reserve ten actual prefixes in each shorter band for scoped comparisons.
short = []
for lo, hi in [(16384, 32768), (32768, 65536)]:
    short.extend([r for r in remaining if lo <= r["isl"] < hi][:10])
selected.extend(short)
used = {r["prompt_sha256"] for r in selected}
for r in remaining:
    if r["prompt_sha256"] in used:
        continue
    candidate = selected + [r]
    if seconds(candidate) > a.model_seconds:
        continue
    selected.append(r)
    used.add(r["prompt_sha256"])
assert selected and seconds(selected) <= a.model_seconds
selected.sort(key=lambda r: (r["shard"], r["row"], r["message_index"]))
assert len({r["prompt_sha256"] for r in selected}) == len(selected)
histories = {}
shards = {s["name"]: s for inv in inventories for s in inv["shards"]}
for shard_name in sorted({r["shard"] for r in selected}):
    path = next(d / shard_name for d in a.shard_dir if (d / shard_name).exists())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == shards[shard_name]["sha256"]
    table = pq.read_table(path).to_pylist()
    for r in selected:
        if r["shard"] != shard_name or r["traj_id"] in histories:
            continue
        source = table[r["row"]]
        assert source["traj_id"] == r["traj_id"]
        messages = json.loads(source["messages"])
        assert all(set(m).issuperset({"role", "content"}) for m in messages)
        histories[r["traj_id"]] = [
            {"role": m["role"], "content": m["content"]} for m in messages
        ]
for r in selected:
    r["key"] = f"swe-smith:{r['traj_id']}:m{r['message_index']}"
assert len({r["key"] for r in selected}) == len(selected)
a.output.mkdir(exist_ok=True)
archive = a.output / "histories.json.gz"
with (
    archive.open("xb") as f,
    gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as g,
):
    g.write(json.dumps(histories, ensure_ascii=False).encode())
bins = [16384, 32768, 65536, 100000, 131072, 200000, 262145]
manifest = {
    "label": (
        "recorded SWE-smith agent trajectory prefixes "
        "(generated tasks), not live traffic"
    ),
    "dataset": "SWE-bench/SWE-smith-trajectories",
    "revision": "08e109b4a59eaeebf80e4675cd125d42e7ac99a4",
    "license": "MIT dataset card; preserve embedded third-party code notices",
    "selection": (
        "XML-history-only; no invented schemas; unique prompt hashes; "
        ">=32-token recorded outputs; cap1024; long tail first; "
        "deterministic ordered prefixes, no padding or repeats"
    ),
    "histories_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    "tokenizer_sha256": inventories[0]["tokenizer_sha256"],
    "encoder_sha256": inventories[0]["encoder_sha256"],
    "shards": list(shards.values()),
    "requests": selected,
    "profile": {
        "requests": len(selected),
        "trajectories": len(histories),
        "isl_min": min(r["isl"] for r in selected),
        "isl_p50": statistics.median(r["isl"] for r in selected),
        "isl_max": max(r["isl"] for r in selected),
        "isl_histogram": {
            f"[{lo},{hi})": sum(lo <= r["isl"] < hi for r in selected)
            for lo, hi in zip(bins, bins[1:])
        },
        "total_output_tokens": sum(r["max_tokens"] for r in selected),
        "capped_outputs": sum(r["recorded_output_tokens"] > 1024 for r in selected),
    },
    "wall_time_model": {
        "label": "MODEL, not measured SWE-smith runtime",
        "seconds": seconds(selected),
        "reference_decode_tok_s": REFERENCE_TOK_S,
        "reference_prefill_tok_s": REFERENCE_PREFILL_TOK_S,
        "host_s_per_request_assumption": HOST_SECONDS_PER_REQUEST,
        "prepare_seconds_assumption": PREP_SECONDS,
        "formula": (
            "sum(per-trajectory max ISL + 256*(selected turns-1))/"
            "prefill_tok_s + total_output_tokens/decode_tok_s + N*0.05 +30"
        ),
        "caveats": (
            "Assumes sequential prefix-cache retention, no eviction. "
            "Real-content AL and cache behavior unmeasured; count never "
            "changes at runtime. 1320s client timeout fails, "
            "not truncates a valid result."
        ),
    },
}
with (a.output / "manifest.json").open("x") as f:
    json.dump(manifest, f, ensure_ascii=False)
    f.write("\n")
print(
    json.dumps(
        {
            "profile": manifest["profile"],
            "wall_time_model": manifest["wall_time_model"],
        },
        indent=2,
    )
)
