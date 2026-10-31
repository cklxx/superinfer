# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inventory self-contained published XML histories with native V4.1 framing."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--deps", help="Optional trusted installed dependency directory")
p.add_argument("--encoder", type=Path, required=True)
p.add_argument("--tokenizer", type=Path, required=True)
p.add_argument("--metadata", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--min-isl", type=int, default=16384)
p.add_argument("shards", type=Path, nargs="+")
a = p.parse_args()
if a.deps:
    sys.path.append(a.deps)
import pyarrow.parquet as pq  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

spec = importlib.util.spec_from_file_location("native_encoder", a.encoder)
encoder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(encoder)
tok = Tokenizer.from_file(str(a.tokenizer))
expected = {
    Path(f["rfilename"]).name: f["lfs"]["sha256"]
    for f in json.loads(a.metadata.read_text())["siblings"]
    if "lfs" in f
}
result = []
shard_info = []
for shard in a.shards:
    sha = hashlib.sha256(shard.read_bytes()).hexdigest()
    assert sha == expected[shard.name], (shard, sha)
    rows = pq.read_table(shard).to_pylist()
    xml_rows = 0
    for ri, row in enumerate(rows):
        messages = json.loads(row["messages"])
        if any(
            m.get("tool_calls")
            or m["role"] not in ("system", "user", "assistant")
            or not isinstance(m.get("content"), str)
            for m in messages
        ):
            continue
        if "<function=" not in messages[0]["content"]:
            continue
        xml_rows += 1
        # Cheap screen only; every admitted prefix is fully framed and tokenized.
        counts = [
            len(tok.encode(m["content"], add_special_tokens=False).ids)
            for m in messages
        ]
        cumulative = 0
        for mi, (message, count) in enumerate(zip(messages, counts)):
            if (
                message["role"] == "assistant"
                and cumulative >= a.min_isl - 1400
                and count > 0
                and not message["content"].startswith("Exit due to")
            ):
                prefix = [
                    {"role": m["role"], "content": m["content"]} for m in messages[:mi]
                ]
                prompt = encoder.encode_messages(
                    prefix, thinking_mode="thinking", reasoning_effort="high"
                )
                isl = len(tok.encode(prompt, add_special_tokens=False).ids)
                if a.min_isl <= isl <= 262144:
                    result.append(
                        {
                            "shard": shard.name,
                            "row": ri,
                            "traj_id": row["traj_id"],
                            "message_index": mi,
                            "isl": isl,
                            "recorded_output_tokens": count,
                            "max_tokens": min(1024, count),
                            "prompt_sha256": hashlib.sha256(
                                prompt.encode()
                            ).hexdigest(),
                        }
                    )
            cumulative += count
    shard_info.append(
        {"name": shard.name, "sha256": sha, "rows": len(rows), "xml_rows": xml_rows}
    )
    print(
        json.dumps(
            {
                "shard": shard.name,
                "prefixes_so_far": len(result),
                "ge128k": sum(r["isl"] >= 131072 for r in result),
            }
        ),
        flush=True,
    )
with a.output.open("x") as f:
    json.dump(
        {
            "shards": shard_info,
            "tokenizer_sha256": hashlib.sha256(a.tokenizer.read_bytes()).hexdigest(),
            "encoder_sha256": hashlib.sha256(a.encoder.read_bytes()).hexdigest(),
            "prefixes": result,
        },
        f,
    )
