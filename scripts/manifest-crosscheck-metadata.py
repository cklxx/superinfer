"""Audit cached release index/header JSON without downloading payloads.

Usage: python scripts/manifest-crosscheck-metadata.py /tmp/v41-headers
"""
import hashlib
import json
import math
from pathlib import Path
import sys


def audit(root):
    index_path = root / "model.safetensors.index.json"
    index = json.loads(index_path.read_bytes())
    files = {index_path.name: hashlib.sha256(index_path.read_bytes()).hexdigest()}
    seen = {}
    errors = []
    shards = []
    mtp_bytes = mtp_count = 0
    for shard in sorted(set(index["weight_map"].values())):
        path = root / (shard + ".json")
        raw = path.read_bytes()
        files[path.name] = hashlib.sha256(raw).hexdigest()
        entries = json.loads(raw)
        last = 0
        high = []
        count = 0
        for name, entry in sorted(((n, e) for n, e in entries.items() if n != "__metadata__"),
                                  key=lambda item: item[1]["data_offsets"][0]):
            lo, hi = entry["data_offsets"]
            width = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1,
                     "I8": 1, "U8": 1, "I32": 4, "I64": 8}[entry["dtype"]]
            if hi - lo != math.prod(entry["shape"]) * width:
                errors.append([shard, name, lo, hi, "stored shape differs from byte interval"])
            if lo != last or hi < lo:
                errors.append([shard, name, lo, hi, "gap, overlap or reversed interval", last])
            if name in seen or index["weight_map"].get(name) != shard:
                errors.append([shard, name, lo, hi, "duplicate or index disagreement"])
            seen[name] = shard
            if hi > 2**31:
                high.append([name, lo, hi])
            if name.removeprefix("model.").startswith("mtp."):
                mtp_bytes += hi - lo
                mtp_count += 1
            last = hi
            count += 1
        shards.append(dict(shard=shard, tensors=count, payload_bytes=last, over_int32=len(high),
                           first_over_int32=high[:1], last_tensor=max(
                               ((n, e["data_offsets"]) for n, e in entries.items() if n != "__metadata__"),
                               key=lambda item: item[1][1])))
    missing = sorted(set(index["weight_map"]) - set(seen))
    payload = sum(s["payload_bytes"] for s in shards)
    assert not errors and not missing, (errors, missing)
    assert payload == index["metadata"]["total_size"]
    return dict(source=str(root), tensors=len(seen), payload_bytes=payload, mtp_tensors=mtp_count,
                mtp_bytes=mtp_bytes, errors=errors, missing=missing, shards=shards, sha256=files,
                provenance="Cached metadata; remote revision and payload integrity not independently authenticated")


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
