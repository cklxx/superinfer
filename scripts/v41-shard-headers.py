#!/usr/bin/env python3
"""G0: the V4.1-Flash storage map, measured from the 48 shard headers (metadata only, no payload).

For each shard, an HTTP range request reads the 8-byte header length, a second reads the JSON header. Tensors are
folded into groups by replacing the layer index with {L} and the expert index with {e}; each group row gives dtype,
shape, scale sibling, tensor count and bytes (from data_offsets, i.e. what is on disk). The total is checked against
the index's metadata.total_size.

    python -I scripts/v41-shard-headers.py --cache /tmp/v41-headers > docs/reports/artifacts/v41-storage-map.tsv
"""

import argparse
import collections
import json
import os
import re
import struct
import sys
import urllib.request

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REV = "1bae0e1088993b9b82de08f59de5be5a34e42170"
SHARDS = 48
UA = {"User-Agent": "superinfer-g0/1"}  # the CDN behind the redirect 403s urllib's default agent
ITEMSIZE = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "F16": 2, "I64": 8, "I32": 4}


def _range(url: str, lo: int, hi: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}", **UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def header(endpoint: str, k: int, cache: str) -> dict:
    name = f"model-{k:05d}-of-{SHARDS:05d}.safetensors"
    path = os.path.join(cache, name + ".json")
    if not os.path.exists(path):
        url = f"{endpoint}/{REPO}/resolve/{REV}/{name}"
        (n,) = struct.unpack("<Q", _range(url, 0, 7))
        raw = _range(url, 8, 7 + n)
        if len(raw) != n:
            sys.exit(f"{name}: header short read {len(raw)} != {n}")
        with open(path, "wb") as f:
            f.write(raw)
    with open(path, "rb") as f:
        return json.load(f)


def index(endpoint: str, cache: str) -> dict:
    path = os.path.join(cache, "model.safetensors.index.json")
    if not os.path.exists(path):
        url = f"{endpoint}/{REPO}/resolve/{REV}/model.safetensors.index.json"
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(path, "wb") as f:
            f.write(r.read())
    with open(path, "rb") as f:
        return json.load(f)


def fold(name: str) -> str:
    name = re.sub(r"^model\.", "", name)
    name = re.sub(r"\.experts\.\d+\.", ".experts.{e}.", name)
    return re.sub(r"(^|\.)(layers|mtp)\.\d+\.", r"\1\2.{L}.", name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    ap.add_argument("--cache", required=True, help="directory for the fetched headers (untrusted data)")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)

    names = set()
    groups = collections.defaultdict(lambda: [0, 0])  # (group, dtype, shape) -> [count, bytes]
    for k in range(1, SHARDS + 1):
        for t, m in header(a.endpoint, k, a.cache).items():
            if t == "__metadata__":
                continue
            lo, hi = m["data_offsets"]
            n = 1
            for d in m["shape"]:
                n *= d
            if hi - lo != n * ITEMSIZE[m["dtype"]]:
                sys.exit(f"{t}: {hi - lo} bytes on disk != {m['shape']} x {m['dtype']}")
            names.add(t)
            g = groups[(fold(t), m["dtype"], tuple(m["shape"]))]
            g[0] += 1
            g[1] += hi - lo

    idx = index(a.endpoint, a.cache)
    missing = set(idx["weight_map"]) ^ names
    if missing:
        sys.exit(f"index and headers disagree on {len(missing)} tensors, e.g. {sorted(missing)[:3]}")

    keys = {(g, d) for g, d, _ in groups}
    print("group\tdtype\tshape\tscale\tcount\tbytes")
    for (g, d, s), (c, b) in sorted(groups.items()):
        sib = g[: -len(".weight")] + ".scale" if g.endswith(".weight") else ""
        sib = next((f"{sib}:{dd}" for gg, dd in keys if gg == sib), "")
        print(f"{g}\t{d}\t{','.join(map(str, s))}\t{sib}\t{c}\t{b}")

    total = sum(b for _, b in groups.values())
    want = idx["metadata"]["total_size"]
    by_dtype = collections.Counter()
    for (_, d, _), (_, b) in groups.items():
        by_dtype[d] += b
    for d, b in by_dtype.most_common():
        print(f"# dtype {d}\t{b}\t{b / 1e9:.2f} GB\t{b / 2**30:.2f} GiB\t{100 * b / total:.1f}%")
    print(f"# tensors {len(names)}  total {total} = {total / 1e9:.2f} GB = {total / 2**30:.2f} GiB"
          f"  index total_size {want}  diff {total - want}")
    if abs(total - want) > 0.01 * want:
        sys.exit("FAIL: table does not reproduce the index total within 1%")


if __name__ == "__main__":
    main()
