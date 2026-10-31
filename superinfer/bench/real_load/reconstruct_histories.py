# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rebuild the frozen archive from checksum-pinned published parquet shards."""

import argparse
import gzip
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import regex as re

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("output", type=Path, help="Fresh histories.json.gz output path")
p.add_argument(
    "--manifest",
    type=Path,
    default=Path(__file__).resolve().parents[2]
    / "reports/data/real-load/manifest.json",
)
p.add_argument("--shard-dir", type=Path, action="append", default=[])
p.add_argument(
    "--download-dir", type=Path, help="Opt in to ~877MB download; new directory"
)
p.add_argument("--base-url", default="https://huggingface.co")
p.add_argument("--deps", help="Optional trusted installed dependency directory")
a = p.parse_args()
if a.deps:
    sys.path.append(a.deps)
import pyarrow.parquet as pq  # noqa: E402

manifest = json.loads(a.manifest.read_text())
assert manifest["dataset"] == "SWE-bench/SWE-smith-trajectories"
assert manifest["revision"] == "08e109b4a59eaeebf80e4675cd125d42e7ac99a4"
assert not a.output.exists(), "refuse to overwrite an archive"
expected = {s["name"]: s["sha256"] for s in manifest["shards"]}
used = sorted({r["shard"] for r in manifest["requests"]})
histories = {}
created_download_dir = False
for name in used:
    assert re.fullmatch(r"tool-\d{5}-of-00008\.parquet", name), name
    candidates = [d / name for d in a.shard_dir if (d / name).is_file()]
    if candidates:
        shard = candidates[0]
    elif a.download_dir is not None:
        if not created_download_dir:
            a.download_dir.mkdir(parents=True, exist_ok=False)
            created_download_dir = True
        shard = a.download_dir / name
        url = (
            f"{a.base_url.rstrip('/')}/datasets/{manifest['dataset']}/resolve/"
            f"{manifest['revision']}/data/{name}"
        )
        with (
            urllib.request.urlopen(url, timeout=120) as response,
            shard.open("xb") as f,
        ):
            while chunk := response.read(8 * 1024 * 1024):
                f.write(chunk)
    else:
        raise FileNotFoundError(
            f"{name}: supply --shard-dir or opt in with --download-dir"
        )
    with shard.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    assert digest == expected[name], (name, digest)
    table = pq.read_table(shard, columns=["traj_id", "messages"]).to_pylist()
    for row in manifest["requests"]:
        if row["shard"] != name or row["traj_id"] in histories:
            continue
        source = table[row["row"]]
        assert source["traj_id"] == row["traj_id"]
        histories[row["traj_id"]] = [
            {"role": m["role"], "content": m["content"]}
            for m in json.loads(source["messages"])
        ]
    print(f"SHARD PASS: {name}", flush=True)
with (
    a.output.open("xb") as f,
    gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as g,
):
    g.write(json.dumps(histories, ensure_ascii=False).encode())
sha = hashlib.sha256(a.output.read_bytes()).hexdigest()
assert sha == manifest["histories_sha256"], ("archive mismatch", sha)
print(f"RECONSTRUCT PASS: {len(histories)} histories; sha256={sha}")
