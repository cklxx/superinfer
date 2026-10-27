"""Store the strided rank slices of a manifest rank cache contiguously, so every tensor loads in one read.

    MPK_MOE_LAYOUT=tp W4A8_LOCAL_DIR=$REL bash scripts/bench-eight-w4a8.sh --fetch-only --world 4 --model DIR
    MPK_MOE_LAYOUT=tp .venv/bin/python scripts/stored_rank_cache.py --model DIR --world 4

A manifest (`--fetch-only`, no copy) points every rank tensor into the release snapshot. Under MPK_MOE_LAYOUT=tp,
each routed expert's w2 slice is 5120 runs of 288 bytes, 157.8 M runs per rank at world 4. This writes each
rank's strided slices once, contiguously, into DIR/<rev>/rank-<r>/stored.bin, and the manifest beside it,
rank-<r>.stored.manifest.json. Its entries for those tensors read stored.bin (`stored: true`); every other entry
still reads the snapshot. Each source tensor is read once for all ranks. The stored manifest records the layout,
the world and the sha256 of the manifest it was made from. fetch() (bench_eight_w4a8.py) links rank-<r>/manifest.json
to it when all three still match the manifest it has just written, and to the plain manifest otherwise. Before
the link moves, a sample of tensors is read back through both manifests and compared byte for byte.

Last line: `STORED-CACHE: PASS <world> ranks, <n> strided tensors, <GB> GB per rank stored in <s> s (<MB/s>
read); MoE layout <layout>; <dir>` or `STORED-CACHE: FAIL <why>`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.bench_eight_w4a8 import REV  # noqa: E402
from superinfer.engine._manifest import ranges, read_tensor  # noqa: E402
from superinfer.mpk.builders.tp_shard import moe_layout  # noqa: E402
from superinfer.mpk.builders.weights import _WIDTH  # noqa: E402

SAMPLE = 24  # tensors read back through both manifests before the link moves


def stamp(cache: Path, rank: int, world: int) -> dict:
    raw = (cache / f"rank-{rank}.manifest.json").read_bytes()
    return {"layout": moe_layout(), "world": world, "from_sha256": hashlib.sha256(raw).hexdigest()}


def strided(entry: dict) -> bool:
    """More than one byte run: a slice that does not cut the tensor's leading rows."""
    spans = ranges(entry["shape"], tuple(slice(*s) for s in entry["slice"]), _WIDTH[entry["dtype"]])
    next(spans, None)
    return next(spans, None) is not None


def nbytes(entry: dict) -> int:
    n = _WIDTH[entry["dtype"]]
    for lo, hi in entry["slice"]:
        n *= hi - lo
    return n


def main(argv: list[str] | None = None) -> int:
    import numpy as np

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True, help="the rank cache (bench-eight-w4a8.sh --model)")
    p.add_argument("--world", type=int, choices=(4, 8), required=True)
    a = p.parse_args(argv)
    say = lambda what: print(f"STORED-CACHE: {what}", flush=True)  # noqa: E731
    cache = a.model / REV
    t0 = time.monotonic()
    try:
        manifests = [json.loads((cache / f"rank-{r}.manifest.json").read_text()) for r in range(a.world)]
    except FileNotFoundError as e:
        say(f"FAIL no manifest {e.filename}: run bench-eight-w4a8.sh --fetch-only --world {a.world} first")
        return 1
    if any(m.get("world") != a.world for m in manifests):
        say(f"FAIL the manifests are not of world {a.world}")
        return 1
    names = sorted(n for n, e in manifests[0]["tensors"].items() if strided(e))
    if any(n not in m["tensors"] for m in manifests for n in names):
        say("FAIL the ranks' manifests do not name the same strided tensors")
        return 1
    need = sum(nbytes(m["tensors"][n]) for m in manifests for n in names)
    free = shutil.disk_usage(cache).free
    if free < need * 1.05:
        say(f"FAIL {free / 1e9:.1f} GB free in {cache}, the stored slices need {need / 1e9:.1f}")
        return 1
    print(f"stored: {len(names)} strided tensors, {need / a.world / 1e9:.2f} GB per rank, layout {moe_layout()}",
          flush=True)
    stamps = [stamp(cache, r, a.world) for r in range(a.world)]
    outs = [open(cache / f"rank-{r}" / "stored.bin.part", "wb") for r in range(a.world)]  # noqa: SIM115
    offsets = [0] * a.world
    stored = [dict(m, tensors=dict(m["tensors"]), stored=s) for m, s in zip(manifests, stamps, strict=True)]
    read = 0
    try:
        for i, name in enumerate(names):
            e0 = manifests[0]["tensors"][name]
            width = _WIDTH[e0["dtype"]]
            lo, hi = e0["data_offsets"]
            fd = os.open(e0["source"], os.O_RDONLY)
            try:
                whole = os.pread(fd, hi - lo, e0["data_start"] + lo)
            finally:
                os.close(fd)
            if len(whole) != hi - lo:
                raise ValueError(f"short read: {name}")
            read += len(whole)
            shape = list(e0["shape"])
            view = np.frombuffer(whole, dtype=np.uint8).reshape(*shape[:-1], shape[-1] * width)
            for r, m in enumerate(manifests):
                e = m["tensors"][name]
                if (e["source"], e["data_start"], e["data_offsets"]) != (e0["source"], e0["data_start"], e0["data_offsets"]):
                    raise ValueError(f"{name}: the ranks' manifests read different source bytes")
                cut = [slice(*s) for s in e["slice"]]
                cut[-1] = slice(cut[-1].start * width, cut[-1].stop * width)
                data = np.ascontiguousarray(view[tuple(cut)]).tobytes()
                outs[r].write(data)
                stored[r]["tensors"][name] = dict(e, source=str((cache / f"rank-{r}" / "stored.bin").resolve()),
                                                  data_start=0, data_offsets=[offsets[r], offsets[r] + len(data)],
                                                  stored=True)
                offsets[r] += len(data)
            if i % 2000 == 0:
                print(f"stored: {i}/{len(names)} tensors, {read / 1e9:.1f} GB read, {time.monotonic() - t0:.0f} s",
                      flush=True)
    finally:
        for f in outs:
            f.close()
    for r in range(a.world):
        (cache / f"rank-{r}" / "stored.bin.part").replace(cache / f"rank-{r}" / "stored.bin")
    # read back a sample through both manifests before anything links to the stored one
    rng = random.Random(0)
    sample = sorted(set(names[:2] + names[-2:] + rng.sample(names, min(SAMPLE, len(names)))))
    for r in range(a.world):
        for name in sample:
            if read_tensor(stored[r], name) != read_tensor(manifests[r], name):
                say(f"FAIL rank {r}: {name} reads back differently from stored.bin")
                return 1
        path = cache / f"rank-{r}.stored.manifest.json"
        path.with_suffix(".part").write_text(json.dumps(stored[r], sort_keys=True, separators=(",", ":")))
        path.with_suffix(".part").replace(path)
        link = cache / f"rank-{r}" / "manifest.json"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(Path("..") / path.name)
    s = time.monotonic() - t0
    say(f"PASS {a.world} ranks, {len(names)} strided tensors, {offsets[0] / 1e9:.2f} GB per rank stored in {s:.0f} s "
        f"({read / 1e6 / max(s, 1e-9):.0f} MB/s read); {len(sample)} read back on every rank; MoE layout "
        f"{moe_layout()}; {cache}")
    return 0



if __name__ == "__main__":
    sys.exit(main())
