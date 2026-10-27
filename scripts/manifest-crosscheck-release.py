"""Check the rank-manifest route against the real release shard headers, without payload bytes.

Usage: python scripts/manifest-crosscheck-release.py HEADER_DIR [CACHED_JSON_DIR] [--world N]

--world (default 8) is the number of ranks cut; MPK_MOE_LAYOUT (ep, the default, or tp) the routed experts' layout,
which every cut function reads (tp_shard.moe_layout): whole experts per rank, or a column slice of every expert.

HEADER_DIR holds config.json and the 48 `<shard>.header` files exactly as fetch() caches them: the 8-byte length
prefix followed by the header JSON, range-fetched from the pinned revision. CACHED_JSON_DIR (optional) is the older
`<shard>.json` cache audited by manifest-crosscheck-metadata.py; its JSON must parse to the same headers.
Prints one JSON summary to stdout, the MANIFEST-CHECK line to stderr, and exits 1 on any mismatch.
"""
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from superinfer.engine._manifest import ranges  # noqa: E402
from superinfer.mpk.builders.tp_shard import moe_layout, rank_bytes, rank_slice  # noqa: E402
from superinfer.mpk.builders.weights import _WIDTH, release_index  # noqa: E402


def bench_module():
    spec = importlib.util.spec_from_file_location("crosscheck_bench", ROOT / "scripts/bench_eight_w4a8.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VISION = ("vision.", "aligner.", "image_")


def flat(index, shape):
    return sum(i * math.prod(shape[k + 1:]) for k, i in enumerate(index))


def main(argv):
    world = 8
    if "--world" in argv:
        at = argv.index("--world")
        world = int(argv[at + 1])
        argv = argv[:at] + argv[at + 2:]
    root = Path(argv[0])
    cached = Path(argv[1]) if len(argv) > 1 else None
    errors = []
    headers = {}
    for path in sorted(root.glob("*.header")):
        raw = path.read_bytes()
        length = struct.unpack("<Q", raw[:8])[0]
        if len(raw) != 8 + length:
            errors.append([path.name, "header length prefix disagrees with file size"])
        header = json.loads(raw[8:])
        name = path.name.removesuffix(".header")
        if cached is not None and json.loads((cached / (name + ".json")).read_bytes()) != header:
            errors.append([name, "cached header JSON differs from range-fetched header"])
        headers[name] = (raw, header)
    config = json.loads((root / "config.json").read_text())
    experts = config.get("text_config", config)["n_routed_experts"]
    allowed = release_index().tensors
    table = [(t, e["dtype"], e["shape"]) for _, h in headers.values() for t, e in h.items() if t != "__metadata__"]
    released = {t.removeprefix("model.") for t, _, _ in table}
    # The vision tower is outside the text-model allowlist by design (weights.RELEASE_TENSORS); both routes skip it.
    vision = sorted(t for t in released if t.startswith(VISION))
    dropped = sorted(t for t in released if t not in allowed and not t.startswith(("mtp.",) + VISION))
    missing = sorted(t for t in allowed if t not in released and not t.startswith("mtp."))
    errors += [[t, "released tensor outside the manifest allowlist"] for t in dropped]
    table = [row for row in table if not row[0].removeprefix("model.").startswith(VISION)]
    errors += [[t, "allowlisted tensor absent from release"] for t in missing]

    bench = bench_module()
    cache = Path("/nonexistent-cache")
    held = {}
    summary = {"shards": len(headers), "tensors": len(table), "experts": experts, "ranks": {},
               "vision_tensors_skipped": len(vision), "world": world, "moe_layout": moe_layout()}
    for rank in range(world):
        manifest, total = bench.rank_manifest(headers, "/nonexistent-source", cache, rank, experts, world)
        manifest = json.loads(json.dumps(manifest, sort_keys=True, separators=(",", ":")))  # as written to disk
        want = {t for t, _, shape in table if not t.removeprefix("model.").startswith("mtp.")
                and rank_slice(t, shape, rank, world, experts) is not None}
        if set(manifest["tensors"]) != want:
            errors.append([rank, "tensor set", sorted(set(manifest["tensors"]) ^ want)[:10]])
        intervals = high = 0
        for tensor, entry in manifest["tensors"].items():
            shard = Path(entry["source"]).name
            raw, header = headers[shard]
            shape, width = entry["shape"], _WIDTH[entry["dtype"]]
            sl = rank_slice(tensor, shape, rank, world, experts)
            if entry["data_start"] != 8 + struct.unpack("<Q", raw[:8])[0] or entry["data_offsets"] != \
                    header[tensor]["data_offsets"] or entry["slice"] != [[s.start, s.stop] for s in sl]:
                errors.append([rank, tensor, "entry differs from header/rank_slice"])
            spans = list(ranges(shape, tuple(slice(*s) for s in entry["slice"]), width))
            want_bytes = math.prod(s.stop - s.start for s in sl) * width
            got_bytes = sum(hi - lo for lo, hi in spans)
            ordered = all(a[1] <= b[0] for a, b in zip(spans, spans[1:])) and all(lo < hi for lo, hi in spans)
            if got_bytes != want_bytes or not ordered:
                errors.append([rank, tensor, "intervals", got_bytes, want_bytes])
            elif spans:
                first = flat([s.start for s in sl], shape) * width
                last = (flat([s.stop - 1 for s in sl], shape) + 1) * width
                end = entry["data_offsets"][1] - entry["data_offsets"][0]
                if spans[0][0] != first or spans[-1][1] != last or last > end:
                    errors.append([rank, tensor, "interval bounds", spans[0], spans[-1], first, last])
                high += entry["data_start"] + entry["data_offsets"][0] + spans[-1][1] > 2**31
            intervals += len(spans)
            held.setdefault(tensor, []).append(sl)
        oracle = rank_bytes([(t.removeprefix("model."), d, s) for t, d, s in table], rank, world, experts)
        if total != oracle:
            errors.append([rank, "payload bytes", total, oracle])
        summary["ranks"][rank] = dict(tensors=len(manifest["tensors"]), payload_bytes=total,
                                      rank_bytes=oracle, intervals=intervals, reads_past_2_31=high,
                                      manifest_bytes=len(json.dumps(manifest, sort_keys=True,
                                                                   separators=(",", ":"))))
    # Every non-MTP element is held by some rank: split tensors tile their axis, the rest are whole.
    for tensor, shape in ((t, s) for t, _, s in table if not t.removeprefix("model.").startswith("mtp.")):
        cuts = held.get(tensor, [])
        whole = tuple(slice(0, n) for n in shape)
        if any(c == whole for c in cuts) or not shape:
            continue
        axes = {k for c in cuts for k, s in enumerate(c) if s != whole[k]}
        if len(axes) != 1:
            errors.append([tensor, "not covered", len(cuts)])
            continue
        axis = axes.pop()
        pos = 0
        for s in sorted((c[axis] for c in cuts), key=lambda s: s.start):
            if s.start != pos:
                break
            pos = s.stop
        if pos != shape[axis]:
            errors.append([tensor, "split does not tile its axis", axis, pos, shape[axis]])
    summary["mismatches"] = len(errors)
    summary["errors"] = errors[:50]
    print(json.dumps(summary, indent=1, sort_keys=True))
    verdict = "PASS" if not errors else "FAIL"
    per = ", ".join(f"{r['payload_bytes'] / 1e9:.3f}" for r in summary["ranks"].values())
    print(f"MANIFEST-CHECK: {verdict} {len(errors)} mismatches over {world} ranks of {len(table)} release text tensors; "
          f"MoE layout {moe_layout()}; payload GB per rank {per}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
