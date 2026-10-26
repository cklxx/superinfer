"""Offline recount of an ownership TSV against raw cached safetensors metadata.

Only the TSV's declared intervals are consumed; byte counts come from shard
data_offsets. This checker does not generate cuts or import the ownership code.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headers", type=Path, required=True)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--missing", type=Path, required=True)
    args = parser.parse_args()
    index_path = args.headers / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    widths = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}
    tensors = {}
    header_hash = hashlib.sha256()
    for shard in sorted(set(index["weight_map"].values())):
        raw = (args.headers / (shard + ".json")).read_bytes()
        header_hash.update(shard.encode() + b"\0" + raw)
        intervals = []
        for name, meta in json.loads(raw).items():
            if name == "__metadata__":
                continue
            assert name not in tensors, ("duplicate header name", name)
            assert index["weight_map"][name] == shard, name
            lo, hi = meta["data_offsets"]
            assert hi - lo == math.prod(meta["shape"]) * widths[meta["dtype"]], name
            tensors[name] = (meta["dtype"], meta["shape"], hi - lo)
            intervals.append((lo, hi))
        intervals.sort()
        assert intervals[0][0] == 0
        assert all(a[1] == b[0] for a, b in zip(intervals, intervals[1:], strict=False)), shard
    assert tensors.keys() == index["weight_map"].keys()
    checkpoint_bytes = sum(t[2] for t in tensors.values())
    assert checkpoint_bytes == index["metadata"]["total_size"]

    rank_bytes, rank_rows = [0] * 8, [0] * 8
    rank_names = [set() for _ in range(8)]
    seen = set()
    row_errors = []
    lines = args.map.read_text().splitlines()
    for number, line in enumerate(lines[1:], 2):
        name, dtype, shape, count, axis, declared, owners = line.split("\t")
        shape = list(map(int, shape.split(",")))
        count = int(count)
        names = [name.replace("{e}", str(e)) for e in range(count)] if "{e}" in name else [name]
        assert len(names) == count and not seen.intersection(names), (number, line)
        seen.update(names)
        for concrete in names:
            assert tensors[concrete][:2] == (dtype, shape), (number, line, tensors[concrete])
        measured = sum(tensors[n][2] for n in names)
        if measured != int(declared):
            row_errors.append({"line": number, "row": line, "header_bytes": measured})
        extent = count if axis == "expert" else shape[int(axis)]
        assert (axis == "expert") == ("{e}" in name), (number, line)
        cuts, ranks = [], set()
        for owner in owners.split(";"):
            rank, span = owner.split(":")
            rank = int(rank)
            lo, hi = map(int, span.split("-"))
            assert 0 <= rank < 8 and rank not in ranks, (number, line)
            assert 0 <= lo < hi <= extent, (number, line)
            ranks.add(rank)
            cuts.append((lo, hi))
            rank_rows[rank] += 1
            if axis == "expert":
                selected = names[lo:hi]
                rank_bytes[rank] += sum(tensors[n][2] for n in selected)
                rank_names[rank].update(selected)
            else:
                assert measured % extent == 0, (number, line)
                rank_bytes[rank] += (hi - lo) * (measured // extent)
                rank_names[rank].update(names)
        cuts.sort()
        assert cuts[0][0] == 0 and cuts[-1][1] == extent, (number, line)
        assert all(a[1] == b[0] for a, b in zip(cuts, cuts[1:], strict=False)), (number, line)

    missing = sorted(tensors.keys() - seen)
    args.missing.write_text(
        "name\tdtype\tshape\tbytes\tshard\n"
        + "".join(
            f"{n}\t{tensors[n][0]}\t{','.join(map(str, tensors[n][1]))}\t{tensors[n][2]}\t{index['weight_map'][n]}\n" for n in missing
        )
    )
    report = {
        "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        "headers_sha256": header_hash.hexdigest(),
        "map_sha256": hashlib.sha256(args.map.read_bytes()).hexdigest(),
        "checkpoint_tensors": len(tensors),
        "checkpoint_bytes": checkpoint_bytes,
        "map_rows": len(lines) - 1,
        "map_tensors": len(seen),
        "map_header_bytes": sum(tensors[n][2] for n in seen),
        "rank_bytes": rank_bytes,
        "rank_rows": rank_rows,
        "rank_concrete_names": list(map(len, rank_names)),
        "rank_sum": sum(rank_bytes),
        "equals_checkpoint": sum(rank_bytes) == checkpoint_bytes,
        "missing_tensors": len(missing),
        "missing_bytes": sum(tensors[n][2] for n in missing),
        "names_on_multiple_ranks": sum(sum(n in owned for owned in rank_names) > 1 for n in seen),
        "overlapping_element_ranges": 0,
        "row_errors": row_errors,
    }
    print(json.dumps(report, indent=2))
    return int(bool(missing or row_errors or not report["equals_checkpoint"]))


if __name__ == "__main__":
    raise SystemExit(main())
