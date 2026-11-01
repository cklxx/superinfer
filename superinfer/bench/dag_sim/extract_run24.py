# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Run 24's node trace laid onto run 27's graph topology (cross-run check).

    imgpy -I extract_run24.py SBDN.sqlite RUN27_NPZ OUT.npz

Run 24 has a node-level trace of the same verify / post-forward graphs (871 /
174 kernels; the kernel sequence in creation order equals run 27's up to JIT
name suffixes) but no captured topology. Per rank and launch, activities sorted
by graphNodeId are assigned to run 27's node indices of the same type (kernel,
memcpy, memset) in order, and every kernel's name stem must match. The result
has run 27's names/edges and run 24's timestamps.
"""

import sqlite3
import sys

import numpy as np
import regex as re

GRAPH = {"target_verify_b1_k5": 3086, "draft_post_forward": 3176}


def stem(name):
    return re.sub(r"_\d+\.\.\.$", "", str(name))


def main():
    db_path, ref_path, out = sys.argv[1:4]
    ref = np.load(ref_path)
    role = next(r for r in GRAPH if r in ref_path)
    names, types = ref["names"], ref["types"]
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    launches = db.execute(
        "SELECT globalPid, deviceId, correlationId, min(start) FROM "
        "CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId=? GROUP BY globalPid, deviceId, "
        "correlationId ORDER BY deviceId, min(start)",
        (GRAPH[role],),
    ).fetchall()
    devices = sorted({d for _, d, _, _ in launches})
    per_dev = {d: [x for x in launches if x[1] == d] for d in devices}
    n_launch = min(len(v) for v in per_dev.values())
    start = np.full((len(devices), n_launch, len(names)), -1, dtype=np.int64)
    end = np.full_like(start, -1)
    slots = {k: np.nonzero(types == k)[0] for k in (0, 1, 2)}
    for r, d in enumerate(devices):
        for li, (gpid, dev, corr, _) in enumerate(per_dev[d][:n_launch]):
            rows = {
                0: db.execute(
                    "SELECT a.graphNodeId, a.start, a.end, s.value FROM "
                    "CUPTI_ACTIVITY_KIND_KERNEL a "
                    "JOIN StringIds s ON s.id = a.shortName "
                    "WHERE a.globalPid=? AND a.deviceId=? AND a.correlationId=? "
                    "ORDER BY a.graphNodeId",
                    (gpid, dev, corr),
                ).fetchall()
            }
            for k, table in ((1, "MEMCPY"), (2, "MEMSET")):
                rows[k] = db.execute(
                    f"SELECT graphNodeId, start, end, '{table.lower()}' FROM "
                    f"CUPTI_ACTIVITY_KIND_{table} WHERE globalPid=? AND deviceId=? AND "
                    "correlationId=? ORDER BY graphNodeId",
                    (gpid, dev, corr),
                ).fetchall()
            for k, got in rows.items():
                assert len(got) == len(slots[k]), (role, k, len(got), len(slots[k]))
                for i, (_, s, e, name) in zip(slots[k], got):
                    if k == 0:
                        assert stem(name) == stem(names[i]), (name, names[i])
                    start[r, li, i], end[r, li, i] = s, e
    first = np.where(start > 0, start, np.iinfo(np.int64).max).min(2)[:, 1:]
    assert (np.ptp(first, 0) < 1_000_000).all(), "launch i differs by rank"
    np.savez_compressed(
        out,
        names=names,
        types=types,
        edges=ref["edges"],
        start=start,
        end=end,
        devices=np.array(devices),
    )
    print(f"{role}: run 24 {len(devices)} ranks x {n_launch} launches mapped")


if __name__ == "__main__":
    main()
