# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Extract per-launch node timings of the retained serving graphs (run 27).

    imgpy -I extract.py CAPTURE.sqlite TOPOLOGY_DIR JOIN_BUNDLE OUT.npz

For each role graph (target verify, draft post-forward) and rank, joins every
launch's trace activities to topology nodes with the bundle's own
join_trace.join() (si-spec's critical_path.py does the same; full-completion
edges may start up to 96 ns, 3 timestamp ticks, before their predecessor ends).
Writes one npz per role with:
  names[node], types[node], edges[src_index, dst_index, type],
  start/end[rank, launch, node] in ns (-1 for untraced event nodes),
  rank devices and per-launch correlation ids.
Node index = position in the topology's node list. All four ranks must have
the same node types and kernel names at every index, so a node index names the
same graph node on every rank. Launch i is the same step on every rank
(checked from launch 1 on: launch start times on the shared trace timeline
agree within 1 ms; launch 0 follows cudaProfilerStart).
"""

import collections
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

TICK_TOLERANCE_NS = 96


def load_join(bundle: Path):
    spec = importlib.util.spec_from_file_location(
        "join_trace", bundle / "join_trace.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    strict = m.require
    m.require = lambda ok, text: (
        None if ok or text.startswith("full-completion") else strict(ok, text)
    )
    return m


def kernel_names(db, gpid, dev, corr):
    out = {}
    q = (
        "SELECT a.graphNodeId, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL a JOIN "
        "StringIds s ON s.id = a.shortName WHERE a.globalPid=? AND a.deviceId=? "
        "AND a.correlationId=?"
    )
    out.update(dict(db.execute(q, (gpid, dev, corr))))
    for table in ("MEMCPY", "MEMSET"):
        q = (
            f"SELECT graphNodeId FROM CUPTI_ACTIVITY_KIND_{table} WHERE globalPid=? "
            "AND deviceId=? AND correlationId=?"
        )
        out.update({r[0]: table.lower() for r in db.execute(q, (gpid, dev, corr))})
    return out


def main():
    sqlite_path, topo_dir, bundle, out = map(Path, sys.argv[1:5])
    jt = load_join(bundle)
    db = sqlite3.connect(sqlite_path.resolve().as_uri() + "?mode=ro", uri=True)
    roles = collections.defaultdict(list)
    for meta_file in sorted(topo_dir.glob("*-graphs.jsonl")):
        for line in meta_file.read_text().splitlines():
            meta = json.loads(line)
            if meta.get("retained") and meta["topology_status"] == "captured":
                topo = json.loads(
                    (topo_dir / f"{meta['pid']}-{meta['sequence']}.json").read_text()
                )
                roles[topo["role"]].append(topo)
    for role, topos in roles.items():
        topos.sort(key=lambda t: t["device"])
        ref = topos[0]
        index = [{n["id"]: i for i, n in enumerate(t["nodes"])} for t in topos]
        types = np.array([n["type"] for n in ref["nodes"]])
        for t in topos[1:]:
            assert [n["type"] for n in t["nodes"]] == types.tolist(), "node types"
            assert len(t["edges"]) == len(ref["edges"])
        edges = np.array(
            [[index[0][e["src"]], index[0][e["dst"]], e["type"]] for e in ref["edges"]]
        )
        for k, t in enumerate(topos[1:], 1):
            other = sorted(
                (index[k][e["src"]], index[k][e["dst"]], e["type"]) for e in t["edges"]
            )
            assert other == sorted(map(tuple, edges.tolist())), "edges differ by rank"
        starts, ends, corrs, names = [], [], [], None
        for k, topo in enumerate(topos):
            gpid = db.execute(
                "SELECT DISTINCT globalPid FROM PROCESSES WHERE pid=?", (topo["pid"],)
            ).fetchall()
            assert len(gpid) == 1
            gpid = gpid[0][0]
            launches = db.execute(
                "SELECT deviceId, contextId, correlationId FROM "
                "CUPTI_ACTIVITY_KIND_KERNEL WHERE globalPid=? AND graphId=? GROUP BY "
                "deviceId, contextId, correlationId ORDER BY min(start)",
                (gpid, topo["exec_graph_id"]),
            ).fetchall()
            s = np.full((len(launches), len(types)), -1, dtype=np.int64)
            e = np.full_like(s, -1)
            rank_names = None
            for li, (dev, ctx, corr) in enumerate(launches):
                r = jt.join(db, topo, gpid, dev, ctx, corr)
                gaps = [
                    g["observed_completion_to_start_ns"]
                    for g in r["edges"]
                    if g["observed_completion_to_start_ns"] is not None
                ]
                assert min(gaps) >= -TICK_TOLERANCE_NS
                by_trace = kernel_names(db, gpid, dev, corr)
                launch_names = ["event"] * len(types)
                for n in r["nodes"]:
                    i = index[k][n["topology_id"]]
                    s[li, i], e[li, i] = n["start"], n["end"]
                    launch_names[i] = by_trace.get(n["trace_id"], "?")
                if rank_names is None:
                    rank_names = launch_names
                assert launch_names == rank_names, "kernel names change by launch"
            if names is None:
                names = rank_names
            assert rank_names == names, f"kernel names differ on rank {k}"
            starts.append(s)
            ends.append(e)
            corrs.append([c for _, _, c in launches])
        n_launch = min(len(s) for s in starts)
        start = np.stack([s[:n_launch] for s in starts])
        end = np.stack([e[:n_launch] for e in ends])
        # launch 0 is the first after cudaProfilerStart (starts differ by rank)
        first = np.where(start > 0, start, np.iinfo(np.int64).max).min(2)[:, 1:]
        assert (np.ptp(first, 0) < 1_000_000).all(), "launch i differs by rank"
        np.savez_compressed(
            out.parent / f"{out.stem}-{role}.npz",
            names=np.array(names),
            types=types,
            edges=edges,
            start=start,
            end=end,
            devices=np.array([t["device"] for t in topos]),
            correlations=np.array([c[:n_launch] for c in corrs]),
        )
        print(
            f"{role}: {len(topos)} ranks x {n_launch} launches x {len(types)} nodes, "
            f"{len(edges)} edges"
        )


if __name__ == "__main__":
    main()
