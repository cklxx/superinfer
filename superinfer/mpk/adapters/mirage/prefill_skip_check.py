"""PREFILL-SKIP-CHECK: MPK_PREFILL_SKIP's skip set on DSpark step graph task graphs, without a device.

    python -m superinfer.mpk.adapters.mirage.prefill_skip_check GRAPH.json [GRAPH.json ...]

Each GRAPH is a step graph's task graph (task_graph_rank<r>.json, which `wire --register-only ... --dspark-graph K
--compile-to DIR` writes). wire.prefill_skip picks the tasks a prefill pass before the prompt's last skips (the draft
and back parts, the block token row) and refuses (a) a task that runs and reads one's output, but eagle3_commit's
guarded drafts, and (b) a skipped task that reads what a later skipped task writes: state carried from the pass
before, which the skip would leave older. With neither, every task that runs in the last prefill pass and in decode
reads what it reads with the skip off: the skip changes no output. Whether the device's skip mechanism (the bit
table, the events fired without execution) does that is the node's prefill-skip A/B, not this check.

Prints one line per graph and `PREFILL-SKIP-CHECK: PASS|FAIL`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.port import WiringError


def check(path: Path) -> tuple[bool, str]:
    graph = json.loads(path.read_text())
    said: list[str] = []
    try:
        skip = wire.prefill_skip(graph, say=said.append)
    except WiringError as error:
        return False, f"{path}: {error}"
    if not skip:
        return False, f"{path}: no task skips (not a DSpark step graph?)"
    return True, f"{path}: {said[-1].removeprefix('PREFILL-SKIP: ')}; none read by a task that runs, none carried"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("graphs", type=Path, nargs="+", help="task_graph_rank<r>.json of a DSpark step graph")
    args = parser.parse_args(argv)
    results = [check(path) for path in args.graphs]
    for ok, line in results:
        print(f"PREFILL-SKIP-CHECK {'ok' if ok else 'FAIL'} {line}")
    passed = all(ok for ok, _ in results)
    print(f"PREFILL-SKIP-CHECK: {'PASS' if passed else 'FAIL'} {sum(ok for ok, _ in results)} of {len(results)} graphs")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
