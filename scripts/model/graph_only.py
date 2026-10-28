"""Write a register-only build's task graph (task_graph_rank0.json) without nvcc: wire's CLI, stopped at the nvcc
call as wire's own _compile_through_nvcc stops after it.

    python scripts/model/graph_only.py --register-only CONFIG --packed --world 4 --rank 0 --compile-to DIR [wire args]

Prints `GRAPH-ONLY <path> <bytes>`; the model (r6sim.py) reads that file.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, NoReturn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from superinfer.mpk.adapters.mirage import wire  # noqa: E402
from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm  # noqa: E402


class _Stop(Exception):
    pass


def graph_only(pk: Any, output_dir: Path, **capture: Any) -> NoReturn:
    """pk.compile up to its nvcc call (codegen and the task graph json written), then stop."""
    real = pkm.subprocess.check_call

    def stop(*args: Any, **kw: Any) -> int:
        raise _Stop

    pkm.subprocess.check_call = stop
    try:
        pk.compile(output_dir=str(output_dir), **capture)
    except _Stop:
        g = Path(output_dir) / "task_graph_rank0.json"
        if not g.is_file():
            print("GRAPH-ONLY: FAIL missing", g)
            raise SystemExit(1) from None
        print("GRAPH-ONLY", g, g.stat().st_size)
        # This CLI stops before nvcc; returning to wire would require a compiled .so and report failure.
        raise SystemExit(0) from None
    finally:
        pkm.subprocess.check_call = real
        pk.__finalized__ = True
    raise RuntimeError("graph-only compile did not reach the nvcc stop")


if __name__ == "__main__":
    wire._compile_through_nvcc = graph_only
    sys.exit(wire.main(sys.argv[1:]))
