"""The device weight budget of a V4.1 MPK run, checked before anything loads (scripts/run-v41-mpk.sh, step mpk).

    python -m superinfer.mpk.adapters.mirage.budget <model-dir | config.json> [--max-model-len 4096] [--budget-gb 66]

It builds the plan the engine serves (`_mpk_v41.map_checkpoint`: batch 1, seq_len max_model_len - 1, the release's
FP8/FP4 kept packed) and lays out its weights as `MirageRuntime` loads them: `weights.PlanWeightBuffers`, every plan
weight once at its fused shape, here on torch's meta device so nothing is allocated. Then it adds what wiring adds:
the FP8 scales expanded from one byte per 32 x 32 block to one per row and 32 values (`bind.device_weight_bytes`).
It prints one line,

    PLANNED WEIGHTS: <bytes> B = <GB> GB on the device (<stored> B stored in <slots> slots + <expansion> B FP8 row
    scales), budget <budget> GB

and exits 0 within the budget, 1 above it ("REFUSED: ..."), 2 when the plan does not map. A config.json path (no
shards) maps against the release's tensor headers, or the fixture's when the config is a fixture (`fixture` key):
the same index `wire --register-only` uses. The 66 GB default is the 14:44 ruling for the G3 fixture at 2048 + 256.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

BUDGET_GB = 66.0


def planned(source: Path, max_model_len: int) -> dict[str, Any]:
    """The plan's device weight bytes, as `MirageRuntime` will hold them, for a model dir or a config.json."""
    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes
    from superinfer.mpk.builders import weights
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

    if source.is_dir():
        from superinfer.engine._mpk_v41 import map_checkpoint, require_builder
        from superinfer.engine.mpk import MPKEngineConfig

        config = MPKEngineConfig(model_path=str(source), served_model_name="budget", model_family="deepseek_v4_1",
                                 max_model_len=max_model_len)
        plan, pmap = map_checkpoint(config, require_builder())
    else:
        from superinfer.mpk.builders import fixture

        cfg = json.loads(source.read_text())
        plan = build_v41_graph(cfg, batch=1, seq_len=max(max_model_len - 1, 1), max_new=1, device="cuda")
        index = fixture.fixture_index(cfg) if "fixture" in cfg else weights.release_index(cfg)
        pmap = weights.map_parameters(index, plan, packed_weights=True)
        if pmap.unmapped_ops:
            raise weights.UnmappedOpError(f"{len(pmap.unmapped_ops)} plan ops have no checkpoint tensor "
                                          f"(first: {pmap.unmapped_ops[0]})")
    buffers = weights.PlanWeightBuffers(plan, pmap, "meta")
    stored, device = buffers.nbytes(), device_weight_bytes(plan, pmap)
    if stored != pmap.resident_bytes():  # the loader's layout and the map's count must agree to the byte
        raise weights.FusionError(f"weight buffers hold {stored} B, the parameter map counts {pmap.resident_bytes()}")
    return {"device_bytes": device, "stored_bytes": stored, "slots": len(buffers._slots),
            "row_scale_bytes": device - stored, "ops": len(plan.ops)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="planned device weight bytes of a V4.1 MPK run, against a budget")
    p.add_argument("source", type=Path, help="a checkpoint directory, or a config.json (release or fixture)")
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--budget-gb", type=float, default=BUDGET_GB)
    a = p.parse_args(argv)
    try:
        got = planned(a.source, a.max_model_len)
    except Exception as exc:  # absent shard, unmapped op, dtype or packed refusal, layout mismatch: one line
        print(f"PLANNED WEIGHTS: unavailable: {type(exc).__name__}: {exc}")
        return 2
    gb = got["device_bytes"] / 1e9
    print(f"PLANNED WEIGHTS: {got['device_bytes']} B = {gb:.3f} GB on the device ({got['stored_bytes']} B stored in "
          f"{got['slots']} slots + {got['row_scale_bytes']} B FP8 row scales), {got['ops']} plan ops, max_model_len "
          f"{a.max_model_len}, budget {a.budget_gb:g} GB")
    if gb > a.budget_gb:
        print(f"REFUSED: planned weights {gb:.3f} GB exceed the {a.budget_gb:g} GB budget by "
              f"{gb - a.budget_gb:.3f} GB; nothing was loaded")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
