"""Print the attention shapes the microbench measures, one JSON line per (impl, batch, context).

The shapes are the M2 grid of `superinfer.bench.kernels` (`ATTENTION_BATCH` x `ATTENTION_CONTEXT` over
`attention_shape(config)`): `batch` query rows, each attending `topk = min(index_topk, context)` of its own
`context` KV slots, `batch * context` slots in all. Until the KX-microbench harness lands, this list is what
it consumes: `python -m superinfer.kernels.attention --model <checkpoint dir>`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from superinfer.bench import shapes as S
from superinfer.kernels.attention import IMPLEMENTATIONS, SHIPPED

V41_CONFIG = Path(__file__).resolve().parents[3] / "tests" / "server" / "models" / "checkpoints" / "deepseek_v4_1"


def cases(cfg: dict) -> list[dict]:
    att = S.attention_shape(cfg)
    return [
        {"role": "attention", "impl": impl, "shipped": impl == SHIPPED, "batch": batch, "context": context,
         "kv_slots": batch * context, "topk": min(att.topk.value, context), "shape": att.as_json()}
        for impl in IMPLEMENTATIONS
        for context in S.ATTENTION_CONTEXT
        for batch in S.ATTENTION_BATCH
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=V41_CONFIG, help="checkpoint directory with config.json")
    args = parser.parse_args(argv)
    for case in cases(S.load_config(args.model)):
        print(json.dumps(case))


if __name__ == "__main__":
    main()
