"""PREFILL-CHECK: a prompt prefilled in R-row passes decodes like the same prompt prefilled one token per pass.

    python -m superinfer.mpk.adapters.cpu.prefill_check [--root DIR] [--ratios 0,0,2,2] [--rows 8] [--prompt 37]

Chunked prefill (O3: the device kernel at max_num_batched_tokens = R) runs a prompt R tokens per pass, row t causal
to the window ending at its own position, every row's KV stored before any row gathers. The CPU runtime's R-row pass
(`CPURuntime.verify`, docs/reports/dspark-multirow.md) is that semantics. This plans a tiny synthetic V4.1 checkpoint
(`weights.write_synthetic`, its layers' compress ratios
`--ratios`, the release's first four: two dense, two compressed with an indexer, whose blocks complete inside
a pass; the ratio-1 layers 20-39 share layer 20's KV and need the 40-layer stack) at rows=1 and at rows=R, prefills the prompt token by token on the first and in R-row
passes on the second (the first token alone, then chunks of R), and decodes `--steps` greedy tokens on both. PASS
when the ids are equal and every step's |dlogit| is within 2^-7 of the largest |logit| (one BF16 step: an R-row GEMM
may sum in another order). Prints one line per step and `PREFILL-CHECK: PASS|FAIL`.

It does not model the device's fixed R rows: the CPU runtime sizes each pass by its tokens, so a decode pass has one
row and no stale rows. That a device task skips rows past num_tokens is checked on the device, not here.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from superinfer.engine._safetensors import load_checkpoint
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.bind import bind_runtime
from superinfer.mpk.builders.deepseek_v4_1 import R_MAX, build_v41_graph


def _runtime(root: Path, rows: int, prompt: list[int], steps: int) -> Any:
    index = weights.open_checkpoint(root)
    plan = build_v41_graph(index.config, seq_len=len(prompt), max_new=steps + 1, rows=rows)
    runtime = bind_runtime(plan, device="cpu", config=index.config, weights=weights.map_parameters(index, plan),
                           max_batch_size=1, max_model_len=len(prompt) + steps + 1)
    load_checkpoint(root, runtime.load_weight)
    return runtime


def _decode(runtime: Any, first: torch.Tensor, start: int, steps: int) -> list[torch.Tensor]:
    logits = [first]
    for i in range(steps):
        logits.append(runtime.decode([0], [int(logits[-1].argmax())], [start + i])[0])
    return logits


def run(root: Path, prompt: list[int], rows: int, steps: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """(token by token, R-row chunks): the logits of the prompt's last token, then of each decode step."""
    one = _runtime(root, 1, prompt, steps)
    whole = _decode(one, one.prefill(0, prompt), len(prompt), steps)
    chunked = _runtime(root, rows, prompt, steps)
    chunked.prefill(0, prompt[:1])
    start = 1
    while start < len(prompt):
        chunk = prompt[start:start + rows]
        last = chunked.verify(0, chunk, start)[-1]
        start += len(chunk)
    return whole, _decode(chunked, last, len(prompt), steps)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=Path("/data/tmp/prefill-check-tiny"))
    p.add_argument("--ratios", default="0,0,2,2", help="compress_ratios of the main layers: the release's first four (2: compressed + indexer)")
    p.add_argument("--rows", type=int, default=R_MAX)
    p.add_argument("--prompt", type=int, default=37, help="prompt tokens: not a multiple of R, so the last pass is short")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    try:
        torch.manual_seed(a.seed)
        if not (a.root / "config.json").exists():
            ratios = [int(r) for r in a.ratios.split(",")]
            mtp = weights.synthetic_config(len(ratios), 8, tiny=True)
            mtp = mtp.get("text_config", mtp)["compress_ratios"][len(ratios):]
            weights.write_synthetic(a.root, layers=len(ratios), seed=a.seed, tiny=True,
                                    widths={"compress_ratios": ratios + mtp})
        cfg = weights.open_checkpoint(a.root).config
        t = cfg.get("text_config", cfg)
        prompt = [(7 * i + 3) % (t["vocab_size"] - 1) + 1 for i in range(a.prompt)]
        print(f"PREFILL-CHECK model: {a.root}, {t['num_hidden_layers']} layers, sliding window {t['sliding_window']}, "
              f"compress ratios {t['compress_ratios'][:t['num_hidden_layers']]}; prompt {a.prompt} tokens in passes of "
              f"1 + {a.rows} rows, {a.steps} decode steps")
        whole, chunked = run(a.root, prompt, a.rows, a.steps)
        worst = step = 0.0
        for i, (w, c) in enumerate(zip(whole, chunked, strict=True)):
            d = float((w.double() - c.double()).abs().max())
            worst, step = max(worst, d), max(step, float(w.abs().max()) * 2 ** -7)
            print(f"PREFILL-CHECK {'prefill' if i == 0 else f'decode {i}'}: max |dlogit| {d:.3e}, id {int(c.argmax())} "
                  f"vs token by token {int(w.argmax())}")
        ids = [int(x.argmax()) for x in whole] == [int(x.argmax()) for x in chunked]
        ok = ids and worst <= step
        print(f"PREFILL-CHECK: {'PASS' if ok else 'FAIL'} rows {a.rows}, {a.prompt}-token prompt: ids "
              f"{'equal' if ids else 'differ'} over prefill + {a.steps} decode steps, max |dlogit| {worst:.3e} "
              f"(one BF16 step {step:.3e})")
        return 0 if ok else 1
    except Exception as exc:  # one verdict line, whatever failed
        print(f"PREFILL-CHECK: FAIL {type(exc).__name__}: {' '.join(str(exc).split())}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
