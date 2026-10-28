"""The CPU runtime on a reference-check cut of the release, without or with the reference's activation quant
(SI_CPU_ACT_QUANT) and its compressed-KV FP4 (SI_CPU_KV_FP4), scored against that cut's reference.json
(scripts/node-reference-check.sh writes it):

  SI_CPU_ACT_QUANT=0|1 SI_CPU_KV_FP4=0|1 python scripts/cpu_act_quant.py REL RUN_DIR OUT.json [--world 4] [--threads N]

RUN_DIR is a reference-check run (reference.json: its layer count, prompt and per-step fp32 top-5; mpk-ids.json: the
device's 32 greedy ids, which both sides were fed). The plan is cut to those layers with Engram dropped, as the device
run was, and runs the same ids at the same positions. Per step it records our logits at the reference's top-5 ids,
our argmax and its reference logit when it is in the top-5, and how far the reference's argmax is from ours. Last
line:
  CPU-ACT-QUANT: act_quant 0|1, kv_fp4 0|1, layers N, P in S steps: argmax = reference's S'/S, = device's D/S, max |dlogit| top-5
  ..., mean ..., max deficit ... at step ..., margin error max ..., <s> s (<s/row> per row)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rel", type=Path)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    ref = json.loads((args.run_dir / "reference.json").read_text())
    ids = json.loads((args.run_dir / "mpk-ids.json").read_text())
    prompt, steps = ref["prompt"], ref["steps"]
    os.environ["W4A8_DIAG_LAYERS"] = str(ref["layers"])

    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.adapters.cpu import runtime as cpu
    from superinfer.mpk.adapters.mirage import diagnostic
    from superinfer.mpk.builders.bind import bind_runtime
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.weights import map_parameters, open_checkpoint

    t0 = time.perf_counter()
    index = open_checkpoint(args.rel)
    cfg = diagnostic.config(index.config)
    plan = build_v41_graph(cfg, seq_len=len(prompt), max_new=len(steps), drop_engram_layers=True,
                           **diagnostic.plan_options())
    rt = bind_runtime(plan, device="cpu", max_batch_size=1, max_model_len=len(prompt) + len(steps),
                      weights=map_parameters(index, plan), config=cfg, world=args.world)
    load_checkpoint(args.rel, rt.load_weight,
                    wanted=lambda name: name in rt.weights.entries or name in rt.weights.scale_of)
    t1 = time.perf_counter()
    print(f"loaded {ref['layers']} layers, world {args.world}, in {t1 - t0:.0f} s; act_quant {int(cpu.ACT_QUANT)}, "
          f"kv_fp4 {int(cpu.KV_FP4)}", flush=True)

    rows = []
    for s, step in enumerate(steps):
        logits = rt.prefill(0, prompt) if s == 0 else rt.decode([0], [ids[s - 1]], [len(prompt) + s - 1])[0]
        logits = logits.float()
        top, top_logits = step["top"], step["top_logits"]
        ours = logits[top].tolist()
        arg = int(logits.argmax())
        rows.append({
            "step": s, "argmax": arg, "ref_argmax": top[0], "device": step["mpk"],
            "at_ref_top": ours, "dlogit": [a - b for a, b in zip(ours, top_logits, strict=True)],
            # how far the reference's argmax is below ours, in our logits (0 when they agree)
            "deficit": float(logits.max()) - ours[0],
            # our argmax in the reference's logits, below its argmax; None when outside the reference's top-5
            "ref_deficit": top_logits[0] - top_logits[top.index(arg)] if arg in top else None,
            "margin_err": (ours[0] - ours[1]) - (top_logits[0] - top_logits[1]),
            "t": time.perf_counter() - t1,
        })
        print(f"step {s}: argmax {arg} ref {top[0]} device {step['mpk']} deficit {rows[-1]['deficit']:.3f} "
              f"max|dlogit| {max(abs(d) for d in rows[-1]['dlogit']):.3f}", flush=True)
    wall = time.perf_counter() - t1
    n = len(rows)
    absd = [abs(d) for r in rows for d in r["dlogit"]]
    worst = max(rows, key=lambda r: r["deficit"])
    summary = (f"CPU-ACT-QUANT: act_quant {int(cpu.ACT_QUANT)}, kv_fp4 {int(cpu.KV_FP4)}, layers {ref['layers']}, {len(prompt)} in {n} steps: "
               f"argmax = reference's {sum(r['argmax'] == r['ref_argmax'] for r in rows)}/{n}, "
               f"= device's {sum(r['argmax'] == r['device'] for r in rows)}/{n}, "
               f"max |dlogit| top-5 {max(absd):.3f}, mean {sum(absd) / len(absd):.3f}, "
               f"max deficit {worst['deficit']:.3f} at step {worst['step']}, "
               f"margin error max {max(abs(r['margin_err']) for r in rows):.3f}, "
               f"{wall:.0f} s ({wall / (len(prompt) + n - 1):.2f} s per row)")
    args.out.write_text(json.dumps({"act_quant": cpu.ACT_QUANT, "kv_fp4": cpu.KV_FP4, "layers": ref["layers"], "world": args.world,
                                    "prompt": len(prompt), "load_s": t1 - t0, "wall_s": wall,
                                    "summary": summary, "steps": rows}, indent=1) + "\n")
    print(summary, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
