"""HC-CHECK: the CPU runtime's hyper-connection ops against an fp64 transcription of the reference kernels.

    python -m superinfer.mpk.adapters.cpu.hc_check [--root DIR] [--layers 2] [--steps 8] [--world 1]

Writes (or reuses) a tiny synthetic V4.1 checkpoint (`weights.write_synthetic`, hc_mult 4), plans it with the hc
trunk, and runs the prompt then `--steps` greedy decode steps twice: on `CPURuntime` (or the (8, 8, 8) CPU group),
which also evaluates `REFERENCE` on the inputs of every hc op it runs and records the largest difference before
either result is stored (the op check, atol 1e-3), and on the same runtime with every hc op replaced by `REFERENCE`,
float64 inside the op and stored at the runtime's widths (trunk and sub-layer input BF16, mixes float32). The two
trajectories differ only in the hc maths; their logits can still differ by one BF16 step where an fp32 and an fp64
sum round a trunk value to neighbouring BF16 numbers, so the end-to-end condition is equal ids and |dlogit| within
2^-7 of the largest |logit| (one BF16 step). Prints one line per step and `HC-CHECK: PASS|FAIL`.

DeepInfer's own hc forward (deepinfer/model_executor/models/v4_modules/hc.py) imports deep_gemm and tile_kernels and
does not run without CUDA, so the reference is transcribed from tile_kernels (deepseek-ai/TileKernels c1cf914,
tile_kernels/mhc/), each line cited, with the shifted wiring of hc.py.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import torch

from superinfer.engine._safetensors import load_checkpoint
from superinfer.mpk.adapters.cpu.runtime import _GLUE, CPUGroupRuntime, CPURuntime, _stored
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.deepseek_v4_1 import HC_OPS, build_v41_graph

ATOL = 1e-3  # an hc op's output against the fp64 reference, on the same inputs


def _w(rt: CPURuntime, op: Any, part: str) -> torch.Tensor:
    return rt.weight(op, f"hc_{op.attrs['site']}_{part}").double()


def ref_expand(rt: CPURuntime, op: Any, env: dict) -> dict:
    # hc.py:248-253: expand_to_mhc copies the embedding to every stream; _make_identity_pre_mix (hc.py:46-50) one-hot 0
    x, hc = env["x"].double(), op.attrs["hc_mult"]
    pre = torch.zeros((x.shape[0], hc), dtype=torch.float64)
    pre[:, 0] = 1.0
    return {"hc_trunk": torch.stack([x] * hc, dim=1), "hc_pre_mix": pre}


def ref_pre_apply(rt: CPURuntime, op: Any, env: dict) -> dict:
    # mhc/pre_apply_mix_cuda.py:48: ol[h] += mix[m] * x[m, h]
    trunk, mix = env["hc_trunk"].double(), env["hc_pre_mix"].double()
    out = torch.zeros(trunk.shape[0], trunk.shape[2], dtype=torch.float64)
    for b in range(trunk.shape[0]):
        for m in range(trunk.shape[1]):
            out[b] += mix[b, m] * trunk[b, m]
    return {"x": out}


def ref_prenorm(rt: CPURuntime, op: Any, env: dict) -> dict:
    # mhc_ops.mhc_prenorm_gemm: out_mul = x_flat @ fn.T, sqr_sum = sum(x_flat^2); mhc/norm_fn_cuda.py:96-104:
    # rms = rsqrt(sqr_sum / rms_group_size + rms_eps), out = out_mul * rms (one rms group: hc_mult * hidden)
    flat = env["hc_trunk"].double().flatten(1)
    fn = _w(rt, op, "fn")
    out = torch.zeros(flat.shape[0], fn.shape[0], dtype=torch.float64)
    for b in range(flat.shape[0]):
        rms = 1.0 / math.sqrt(float((flat[b] * flat[b]).sum()) / flat.shape[1] + op.attrs["norm_eps"])
        for j in range(fn.shape[0]):
            out[b, j] = float((flat[b] * fn[j]).sum()) * rms
    return {"hc_mixes": out}


def ref_split(rt: CPURuntime, op: Any, env: dict) -> dict:
    m, hc = env["hc_mixes"].double(), op.attrs["hc_mult"]
    scale, base = _w(rt, op, "scale"), _w(rt, op, "base")
    sig = lambda v: 1.0 / (1.0 + math.exp(-v))  # noqa: E731
    pre = torch.zeros(m.shape[0], hc, dtype=torch.float64)
    post = torch.zeros_like(pre)
    comb = torch.zeros(m.shape[0], hc * hc, dtype=torch.float64)
    for i in range(m.shape[0]):
        for j in range(hc):  # mhc/pre_split_mixes_cuda.py:56-60
            pre[i, j] = sig(float(m[i, j] * scale[0] + base[j])) + op.attrs["pre_eps"]
        for j in range(hc):  # :62
            post[i, j] = sig(float(m[i, j + hc] * scale[1] + base[j + hc])) * op.attrs["post_mult"]
        for j in range(hc * hc):  # :64
            comb[i, j] = m[i, j + hc * 2] * scale[2] + base[j + hc * 2]
    return {"hc_pre_mix": pre, "hc_post_mix": post, "hc_comb": comb.reshape(-1, hc, hc)}


def ref_sinkhorn(rt: CPURuntime, op: Any, env: dict) -> dict:
    c, eps, n = env["hc_comb"].double().clone(), op.attrs["sinkhorn_eps"], env["hc_comb"].shape[-1]
    for t in range(c.shape[0]):
        x = c[t]
        for j in range(n):  # mhc/sinkhorn_cuda.py:34-39: row max, exp, row sum, / row sum + eps
            row = [math.exp(float(x[j, k] - x[j].max())) for k in range(n)]
            for k in range(n):
                x[j, k] = row[k] / sum(row) + eps
        col = [float(x[:, k].sum()) for k in range(n)]  # :41-43: / (col sum + eps)
        for j in range(n):
            for k in range(n):
                x[j, k] = x[j, k] / (col[k] + eps)
        for _ in range(op.attrs["iters"] - 1):  # :45-52
            row = [float(x[j].sum()) for j in range(n)]
            for j in range(n):
                for k in range(n):
                    x[j, k] = x[j, k] / (row[j] + eps)
            col = [float(x[:, k].sum()) for k in range(n)]
            for j in range(n):
                for k in range(n):
                    x[j, k] = x[j, k] / (col[k] + eps)
    return {"hc_comb": c}


def ref_post(rt: CPURuntime, op: Any, env: dict) -> dict:
    # mhc/post_cuda.py:55-57 with post_kernel.py:55-59's argument order (a = comb, b = trunk, c = post, d = x):
    # out[o] = post[o] * x + sum_i comb[i, o] * trunk[i]
    x, trunk = env["x"].double(), env["hc_trunk"].double()
    post, comb = env["hc_post_mix"].double(), env["hc_comb"].double()
    out = torch.zeros_like(trunk)
    for b in range(trunk.shape[0]):
        for o in range(trunk.shape[1]):
            out[b, o] = post[b, o] * x[b]
            for i in range(trunk.shape[1]):
                out[b, o] += comb[b, i, o] * trunk[b, i]
    return {"hc_trunk": out}


REFERENCE = {"hc_expand": ref_expand, "hc_pre_apply": ref_pre_apply, "hc_prenorm": ref_prenorm,
             "hc_split_mixes": ref_split, "hc_sinkhorn": ref_sinkhorn, "hc_post": ref_post}
assert set(REFERENCE) == HC_OPS


class CheckedRuntime(CPURuntime):
    """CPURuntime that also runs REFERENCE on each hc op's inputs and keeps the largest output difference."""

    op_diff = 0.0

    def _apply(self, op: Any, env: dict, slot: int, position: int) -> None:
        if op.name in REFERENCE:
            want = REFERENCE[op.name](self, op, dict(env))
            got = _GLUE[op.name](self, op, dict(env), slot, position)
            for key, value in want.items():
                CheckedRuntime.op_diff = max(CheckedRuntime.op_diff, float((got[key].double() - value).abs().max()))
        super()._apply(op, env, slot, position)


class CheckedGroupRuntime(CPUGroupRuntime):
    rank_class = CheckedRuntime


class ReferenceRuntime(CPURuntime):
    """CPURuntime with the hc ops replaced by REFERENCE; every other op, and every stored width, the same."""

    def _apply(self, op: Any, env: dict, slot: int, position: int) -> None:
        if op.name in REFERENCE:
            for key, value in REFERENCE[op.name](self, op, env).items():
                env[key] = _stored(key, value.float() if key.startswith("hc_") and key != "hc_trunk" else value)
            return
        super()._apply(op, env, slot, position)


def run(cls: type, root: Path, prompt: list[int], steps: int, world: int) -> tuple[list[torch.Tensor], list[int]]:
    index = weights.open_checkpoint(root)
    plan = build_v41_graph(index.config, seq_len=len(prompt), max_new=steps + 1)
    kw = dict(config=index.config, max_batch_size=1, max_model_len=len(prompt) + steps + 2,
              weights=weights.map_parameters(index, plan))
    rt = cls(plan, **kw) if world == 1 else CheckedGroupRuntime(plan, world=world, **kw)
    load_checkpoint(root, rt.load_weight)
    rows = [rt.prefill(0, prompt).reshape(-1)]
    ids = [int(rows[-1].argmax())]
    for i in range(steps):
        rows.append(rt.decode([0], [ids[-1]], [len(prompt) + i])[0].reshape(-1))
        ids.append(int(rows[-1].argmax()))
    rt.close()
    return rows, ids


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=Path("/data/tmp/hc-check-tiny"))
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--world", type=int, default=1, help="8: the runtime under test is the (8, 8, 8) CPU group")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    try:
        torch.manual_seed(a.seed)
        if not (a.root / "config.json").exists():
            # 8 o_groups and 16 experts: widths the (8, 8, 8) cut divides (tests/mpk/test_cpu_group.py "tiny")
            weights.write_synthetic(a.root, layers=a.layers, experts=16, seed=a.seed, tiny=True, widths={"o_groups": 8})
        cfg = weights.open_checkpoint(a.root).config
        t = cfg.get("text_config", cfg)
        prompt = [(7 * i + 3) % t["vocab_size"] for i in range(4)]
        print(f"HC-CHECK model: {a.root}, {t['num_hidden_layers']} layers, hidden {t['hidden_size']}, hc_mult "
              f"{t['hc_mult']}, Sinkhorn {t['hc_sinkhorn_iters']} iterations; prompt {prompt}, {a.steps} decode steps")
        got, got_ids = run(CheckedRuntime, a.root, prompt, a.steps, a.world)
        ref, ref_ids = run(ReferenceRuntime, a.root, prompt, a.steps, 1)
        worst = step = 0.0
        for i, (g, r) in enumerate(zip(got, ref, strict=True)):
            d = float((g.double() - r.double()).abs().max())
            worst, step = max(worst, d), max(step, float(r.abs().max()) * 2 ** -7)
            print(f"HC-CHECK {'prefill' if i == 0 else f'decode {i}'}: max |dlogit| {d:.3e}, id {got_ids[i]} vs "
                  f"reference {ref_ids[i]}")
        ops = CheckedRuntime.op_diff
        ok = ops <= ATOL and worst <= step and got_ids == ref_ids
        print(f"HC-CHECK: {'PASS' if ok else 'FAIL'} world {a.world}, hc ops max |d| {ops:.3e} (atol {ATOL}); logits "
              f"max |dlogit| {worst:.3e} (one BF16 step {step:.3e}), ids {'equal' if got_ids == ref_ids else 'differ'} "
              f"over prefill + {a.steps} decode steps")
        return 0 if ok else 1
    except Exception as exc:  # one verdict line, whatever failed
        print(f"HC-CHECK: FAIL {type(exc).__name__}: {' '.join(str(exc).split())}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
