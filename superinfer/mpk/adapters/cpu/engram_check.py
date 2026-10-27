"""ENGRAM-CHECK: the CPU runtime's Engram ops, spliced into the hc decoder, against an fp64 transcription of the reference.

    python -m superinfer.mpk.adapters.cpu.engram_check [--root DIR] [--steps 8]

Writes (or reuses) a tiny synthetic V4.1 checkpoint with hc_mult 4 and one Engram layer (`weights.write_synthetic`
engram=True: layer 1, `TINY_ENGRAM`), plans it with the hc trunk, so build_v41_graph splices engram_ngram and layer
1's hash, gather, projection and gate, and runs the prompt then `--steps` greedy decode steps twice: on `CPURuntime`,
which also evaluates `REFERENCE` on the inputs of every Engram op it runs and records the largest difference (integer
ops exactly; float ops relative to the reference's largest magnitude, at most one BF16 step, 2^-7), and on the same
runtime with every Engram op replaced by `REFERENCE`, float64 inside the op and stored at the runtime's widths. The
two trajectories differ only in the Engram maths. The end-to-end condition is equal ids and |dlogit| within one BF16
step of the largest |logit| (2^-7, as HC-CHECK). A third run with Engram dropped shows how far Engram moves the logits.

The window producer is also checked alone at R = 1 and R = 6 rows per pass (row t at position - R + 1 + t, the
store tasks' pos = kv_len - num_tokens + t), including a rewound pass, against DeepInfer's rule
ngram_token_ids[q, r] = compressed_token[pos_q - r] (prepare_tensor_input_zos.py:188), the pad before position 0.

The reference: DeepInfer's Engram forward (v4_modules/engram.py:135-158) calls tile_kernels.engram.engram_hash and
engram_gate_fwd, which need CUDA, so each op is transcribed from TileKernels 2.1.0's own torch references
(tile_kernels/torch/engram.py engram_hash_ref:118-157, engram_gate_ref:160-215), each line cited. Prints one line
per step and `ENGRAM-CHECK: PASS|FAIL`.
"""

from __future__ import annotations

import argparse
import math
import types
from pathlib import Path
from typing import Any

import torch

from superinfer.engine._safetensors import load_checkpoint
from superinfer.mpk.adapters.cpu.runtime import _GLUE, CPURuntime, _stored
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders.engram import ENGRAM_OPS, NGRAM_OP, NgramHashMapping, build_ngram_op, gate_trunk

BF16_STEP = 2 ** -7  # one BF16 step relative to a value's magnitude


def reference_window(history: list[int], position: int, attrs: dict) -> list[int]:
    # prepare_tensor_input_zos.py:188: ngram_token_ids[q, r] = compressed_token[pos_q - r]; the pad before position 0
    return [history[position - r] if position >= r else attrs["pad_token_id"] for r in range(attrs["order"])]


def ref_ngram(rt: CPURuntime, op: Any, env: dict, slot: int, position: int) -> dict:
    # the request's own token list (CPURuntime._history), not the op's record of what it has seen
    return {"ngram_token_ids": torch.tensor([reference_window(rt._history[slot], position, op.attrs)])}


def ref_hash(rt: CPURuntime, op: Any, env: dict, slot: int, position: int) -> dict:
    # engram_hash_ref:144-157 for this op's layer: prod = ids * multipliers; hashes = prod[0], then for i >= 1
    # hashes ^= prod[i] and one id per head: hashes % vocab_sizes[i - 1] + offsets
    m = NgramHashMapping.from_config(rt.cfg)
    layer = m.layer_ids.index(op.layer)
    mult, sizes, offsets = m.multipliers[layer], m.vocab_sizes[layer], [int(o) for o in m.offsets[layer]]
    out = []
    for window in env["ngram_token_ids"].tolist():
        prod = [int(t) * int(k) for t, k in zip(window, mult, strict=True)]
        h, row = prod[0], []
        for i in range(1, len(mult)):
            h ^= prod[i]
            row += [h % int(p) for p in sizes[i - 1]]
        out.append([v + o for v, o in zip(row, offsets, strict=True)])
    return {"engram_hash_ids": torch.tensor(out, dtype=torch.int32)}


def ref_gather(rt: CPURuntime, op: Any, env: dict, slot: int, position: int) -> dict:
    # engram.py:150 embed_hook(): the table rows of the ids, in id order
    table = rt.weight(op).double()
    return {"engram_rows": table[env["engram_hash_ids"].long() - op.attrs["row_start"]]}


def ref_projection(rt: CPURuntime, op: Any, env: dict, slot: int, position: int) -> dict:
    # engram.py:150: fused_kv_projection(rows.flatten) -> unflatten (hc_mult + 1, hidden)
    rows = env["engram_rows"].double().flatten(1)
    kv = rows @ rt.weight(op).double().T
    return {"engram_kv": kv.reshape(op.outputs["engram_kv"])}


def ref_gate(rt: CPURuntime, op: Any, env: dict, slot: int, position: int) -> dict:
    # engram_gate_ref:186-215, float64: k = kv[:, :hc], v = kv[:, hc]; rstd over the unweighted rows; raw_dot of
    # (x * wh) . (k * we); dot = raw_dot * rstd_x * rstd_k * hidden^-0.5; signed sqrt clamped at clamp_value;
    # sigmoid; out = x + gate * v. wh is engram.q_weight (weight_hidden), we engram.k_weight (weight_embed):
    # deepinfer/hugging_face/names.py:67-68; eps rms_norm_eps, clamp 1e-6 (engram_parameters.py:55-56)
    trunk, out_key = gate_trunk(op)
    x, kv = env[trunk].double(), env["engram_kv"].double()
    wh, we = rt.weight(op, "engram.q_weight").double(), rt.weight(op, "engram.k_weight").double()
    hc, hidden = x.shape[1], x.shape[2]
    out = torch.zeros_like(x)
    for b in range(x.shape[0]):
        v = kv[b, hc]
        for j in range(hc):
            k = kv[b, j]
            rstd_x = 1.0 / math.sqrt(float((x[b, j] * x[b, j]).mean()) + op.attrs["eps"])
            rstd_k = 1.0 / math.sqrt(float((k * k).mean()) + op.attrs["eps"])
            dot = float(((x[b, j] * wh[j]) * (k * we[j])).sum()) * rstd_x * rstd_k * hidden ** -0.5
            sign = (dot > 0) - (dot < 0)
            gate = 1.0 / (1.0 + math.exp(-math.sqrt(max(abs(dot), op.attrs["clamp_value"])) * sign))
            out[b, j] = x[b, j] + gate * v
    return {out_key: out}


REFERENCE = {NGRAM_OP: ref_ngram, "engram_hash": ref_hash, "engram_gather": ref_gather,
             "engram_projection": ref_projection, "engram_gate": ref_gate}
assert set(REFERENCE) == {NGRAM_OP, *ENGRAM_OPS}


class CheckedRuntime(CPURuntime):
    """CPURuntime that also runs REFERENCE on each Engram op's inputs and keeps the largest difference."""

    int_diff = 0  # windows and hash ids: exact
    float_diff = 0.0  # rows, kv and the gated trunk: relative to the reference's largest magnitude

    def _apply(self, op: Any, env: dict, slot: int, position: int) -> None:
        if op.name in REFERENCE:
            want = REFERENCE[op.name](self, op, dict(env), slot, position)
            got = _GLUE[op.name](self, op, dict(env), slot, position) if op.name != NGRAM_OP else None
            for key, value in (got or {}).items():
                if value.is_floating_point():
                    scale = float(want[key].abs().max()) or 1.0
                    d = float((value.double() - want[key]).abs().max()) / scale
                    CheckedRuntime.float_diff = max(CheckedRuntime.float_diff, d)
                else:
                    CheckedRuntime.int_diff = max(CheckedRuntime.int_diff, int((value.long() - want[key].long()).abs().max()))
        super()._apply(op, env, slot, position)
        if op.name == NGRAM_OP:  # its glue keeps per-slot state, so it ran once, above; compare what it stored
            want = ref_ngram(self, op, env, slot, position)["ngram_token_ids"]
            CheckedRuntime.int_diff = max(CheckedRuntime.int_diff, int((env["ngram_token_ids"] - want).abs().max()))


class ReferenceRuntime(CPURuntime):
    """CPURuntime with the Engram ops replaced by REFERENCE; every other op, and every stored width, the same."""

    def _apply(self, op: Any, env: dict, slot: int, position: int) -> None:
        if op.name in REFERENCE:
            for key, value in REFERENCE[op.name](self, op, env, slot, position).items():
                env[key] = _stored(key, value)
            return
        super()._apply(op, env, slot, position)


def run(cls: type, root: Path, prompt: list[int], steps: int, *, drop: bool = False) -> tuple[list[torch.Tensor], list[int], Any]:
    index = weights.open_checkpoint(root)
    plan = build_v41_graph(index.config, seq_len=len(prompt), max_new=steps + 1, drop_engram_layers=drop)
    rt = cls(plan, config=index.config, max_batch_size=1, max_model_len=len(prompt) + steps + 2,
             weights=weights.map_parameters(index, plan))
    load_checkpoint(root, rt.load_weight)
    rows = [rt.prefill(0, prompt).reshape(-1)]
    ids = [int(rows[-1].argmax())]
    for i in range(steps):
        rows.append(rt.decode([0], [ids[-1]], [len(prompt) + i])[0].reshape(-1))
        ids.append(int(rows[-1].argmax()))
    rt.close()
    return rows, ids, plan


def window_check(cfg: dict, tokens: list[int], rows: int) -> tuple[int, int]:
    """(passes, mismatches) of engram_ngram over `tokens` in passes of `rows` rows, plus one rewound pass."""
    op = build_ngram_op(cfg, batch=rows)
    rt = types.SimpleNamespace(_ngram={}, engram_token_table=None)
    passes, bad, first = 0, 0, 0
    schedule = []
    while first + rows <= len(tokens):
        schedule.append(first)
        first += rows
    if len(schedule) > 1:  # a rejected verify: the last pass again, from its first row, with other tokens there
        schedule.append(schedule[-1])
    seen = list(tokens)
    for n, start in enumerate(schedule):
        block = seen[start:start + rows]
        if n == len(schedule) - 1 and len(schedule) > 1:
            block = [(t * 31 + 7) % 32768 for t in block]
            seen[start:start + rows] = block
        env = {"tokens": torch.tensor(block, dtype=torch.int64)[:, None]}
        got = _GLUE[NGRAM_OP](rt, op, env, 0, start + rows - 1)["ngram_token_ids"].tolist()
        want = [reference_window(seen, p, op.attrs) for p in range(start, start + rows)]
        bad += sum(g != w for g, w in zip(got, want, strict=True))
        passes += 1
    return passes, bad


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=Path("/data/tmp/engram-check-tiny"))
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    try:
        torch.manual_seed(a.seed)
        if not (a.root / "config.json").exists():
            weights.write_synthetic(a.root, layers=2, experts=16, seed=a.seed, tiny=True, engram=True)
        cfg = weights.open_checkpoint(a.root).config
        t = cfg.get("text_config", cfg)
        prompt = [(7 * i + 3) % t["vocab_size"] for i in range(4)]
        print(f"ENGRAM-CHECK model: {a.root}, {t['num_hidden_layers']} layers, hidden {t['hidden_size']}, hc_mult "
              f"{t['hc_mult']}, Engram layers {t['engram_layer_ids']} (n-gram {t['engram_max_ngram_size']}, "
              f"{t['engram_n_heads']} heads x {t['engram_head_dim']}, {t['engram_num_embeddings']} rows); prompt "
              f"{prompt}, {a.steps} decode steps")
        windows_ok = True
        for rows in (1, 6):
            tokens = [(13 * i + 5) % t["vocab_size"] for i in range(24)]
            passes, bad = window_check(cfg, tokens, rows)
            windows_ok &= bad == 0
            print(f"ENGRAM-CHECK windows R={rows}: {passes} passes over 24 tokens (the last one rewound), "
                  f"{bad} rows differ from compressed_token[pos - r]")
        got, got_ids, plan = run(CheckedRuntime, a.root, prompt, a.steps)
        chain = [f"{op.name}" + (f"@{op.layer}" if op.layer is not None else "") for op in plan.ops
                 if op.name in REFERENCE]
        print(f"ENGRAM-CHECK plan: {len(plan.ops)} ops, Engram {', '.join(chain)}; unmodeled {sorted(plan.unmodeled)}")
        ref, ref_ids, _ = run(ReferenceRuntime, a.root, prompt, a.steps)
        off, _, _ = run(CPURuntime, a.root, prompt, a.steps, drop=True)
        worst = step = moved = 0.0
        for i, (g, r, o) in enumerate(zip(got, ref, off, strict=True)):
            d = float((g.double() - r.double()).abs().max())
            worst, step = max(worst, d), max(step, float(r.abs().max()) * BF16_STEP)
            moved = max(moved, float((g.double() - o.double()).abs().max()))
            print(f"ENGRAM-CHECK {'prefill' if i == 0 else f'decode {i}'}: max |dlogit| {d:.3e}, id {got_ids[i]} vs "
                  f"reference {ref_ids[i]}")
        ints, floats = CheckedRuntime.int_diff, CheckedRuntime.float_diff
        ok = (windows_ok and ints == 0 and floats <= BF16_STEP and worst <= step and got_ids == ref_ids
              and moved > step)
        print(f"ENGRAM-CHECK: {'PASS' if ok else 'FAIL'} Engram ops: windows and hash ids exact ({ints} off), rows, kv "
              f"and gate max relative |d| {floats:.3e} (one BF16 step {BF16_STEP:.3e}); logits max |dlogit| "
              f"{worst:.3e} (one BF16 step {step:.3e}), ids {'equal' if got_ids == ref_ids else 'differ'} over "
              f"prefill + {a.steps} decode steps; Engram moves the logits by {moved:.3e} (dropped vs run); windows "
              f"R=1 and R=6 {'exact' if windows_ok else 'differ'}")
        return 0 if ok else 1
    except Exception as exc:  # one verdict line, whatever failed
        print(f"ENGRAM-CHECK: FAIL {type(exc).__name__}: {' '.join(str(exc).split())}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
