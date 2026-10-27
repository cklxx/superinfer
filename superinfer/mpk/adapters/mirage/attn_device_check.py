"""ATTN-DEVICE-CHECK: the SM90 attention tasks on a CUDA device, against the CPU runtime's attention ops.

    python -m superinfer.mpk.adapters.mirage.attn_device_check [--config CONFIG] [--threads 128,256] [--case NAME]
        [--split-tile N]

Builds attn_device_harness.cu (runtime/tasks/hopper: v41_kv_gather, v41_sparse_mla split + merge, v41_index_logits,
v41_index_topk; one block per task on the runtime's grids, grid.y the token row) for the local card with nvcc and runs
each case on seeded inputs against adapters/cpu/runtime.py on the same inputs:

  attention  window records and compressed records (E4M3/UE8M0-32, the CPU pool holds them dequantized), each row's
             top-k (its valid compressed rows, then -1), q and the sinks -> kv_gather -> split -> merge, against
             _kv_gather -> _attend_split -> _attend_merge; and merge with the inverse RoPE as its epilogue (patch 0036)
             against _inverse_rope of that, and bit for bit against v41_inverse_rope on the merge's output. And the
             store of the pass's KV rows with the gather as one task (patch 0039) against v41_swa_kv_store then
             v41_kv_gather: every byte of rows, valid, the ring and the block buffer, the pass's slots stale first.
             `rope` cases rotate q at the layer's frequencies (layer 2, a compressed layer); the others give the CPU
             zero frequencies, so q's rotation is the identity and only the rows the query sees differ. Bound: one BF16
             ulp of the row's largest output (2^-7 max |want|).
  block      the DSpark draft block (the CPU's _kv_gather with attrs["block"]): R rows at a position base tensor
             (the metadata the device gets is off by 57 positions, so only the base can place them), every row
             attending the window before the block and the whole block, at the layer's frequencies, no compressed
             rows. The window is sliding_window - R - 3, so 3 of the sliding_window gather rows are padding over
             live ring records (they must stay masked), and the block's rows come from a block buffer while their
             ring slots hold stale records (patch 0038: the draft pass's rows never enter the ring).
  logits     E4M3 index queries with fp32 head weights and E4M3 index K with per-row scales -> v41_index_logits
             (grid (pages, R)), against _index_logits; each row's valid slots, bound 2^-7 of the row's max |want|.
  top-k      bf16 index logits, written slots positive, unwritten ones 0 (an unwritten index-K row scores 0) ->
             v41_index_topk, against _index_topk over each row's valid rows c < (p_t + 1) / ratio. Exact ids.

Top-k and window padding (--topk 511 --window-pad 1): a short context's top-k, below index_topk, with the
padding window rows v41_attention adds for equal split shares (128 + 1 + 511 = 640 over 10); the padding rows
are past the model's window, so they must stay invalid.

Split tile: the split's rows per task (default 64, the gather's chunk). An odd one, e.g. 5 (640 = 128 x 5), is the
release's odd split shares (13 and 9 rows): the split's last score step runs past the tile.

Rows: a case runs R token rows at positions kv_len - num_tokens + t; a row t >= num_tokens must stay untouched.
Prints one line per case and `ATTN-DEVICE-CHECK: PASS|FAIL`, or `ATTN-DEVICE-CHECK: SKIP <why>` without nvcc or a
device. The tasks are SIMT only, so an SM89 card runs them.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from superinfer.mpk.adapters.cpu.runtime import _GLUE, _stored, layer_inv_freq
from superinfer.mpk.adapters.mirage.hc_device_check import RELEASE, TASKS, device_arch, nvcc
from superinfer.mpk.adapters.mirage.wire import v41_rope_tables
from superinfer.mpk.builders.deepseek_v4_1 import R_MAX, SPARSE_PAGE_SIZE, build_v41_graph
from superinfer.mpk.builders.v41_attention import dequantize_kv_records, quantize_kv_records
from superinfer.mpk.builders.v41_rope import rope_kind

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "attn_device_harness.cu"
ROWS = 4  # the harness's R: every case runs on the same R-row grids
C_SLOTS = 18 * SPARSE_PAGE_SIZE  # compressed slots the harness holds (1152: kv_len up to 2304 at ratio 2)
RATIO = 2  # the cases' compressed layer is C2 (layer 2)
POSITIONS = 2 * C_SLOTS  # RoPE table rows: every position a case reaches
LAYER = 2


@dataclass(frozen=True)
class Case:
    name: str
    kind: str  # "attention", "rope", "block", "logits" or "topk"
    kv_len: int  # the pass ends here: row t sits at kv_len - num_tokens + t
    num_tokens: int = 1


CASES = (
    Case("window 1 row, top-k empty", "attention", 1),
    Case("window 41 rows, top-k 20", "attention", 41),
    Case("window full, top-k 150", "attention", 301),
    Case("window full, top-k full (control)", "attention", 1100),
    Case("4 token rows at 37..40", "attention", 41, 4),
    Case("q RoPE at p 1099, nothing masked", "rope", 1100),
    Case("q RoPE at p 300", "rope", 301),
    Case("q RoPE, 4 token rows at 1096..1099", "rope", 1100, 4),
    Case("DSpark block at base 1096, 4 rows", "block", 1100, 4),
    Case("DSpark block at base 124, 4 rows (window from position 3)", "block", 128, 4),
    Case("DSpark block at base 2, 4 rows (short context)", "block", 6, 4),
    Case("index logits, 1 row at p 300", "logits", 301),
    Case("index logits, 4 token rows at 1096..1099", "logits", 1100, 4),
    Case("top-k of 20 valid", "topk", 41),
    Case("top-k of 550 valid (control)", "topk", 1100),
    Case("top-k, 4 token rows at 37..40", "topk", 41, 4),
)


def build(compiler: str, arch: str, out: Path, *, heads: int, head_dim: int, window: int, topk: int,
          rotary: int, index_heads: int, index_dim: int, split_tile: int = 64, window_pad: int = 0) -> ctypes.CDLL:
    cmd = [compiler, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
           f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-I{TASKS / 'hopper'}", f"-I{TASKS / 'common'}",
           f"-I{TASKS.parent / 'include/mirage/persistent_kernel'}", f"-DATTN_ROWS={ROWS}", f"-DATTN_HEADS={heads}",
           f"-DATTN_HEAD_DIM={head_dim}", f"-DATTN_RING_SLOTS={window + R_MAX}", f"-DATTN_WINDOW={window}",
           f"-DATTN_TOPK={topk}", f"-DATTN_SPLIT_TILE={split_tile}", f"-DATTN_WINDOW_PAD={window_pad}", f"-DATTN_C_SLOTS={C_SLOTS}", f"-DATTN_PAGE_SIZE={SPARSE_PAGE_SIZE}",
           f"-DATTN_CANDIDATES={C_SLOTS}", f"-DATTN_RATIO={RATIO}", f"-DATTN_ROTARY_DIM={rotary}",
           f"-DATTN_POSITIONS={POSITIONS}", f"-DATTN_INDEX_HEADS={index_heads}", f"-DATTN_INDEX_DIM={index_dim}",
           str(HARNESS), "-o", str(out)]
    host = os.environ.get("NVCC_CCBIN") or shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(out))
    lib.attn_chain.argtypes = ([ctypes.c_void_p] * 10 + [ctypes.c_int, ctypes.c_int, ctypes.c_float]
                               + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 2)
    lib.attn_store_gather.argtypes = ([ctypes.c_void_p] * 8 + [ctypes.c_float] + [ctypes.c_int] * 5
                                      + [ctypes.c_void_p])
    lib.attn_topk.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 3
    lib.attn_logits.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3
    lib.attn_merge_time.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 4
    return lib


def _p(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def _records(g: torch.Generator, n: int, head_dim: int) -> tuple[np.ndarray, torch.Tensor]:
    """n random latent rows as the device stores them (E4M3/UE8M0-32 records) and as the CPU pool holds them."""
    latent = torch.randn(max(n, 1), head_dim, generator=g).numpy()[:n]
    records = quantize_kv_records(latent) if n else np.zeros((0, head_dim + head_dim // 32), dtype=np.uint8)
    return records, torch.from_numpy(dequantize_kv_records(records, head_dim)).bfloat16()


def attention(lib: ctypes.CDLL, plan: Any, cfg: dict, case: Case, threads: int, seed: int) -> tuple[float, float]:
    heads, hd, window, k = cfg["num_attention_heads"], cfg["head_dim"], cfg["sliding_window"], cfg["index_topk"]
    slots, rows_n = window + R_MAX, case.num_tokens
    g = torch.Generator().manual_seed(seed)
    first = case.kv_len - rows_n  # row t's position: first + t
    records, pooled = _records(g, case.kv_len, hd)
    ring = np.zeros((slots, records.shape[1]), dtype=np.uint8)
    block = case.kind == "block"
    block_buf = np.zeros((ROWS, records.shape[1]), dtype=np.uint8)
    stale = _records(g, rows_n, hd)[0] if block else None  # drawn for block cases only: the others keep their seeds
    for p in range(case.kv_len):  # the store's ring slot p % slots, later positions over earlier ones
        ring[p % slots] = records[p]
        if block and p >= first:  # a block row: in the block buffer; its ring slot holds something stale
            block_buf[p % ROWS], ring[p % slots] = records[p], stale[p - first]
    valid = [0 if block else (first + t + 1) // RATIO for t in range(rows_n)]  # a draft layer has no compressed rows
    c_records, c_rows = _records(g, max(valid), hd)
    cache = np.zeros((C_SLOTS, records.shape[1]), dtype=np.uint8)
    cache[:len(c_records)] = c_records
    topk = torch.full((ROWS, k), -1, dtype=torch.int32)
    for t, n in enumerate(valid):  # each row's top-k: some of its valid compressed rows, then -1
        pick = torch.randperm(n, generator=g)[:k]
        topk[t, :len(pick)] = pick.int()
    q = (torch.randn(ROWS, heads, hd, generator=g) * 0.5).bfloat16()
    sink = torch.randn(heads, generator=g)

    pages = math.ceil(case.kv_len / SPARSE_PAGE_SIZE)
    pool = torch.zeros(pages, SPARSE_PAGE_SIZE, hd, dtype=torch.bfloat16)
    pool.view(-1, hd)[:case.kv_len] = pooled
    half = cfg["qk_rope_head_dim"] // 2
    if case.kind in ("rope", "block"):  # the CPU's frequencies, and the tables the device reads (wire.rope_table)
        freq = layer_inv_freq(plan, LAYER)
        cos, sin = v41_rope_tables(torch, plan, rope_kind(plan, LAYER)[1], POSITIONS)
    else:  # no rotation on either side
        freq = torch.zeros(half, dtype=torch.float64)
        cos, sin = torch.ones(POSITIONS, half), torch.zeros(POSITIONS, half)
    block_window = window - ROWS - 3  # the block cases' window: it and the block leave 3 padded window rows
    rt = SimpleNamespace(cfg=cfg | {"sliding_window": block_window} if block else cfg, max_model_len=case.kv_len,
                         _pools={LAYER: pool}, _pages={0: list(range(pages))}, _inv_freqs={LAYER: freq},
                         _c_rows={(LAYER, 0): dict(enumerate(c_rows))},
                         weight=lambda op, key: sink)
    op = SimpleNamespace(name="attend", layer=LAYER, attrs={"block": block},  # the CPU's block gather by attrs
                         inputs={"q": (rows_n, heads, hd), "kv_cache_c": None}, outputs={"attn_out": None})
    env = {"tokens": torch.zeros(rows_n, 1, dtype=torch.int64), "kv_cache_c": torch.tensor([LAYER]),
           "out": topk[:rows_n].long(), "q": q[:rows_n]}
    env |= _GLUE["kv_gather"](rt, op, env, 0, case.kv_len - 1)
    env |= _GLUE["attend_split"](rt, op, env, 0, case.kv_len - 1)
    want = _stored("attn_out", _GLUE["attend_merge"](rt, op, env, 0, case.kv_len - 1)["attn_out"])

    rows_out = torch.zeros(ROWS, window + cfg.get("window_pad", 0) + k, hd, dtype=torch.bfloat16)
    out, rope, fused = (torch.zeros(ROWS, heads * hd, dtype=torch.bfloat16) for _ in range(3))
    rc = lib.attn_chain(ctypes.c_void_p(ring.ctypes.data), _p(topk), ctypes.c_void_p(cache.ctypes.data),
                        ctypes.c_void_p(block_buf.ctypes.data), _p(q),
                        _p(sink), _p(cos.contiguous()), _p(sin.contiguous()), _p(rows_out), _p(out), rows_n,
                        case.kv_len + (57 if block else 0), hd ** -0.5, threads, first if block else -1, block,
                        _p(rope), _p(fused))
    if rc != 0:
        raise RuntimeError(f"attn_chain: CUDA error {rc}")
    if out[rows_n:].abs().sum() > 0 or fused[rows_n:].abs().sum() > 0:  # a row past num_tokens: merge must not write it
        return math.inf, math.inf
    # patch 0039: the store of the pass's KV rows (random, before kv_norm) and the gather as one task, against
    # v41_swa_kv_store then v41_kv_gather on the same buffers, every byte of rows, valid, ring and block buffer
    kv_in = (torch.randn(ROWS, hd, generator=g) * 2).bfloat16()
    kv_w = (1 + 0.1 * torch.randn(hd, generator=g)).bfloat16()
    diff = ctypes.c_int(-1)
    rc = lib.attn_store_gather(ctypes.c_void_p(ring.ctypes.data), _p(topk), ctypes.c_void_p(cache.ctypes.data),
                               ctypes.c_void_p(block_buf.ctypes.data), _p(kv_in), _p(kv_w), _p(cos.contiguous()),
                               _p(sin.contiguous()), 1e-6, rows_n, case.kv_len + (57 if block else 0), threads,
                               first if block else -1, block, ctypes.byref(diff))
    if rc != 0 or diff.value != 0:
        raise RuntimeError(f"{case.name}: store_gather differs from store then gather in {diff.value} bytes"
                           f"{f' (CUDA error {rc})' if rc else ''}")
    if not torch.equal(fused[:rows_n], rope[:rows_n]):  # patch 0036: merge with the inverse RoPE as its epilogue
        raise RuntimeError(f"{case.name}: merge_rope differs from merge then inverse_rope in "
                           f"{int((fused[:rows_n] != rope[:rows_n]).sum())} lanes")
    inv = SimpleNamespace(name="attn_inverse_rope", layer=LAYER, inputs={"attn_out": (rows_n, heads * hd)},
                          outputs={"attn_out_rope": None})
    want_rope = _stored("attn_out_rope", _GLUE["attn_inverse_rope"](rt, inv, {"attn_out": want}, 0,
                                                                     case.kv_len - 1)["attn_out_rope"])
    worst = (0.0, 0.0)
    for got, ref in ((out, want), (fused, want_rope)):
        d = (got[:rows_n].double() - ref.double()).abs()
        bound = ref.double().abs().amax(dim=-1, keepdim=True) * 2**-7
        worst = max(worst, (float(d.max()), float((d / bound).max())), key=lambda w: w[1])
    return worst


def _e4m3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [..., n] -> (E4M3 codes as uint8, one power-of-two fp32 scale per row [...]), as the index casts do."""
    amax = x.abs().amax(dim=-1).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    codes = (x / scale[..., None]).to(torch.float8_e4m3fn)
    return codes.view(torch.uint8), scale


def logits_case(lib: ctypes.CDLL, cfg: dict, case: Case, threads: int, seed: int) -> tuple[float, float]:
    heads, dim, rows_n = cfg["index_n_heads"], cfg["index_head_dim"], case.num_tokens
    g = torch.Generator().manual_seed(seed)
    first = case.kv_len - rows_n
    valid = [(first + t + 1) // RATIO for t in range(rows_n)]
    k_codes, k_scale = _e4m3(torch.randn(C_SLOTS, dim, generator=g))
    q_codes, _ = _e4m3(torch.randn(ROWS, heads, dim, generator=g).reshape(ROWS * heads, dim))
    q_codes = q_codes.reshape(ROWS, heads, dim)
    w = torch.randn(ROWS, heads, generator=g)
    k_float = k_codes.view(torch.float8_e4m3fn).float() * k_scale[:, None]
    rt = SimpleNamespace(shape=lambda: SimpleNamespace(compress_ratios={LAYER: RATIO}),
                         _index_k={(LAYER, 0): dict(enumerate(k_float[:max(valid)]))})
    env = {"k": torch.tensor([LAYER]), "q": q_codes[:rows_n].view(torch.float8_e4m3fn).float(), "weights": w[:rows_n]}
    want = _GLUE["index_logits"](rt, None, env, 0, case.kv_len - 1)["out"]
    out = torch.zeros(ROWS, C_SLOTS, dtype=torch.bfloat16)
    rc = lib.attn_logits(_p(q_codes.contiguous()), _p(w), _p(k_codes.contiguous()), _p(k_scale), _p(out), rows_n,
                         case.kv_len, threads)
    if rc != 0:
        raise RuntimeError(f"attn_logits: CUDA error {rc}")
    if out[rows_n:].abs().sum() > 0:  # a row past num_tokens: the task must not write it
        return math.inf, math.inf
    err = ratio = 0.0
    for t, n in enumerate(valid):
        d = (out[t, :n].double() - want[t, :n].double()).abs()
        bound = float(want[t, :n].double().abs().max()) * 2**-7
        err, ratio = max(err, float(d.max())), max(ratio, float(d.max()) / bound)
    return err, ratio


def topk_case(lib: ctypes.CDLL, cfg: dict, case: Case, threads: int, seed: int) -> tuple[int, int]:
    k = cfg["index_topk"]
    g = torch.Generator().manual_seed(seed)
    first = case.kv_len - case.num_tokens
    valid = [(first + t + 1) // RATIO for t in range(case.num_tokens)]
    logits = torch.zeros(ROWS, C_SLOTS, dtype=torch.bfloat16)
    for t, n in enumerate(valid):  # written slots score above 0; an unwritten index-K row scores exactly 0
        logits[t, :n] = (torch.rand(n, generator=g) + 0.01).bfloat16()
    rt = SimpleNamespace(shape=lambda: SimpleNamespace(index_topk=k))
    cpu_logits = logits[:case.num_tokens].float().clone()
    for t, n in enumerate(valid):
        cpu_logits[t, n:] = -math.inf
    want = _GLUE["index_topk"](rt, None, {"out": cpu_logits, "out_valid": torch.tensor(valid)}, 0, 0)["out"]
    out = torch.full((ROWS, k), -1, dtype=torch.int32)
    rc = lib.attn_topk(_p(logits), _p(out), case.num_tokens, case.kv_len, threads)
    if rc != 0:
        raise RuntimeError(f"attn_topk: CUDA error {rc}")
    wrong = int((out[:case.num_tokens].long() != want).sum())
    stray = int((out[case.num_tokens:] != -1).any(dim=-1).sum())  # rows past num_tokens the task wrote
    return wrong, stray


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=RELEASE, help="config.json: heads, head_dim, window, top-k, RoPE")
    p.add_argument("--threads", default="128,256", help="blockDim.x values, each a multiple of 32")
    p.add_argument("--case", action="append", help="run only cases whose name contains this (repeatable)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-tile", type=int, default=64, help="the split's rows per task; it divides window + top-k")
    p.add_argument("--heads", type=int, help="attention heads per task (default the config's; 16 is a world-4 rank's)")
    p.add_argument("--topk", type=int, help="top-k rows (default the config's index_topk; below it, the candidates of a "
                                            "short context, e.g. 511)")
    p.add_argument("--window-pad", type=int, default=0,
                   help="padding window rows past the model's window (v41_attention's equal split shares), invalid")
    a = p.parse_args(argv)
    raw = json.loads(a.config.read_text())
    cfg = dict(raw.get("text_config", raw))
    if a.heads:
        cfg["num_attention_heads"] = a.heads
    if a.topk:
        cfg["index_topk"] = a.topk
    cfg["window_pad"] = a.window_pad
    compiler, arch = nvcc(), device_arch()
    if compiler is None or arch is None:
        print(f"ATTN-DEVICE-CHECK: SKIP {'no nvcc (CUDA_HOME, PATH, ~/.cache/superinfer/cuda-12.8)' if compiler is None else 'no CUDA device (nvidia-smi)'}")
        return 0
    cases = [c for c in CASES if not a.case or any(s in c.name for s in a.case)]
    plan = build_v41_graph(raw, seq_len=1, max_new=1)
    failed = []
    try:
        with tempfile.TemporaryDirectory(prefix="attn-device-") as tmp:
            lib = build(compiler, arch, Path(tmp) / "harness.so", heads=cfg["num_attention_heads"],
                        head_dim=cfg["head_dim"], window=cfg["sliding_window"], topk=cfg["index_topk"],
                        rotary=cfg["qk_rope_head_dim"], index_heads=cfg["index_n_heads"],
                        index_dim=cfg["index_head_dim"], split_tile=a.split_tile, window_pad=a.window_pad)
            if lib.attn_device_count() < 1:
                print("ATTN-DEVICE-CHECK: SKIP no CUDA device (cudaGetDeviceCount)")
                return 0
            for case in cases:
                for threads in (int(n) for n in a.threads.split(",")):
                    if case.kind == "topk":
                        wrong, stray = topk_case(lib, cfg, case, threads, a.seed)
                        ok, what = wrong == 0 and stray == 0, f"{wrong} wrong ids, {stray} rows past num_tokens written"
                    else:
                        err, ratio = (logits_case(lib, cfg, case, threads, a.seed) if case.kind == "logits"
                                      else attention(lib, plan, cfg, case, threads, a.seed))
                        ok = ratio <= 1.0
                        what = (f"max |d| {err:.3e}, {ratio:.3f} of the bound" if math.isfinite(ratio)
                                else "wrote a row past num_tokens")
                    print(f"ATTN-DEVICE-CHECK {case.kind} '{case.name}' ({threads} threads): "
                          f"{'PASS' if ok else 'FAIL'} {what}")
                    if not ok:
                        failed.append(case.name)
    except subprocess.CalledProcessError as exc:
        print(f"ATTN-DEVICE-CHECK: FAIL nvcc: {' '.join(exc.stderr.split())[:400]}")
        return 1
    except Exception as exc:  # one verdict line, whatever failed
        print(f"ATTN-DEVICE-CHECK: FAIL {type(exc).__name__}: {' '.join(str(exc).split())}")
        return 1
    names = sorted(set(failed), key=[c.name for c in cases].index)
    print(f"ATTN-DEVICE-CHECK: {'FAIL' if failed else 'PASS'} sm_{arch}, {len(cases)} cases x "
          f"{len(a.threads.split(','))} block sizes, R {ROWS} rows"
          + (f", split tile {a.split_tile}" if a.split_tile != 64 else "")
          + (f", top-k {a.topk} + {a.window_pad} padding window rows" if a.topk or a.window_pad else "") + (f"; failing: {'; '.join(names)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
