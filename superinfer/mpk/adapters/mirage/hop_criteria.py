"""HOP-CRITERIA: whether a last-arriver task should take over the next task's work, from this card's times.

    python -m superinfer.mpk.adapters.mirage.hop_criteria (--hop-us US | --hop-log FILE) [--rows 1 5 8] [--cold]

A last-arriver fusion moves the work of the task after a fan-in into whichever task of the fan-in finishes last.
That saves one hop. The cost is the work itself: it was spread over several blocks and now runs in one. For each
candidate on the critical path, at R rows:
  (e) hc_post by the last allreduce arriver: hc_post_pre_apply_norm in one block over the R rows, against the
      R-block row tasks the plan runs (patch 0035). The times come from hc_device_harness.cu's hc_time.
  merge by the last split: the merge with its inverse RoPE (patch 0036) in one block per row over a world-4 rank's 16
      heads, against the plan's H / 8 head-group blocks. The splits are 10 tiles of 64 over window 128 + top-k 512,
      a step at the 4096 + 256 context; the times come from attn_device_harness.cu's attn_merge_time.
Net per site = hop - (one block - plan's blocks); positive is a win. The sites are the critical path's count of the
task at 4096 + 256 (event_audit --critical-path on r1 and r8: 80 hc_post_pre_apply_norm, 40 merges). The hop is
HOP-LATENCY's chain value (one task and one event a hop, a 256-value norm's work), from --hop-us or the
`HOP-LATENCY: PASS` line in --hop-log. Warm by default: each task's inputs were just written by the tasks before it,
so they sit in L2.
One line per candidate and R, `HOP-CRITERIA <candidate> R <r>: hop <us> - (<one> - <plan>) = <net> us a site, x<n>
sites = <total> us a step: WIN|LOSS`, then `HOP-CRITERIA: PASS <hop> us hop; <candidate> WIN at R ..., LOSS at R ...`,
or `HOP-CRITERIA: FAIL|SKIP <why>`.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import subprocess
import tempfile
from pathlib import Path

from superinfer.mpk.adapters.mirage import attn_device_check as attn
from superinfer.mpk.adapters.mirage import hc_device_check as hc
from superinfer.mpk.builders.deepseek_v4_1 import hc_attrs

POST_SITES, MERGE_SITES = 80, 40  # on the critical path at 4096 + 256, r1 and r8 (0039's graph)
RANK_HEADS = 16  # a world-4 rank's attention heads
POST = hc.HC_TIME_TASKS.index("hc_post_pre_apply_norm ROWS")


def hop_from(log: Path) -> float:
    m = re.search(r"^HOP-LATENCY: PASS ([0-9.]+) us per hop \(chain\)", log.read_text(), re.M)
    if not m:
        raise ValueError(f"no `HOP-LATENCY: PASS <us> per hop (chain)` line in {log}")
    return float(m[1])


def post_us(compiler: str, arch: str, tmp: Path, cfg: dict, rows: int, threads: int,
            cold: bool) -> tuple[float, float]:
    """(one block over the rows, the plan's row tasks) of hc_post_pre_apply_norm at R rows."""
    attrs = hc_attrs(cfg)
    lib = hc.build(compiler, arch, tmp / f"hc-r{rows}.so", batch=rows, hc=attrs["hc_mult"],
                   hidden=int(cfg["hidden_size"]), iters=attrs["iters"], split=64)
    lib.hc_cold(int(cold))
    got = []
    for row_tasks in (0, 1):
        lib.hc_row_tasks(row_tasks)
        us = (ctypes.c_float * len(hc.HC_TIME_TASKS))()
        rc = lib.hc_time(ctypes.addressof(us), rows, threads, 200)
        if rc != 0:
            raise RuntimeError(f"hc_time: CUDA error {rc}")
        got.append(us[POST])
    return got[0], got[1]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--hop-us", type=float, help="the per-hop cost, us")
    src.add_argument("--hop-log", type=Path, help="hop_latency's output: its `HOP-LATENCY: PASS` line's chain value")
    p.add_argument("--rows", type=int, nargs="+", default=[1, 5, 8],
                   help="R: 1, a DSpark verify pass of k + 1 = 5, the 8-row plan")
    p.add_argument("--threads", type=int, default=256)
    p.add_argument("--cold", action="store_true", help="each launch after an L2 flush")
    p.add_argument("--config", type=Path, default=hc.RELEASE)
    a = p.parse_args(argv)
    compiler, arch = hc.nvcc(), hc.device_arch()
    if compiler is None or arch is None:
        print(f"HOP-CRITERIA: SKIP {'no nvcc' if compiler is None else 'no CUDA device (nvidia-smi)'}")
        return 0
    raw = json.loads(a.config.read_text())
    cfg = dict(raw.get("text_config", raw))
    verdicts: dict[str, list[str]] = {}
    try:
        hop = a.hop_us if a.hop_us is not None else hop_from(a.hop_log)
        with tempfile.TemporaryDirectory(prefix="hop-criteria-") as tmp:
            lib = attn.build(compiler, arch, Path(tmp) / "attn.so", heads=RANK_HEADS, head_dim=cfg["head_dim"],
                             window=cfg["sliding_window"], topk=cfg["index_topk"], rotary=cfg["qk_rope_head_dim"],
                             index_heads=cfg["index_n_heads"], index_dim=cfg["index_head_dim"], split_tile=64)
            splits = (cfg["sliding_window"] + cfg["index_topk"]) // 64
            for rows in a.rows:
                one, plan = post_us(compiler, arch, Path(tmp), cfg, rows, a.threads, a.cold)
                merge = (ctypes.c_float * 2)()
                rc = lib.attn_merge_time(ctypes.addressof(merge), rows, a.threads, 200, int(a.cold))
                if rc != 0:
                    raise RuntimeError(f"attn_merge_time: CUDA error {rc}")
                for name, sites, one_us, plan_us, what in (
                        ("(e) hc_post by the last allreduce arriver", POST_SITES, one, plan,
                         f"1 block vs {rows} row task{'s' if rows > 1 else ''}"),
                        ("merge by the last split", MERGE_SITES, merge[1], merge[0],
                         f"{splits} splits, {RANK_HEADS} heads: 1 block a row vs {RANK_HEADS // 8} a row")):
                    net = hop - (one_us - plan_us)
                    verdict = "WIN" if net > 0 else "LOSS"
                    verdicts.setdefault(name, []).append(f"{verdict} at R {rows}")
                    print(f"HOP-CRITERIA {name} R {rows}: hop {hop:.2f} - ({one_us:.2f} - {plan_us:.2f}) = {net:+.2f} "
                          f"us a site, x{sites} sites = {net * sites:+.1f} us a step: {verdict} ({what}, sm_{arch}"
                          f"{', cold L2' if a.cold else ''})", flush=True)
    except (subprocess.CalledProcessError, RuntimeError, ValueError, OSError) as exc:
        why = exc.stderr if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        print(f"HOP-CRITERIA: FAIL {type(exc).__name__}: {' '.join(str(why).split())[:400]}")
        return 1
    print(f"HOP-CRITERIA: PASS {hop:.2f} us hop; " + "; ".join(f"{k} {', '.join(v)}" for k, v in verdicts.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
