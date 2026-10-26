"""The single-card W4A8 run: the G6 protocol measured on the G3 fixture (docs/checklist-w4a8-mpk.md G5, G6).

    python -m superinfer.mpk.adapters.mirage.single_card smoke [--fixture DIR] [--dry-run]   # scripts/smoke-w4a8.sh
    python -m superinfer.mpk.adapters.mirage.single_card bench [--fixture DIR] [--dry-run]   # scripts/bench-w4a8.sh
        [--prompt N --out N --warmup N --reps N]

`smoke` runs PROTOCOL as fixed, nothing overridable: one request, batch 1, a 2048-token prompt, 256 tokens out,
greedy, 100 warmup requests, then 3 measured ones. It prints one REPORT line (JSON) with TTFT, ITL p50/p95,
tok/s, peak HBM, the first 32 output ids, `engine`, `runtime` and the plan's dtypes, and then one verdict line:
`SMOKE-W4A8: PASS ...`, `SMOKE-W4A8: FAIL <the reason>`, or, when the run is whole but the wiring refuses part
of the model, `SMOKE-W4A8: REFUSED <what goes unmeasured>` (exit 0: a refusal is not a break). `bench` is the same measurement on the same fixture,
with the lengths and counts overridable, for sweeps once the smoke is green. Its verdict line is `BENCH-W4A8: ...`.

`bench --layout` picks one of two layouts; the REPORT names it (`world`, `cut`):
    1  one card, the G3 fixture (57.7 GiB, about 63 GB in use), no collectives (the default; the smoke's layout)
    8  eight cards, rank r of the (8, 8, 8) tensor- and expert-parallel cut of the release (`builders.tp_shard`),
       --model DIR: the W4A8 release checkpoint. 81 collectives per token: one allreduce after each of the 40
       o_proj and 40 moe_combine ops, and the slotted argmax's
Both report `collectives_per_token` (counted on the bound rank plan) and `collective_ms_per_token`, that count times
ALPHA_US, the measured cost of one 10,240 B allreduce on 8 H200s (docs/reports/alpha-measured-8xh200.md). That time
is derived, never measured by this harness: Mirage's own NVSHMEM allreduce has not been timed.

Both take the fixture generator's checkpoint (superinfer.mpk.builders.fixture). Without --fixture they use
~/.cache/superinfer/w4a8-fixture, and write it there (57.7 GiB) when it is absent. The device is checked first:
anything but one SM90 card with room for the fixture fails, naming what it found, before the fixture is written.

--dry-run needs no device. It checks the fixture's plan on the CPU at the release widths: it maps, nothing refuses,
it fits one H200, every op has a wired task and the dataflow resolves, and when the native core imports, every op
registers. It then runs the whole protocol path (the same generate, timeline, statistics and verdict code) on the
CPU runtime against a tiny W4A8 synthetic checkpoint at DRY_PROTOCOL's lengths.

Timing. The CPU runtime is timed per token on the host. The device runs the request as one persistent-kernel launch:
prefill, then decode to the end. A host thread reads the device's step counter through a side stream while that
launch runs (`wire.WiredKernel.generate(timeline=...)`), so per-token times are observed, not inferred. TTFT is
the launch to the first step at or past the prompt's end. ITL is the time between two observations divided by
the steps between them. `itl_resolution` is the share of decode steps seen one at a time. `decode_tok_s` is
(out - 1) / (end - TTFT). `e2e_tok_s` is out / end.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from superinfer.mpk.adapters.mirage.bind import HBM_FRACTION

ENGINE = "mpk"
ALPHA_US = 34.68  # one 10,240 B allreduce over 8 H200s, NCCL p50 (docs/reports/alpha-measured-8xh200.md)
LAYOUTS = {1: None, 8: "(8, 8, 8)"}  # world -> the tensor- and expert-parallel cut, none on one card
# REPORT fields that only a real card fills; on the CPU (the dry run) they are null, or host timings of the CPU
# runtime (`measured_on` says which)
DEVICE_FIELDS = ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "decode_tok_s", "e2e_tok_s", "peak_hbm_bytes",
                 "torch_peak_bytes", "collective_share_of_itl")
FIXTURE_DIR = Path.home() / ".cache" / "superinfer" / "w4a8-fixture"


@dataclass(frozen=True)
class Protocol:
    batch: int = 1
    prompt: int = 2048
    out: int = 256
    sampling: str = "greedy"
    warmup: int = 100
    reps: int = 3
    first_ids: int = 32


PROTOCOL = Protocol()  # G6: fixed before the card is rented
DRY_PROTOCOL = Protocol(prompt=16, out=8, warmup=2, reps=3, first_ids=8)
CONFIDENCE_BUCKET_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


@dataclass(frozen=True)
class VerificationStep:
    """One measured iteration: raw confidences of verified drafts, and its accepted prefix length.

    Include zero-draft iterations with an empty tuple; omit warmups and unverified proposals.
    """

    confidences: tuple[float, ...]
    accepted_tokens: int



class Refused(Exception):
    """A reason the run cannot start, said in one line."""


# -- the measurement -----------------------------------------------------------------------------------------------

def prompt_ids(vocab: int, n: int, seed: int = 0) -> list[int]:
    """The protocol's prompt: `n` seeded ids, the same on every run."""
    return [int(t) for t in np.random.default_rng(seed).integers(0, vocab, n)]


def stats(timeline: Sequence[tuple[float, int]], prompt: int, out: int) -> dict[str, Any]:
    """TTFT, the ITL samples and the decode rate of one request, from (time, step) observations. The first entry is
    the launch (step -1). Step s means positions up to s are written, so new token i is out at step prompt + i."""
    t0 = timeline[0][0]
    seen = [(t - t0, s) for t, s in timeline[1:] if s >= prompt]
    if not seen:
        return {"ttft_s": None, "itl_s": [], "single_steps": 0, "end_s": None, "complete": False}
    itl, single = [], 0
    for (ta, sa), (tb, sb) in zip(seen, seen[1:], strict=False):
        itl += [(tb - ta) / (sb - sa)] * (sb - sa)
        single += sb - sa == 1
    return {"ttft_s": seen[0][0], "itl_s": itl, "single_steps": single, "end_s": seen[-1][0],
            "complete": seen[-1][1] == prompt + out - 1}


def report_metrics(reps: Sequence[dict[str, Any]], protocol: Protocol, *, mode: str = "base",
                   verification_steps: Sequence[VerificationStep] | None = None) -> dict[str, Any]:
    """The shared REPORT fields for one mode; reps come from stats, records from measured iterations only.

    Spec records must be supplied explicitly: step-counter observations cannot recover acceptance or confidence.
    Buckets are [lower, upper), except the last includes 1. Empty buckets have a null acceptance rate.
    """
    if mode not in ("base", "spec_fixed", "spec_confidence"):
        raise ValueError(f"unknown report mode: {mode}")
    if mode != "base" and verification_steps is None:
        raise ValueError("spec reports require verification records")
    if mode == "base" and verification_steps:
        raise ValueError("base reports cannot contain verification records")
    steps = verification_steps if verification_steps is not None else ()
    buckets = [{"lower": lower, "upper": upper, "verified_tokens": 0, "accepted_tokens": 0,
                "rejected_tokens": 0, "acceptance_rate": None}
               for lower, upper in zip(CONFIDENCE_BUCKET_EDGES, CONFIDENCE_BUCKET_EDGES[1:], strict=False)]
    for step in steps:
        if not isinstance(step.accepted_tokens, int) or not 0 <= step.accepted_tokens <= len(step.confidences):
            raise ValueError("accepted draft count must be an integer between zero and verified count")
        for position, confidence in enumerate(step.confidences):
            if not 0 <= confidence <= 1:
                raise ValueError("verified draft confidence must be finite and in [0, 1]")
            bucket = buckets[sum(confidence >= edge for edge in CONFIDENCE_BUCKET_EDGES[1:-1])]
            bucket["verified_tokens"] += 1
            bucket["accepted_tokens"] += int(position < step.accepted_tokens)
            bucket["rejected_tokens"] += int(position >= step.accepted_tokens)
    for bucket in buckets:
        if bucket["verified_tokens"]:
            bucket["acceptance_rate"] = bucket["accepted_tokens"] / bucket["verified_tokens"]
    verified = sum(b["verified_tokens"] for b in buckets)
    rejected = sum(b["rejected_tokens"] for b in buckets)
    itl = [x for r in reps for x in r["itl_s"]]
    ttfts = [r["ttft_s"] for r in reps if r["ttft_s"] is not None]
    rates = [(protocol.out - 1) / (r["end_s"] - r["ttft_s"]) for r in reps
             if r["complete"] and r["end_s"] > r["ttft_s"]]
    e2e = [protocol.out / r["end_s"] for r in reps if r["complete"] and r["end_s"]]
    return {
        "mode": mode, "verification_steps": len(steps),
        "spec_method": None if mode == "base" else "dspark", "draft_tokens": 0 if mode == "base" else None,
        "accepted_tokens_per_step": (verified - rejected) / len(steps) if steps else (0.0 if mode == "base" else None),
        "acceptance_rate_by_confidence_bucket": buckets, "verified_tokens": verified, "rejected_tokens": rejected,
        "ttft_ms": _ms(statistics.median(ttfts)) if ttfts and len(ttfts) == len(reps) else None,
        "ttft_ms_reps": [_ms(r["ttft_s"]) for r in reps],
        "itl_p50_ms": _ms(float(np.percentile(itl, 50))) if itl else None,
        "itl_p95_ms": _ms(float(np.percentile(itl, 95))) if itl else None,
        "itl_resolution": round(sum(r["single_steps"] for r in reps) / max(1, len(reps) * (protocol.out - 1)), 3),
        "decode_tok_s": round(statistics.median(rates), 2) if rates and len(rates) == len(reps) else None,
        "e2e_tok_s": round(statistics.median(e2e), 2) if e2e and len(e2e) == len(reps) else None,
    }


def _generate_cpu(runtime: Any, prompt: list[int], out: int) -> tuple[list[int], list[tuple[float, int]]]:
    timeline = [(time.perf_counter(), -1)]
    ids = [int(runtime.prefill(0, prompt).argmax())]
    timeline.append((time.perf_counter(), len(prompt)))
    while len(ids) < out:
        ids.append(int(runtime.decode([0], [ids[-1]], [len(prompt) + len(ids) - 1])[0].argmax()))
        timeline.append((time.perf_counter(), len(prompt) + len(ids) - 1))
    runtime.free(0)
    return ids, timeline


def _generate_device(runtime: Any, prompt: list[int], out: int) -> tuple[list[int], list[tuple[float, int]]]:
    timeline: list[tuple[float, int]] = []
    sequence = runtime.kernel().generate(prompt, timeline=timeline)
    return sequence[len(prompt):], timeline


def _hbm_used(torch: Any, device: str) -> int:
    free, total = torch.cuda.mem_get_info(device)
    return int(total - free)


def measure(model: Path, protocol: Protocol, *, runtime_name: str, world: int = 1,
            log: Any = print) -> dict[str, Any]:
    """Load `model` on `runtime_name` ("mirage" or "cpu") as `world` ranks (1, or the (world, world, world) cut),
    run `protocol`, return the report."""
    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.builders.bind import bind_runtime
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.weights import map_parameters, open_checkpoint

    index = open_checkpoint(model)
    cfg = index.config
    text = cfg.get("text_config", cfg)
    argmax_tasks = 1
    if runtime_name == "mirage":
        from superinfer.mpk.adapters.mirage.runtime._native.utils import get_configurations_from_gpu

        workers, _ = get_configurations_from_gpu(0)
        argmax_tasks = workers if text["vocab_size"] % workers == 0 else 1
    plan = build_v41_graph(cfg, seq_len=protocol.prompt, max_new=protocol.out, argmax_tasks=argmax_tasks)
    log(f"plan: {len(plan.ops)} ops, activations {plan.dtype}, weights {plan.weights}, "
        f"{plan.param_bytes / 2**30:.2f} GiB")
    t = time.perf_counter()
    runtime = bind_runtime(plan, device=runtime_name, max_batch_size=1, max_model_len=protocol.prompt + protocol.out,
                           weights=map_parameters(index, plan), config=cfg, **({"world": world} if world > 1 else {}))
    collectives = len(runtime.shards[0].allreduces) if world > 1 else 0
    log(f"layout: {world} rank{'s' if world > 1 else ''}{f', the {LAYOUTS[world]} cut' if world > 1 else ''}, "
        f"{collectives} collectives per token")
    report = load_checkpoint(model, runtime.load_weight)
    load_s = time.perf_counter() - t
    log(f"loaded {report.tensors} tensors in {load_s:.1f}s on {runtime.metrics()['runtime']}")
    device = runtime_name == "mirage"
    generate = _generate_device if device else _generate_cpu
    torch = None
    if device:
        import torch

        t = time.perf_counter()
        runtime.kernel()
        log(f"compiled the persistent kernel in {time.perf_counter() - t:.1f}s")
    prompt = prompt_ids(text["vocab_size"], protocol.prompt)
    reference: list[int] | None = None
    drift: list[str] = []
    t = time.perf_counter()
    held: list[int] = []  # device bytes in use after each warmup launch: N launches must hold one launch's
    for i in range(protocol.warmup):
        ids, _ = generate(runtime, prompt, protocol.out)
        reference = reference or ids
        if ids != reference:
            drift.append(f"warmup {i}")
        if device:
            held.append(_hbm_used(torch, runtime.device))
    warmup_s = time.perf_counter() - t
    log(f"warmup: {protocol.warmup} requests in {warmup_s:.1f}s")
    if held:
        log(f"warmup device bytes in use: after launch 1 {held[0]}, after launch {len(held)} {held[-1]}, "
            f"max {max(held)} (+{max(held) - held[0]} over launch 1)")
    reps, outputs, peaks = [], [], []
    for i in range(protocol.reps):
        ids, timeline = generate(runtime, prompt, protocol.out)
        reference = reference or ids
        if ids != reference:
            drift.append(f"rep {i}")
        outputs.append(ids)
        reps.append(stats(timeline, protocol.prompt, protocol.out))
        if device:
            peaks.append(_hbm_used(torch, runtime.device))
        r = reps[-1]
        log(f"rep {i}: {len(ids)} ids, ttft {_ms(r['ttft_s'])} ms, {len(timeline) - 1} step observations")
    vocab = text["vocab_size"]
    collective_ms = round(collectives * ALPHA_US / 1e3, 4)
    metrics = report_metrics(reps, protocol)
    itl_p50 = metrics["itl_p50_ms"]
    return {
        "protocol": asdict(protocol), "engine": ENGINE, "runtime": runtime.metrics()["runtime"],
        "dtype": plan.dtype, "weights": plan.weights, "model": str(model), "fixture": cfg.get("fixture"),
        "device": torch.cuda.get_device_name(runtime.device) if device else "cpu", "commit": _commit(),
        **metrics,
        "peak_hbm_bytes": max(peaks) if peaks else None,
        "torch_peak_bytes": runtime.peak_hbm_bytes() if device else None,
        "first_ids": outputs[0][:protocol.first_ids] if outputs else [],
        "out_lengths": [len(o) for o in outputs],
        "deterministic": not drift, "drift": drift[:8],
        "out_of_vocab": sorted({t for o in outputs for t in o if not 0 <= t < vocab})[:8],
        "load_s": round(load_s, 1), "warmup_s": round(warmup_s, 1),
        "world": world, "cut": LAYOUTS[world], "collectives_per_token": collectives, "alpha_us": ALPHA_US,
        "collective_ms_per_token": collective_ms,
        "collective_share_of_itl": round(collective_ms / itl_p50, 4) if device and itl_p50 else None,
        "measured_on": "device" if device else "cpu", "device_fields": list(DEVICE_FIELDS),
    }


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds * 1e3, 3)


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                              cwd=Path(__file__).resolve().parent).stdout.strip() or None
    except OSError:
        return None


def judge(report: dict[str, Any], protocol: Protocol, *, runtime: str, collectives: int = 0) -> str | None:
    """None when the report is a complete, deterministic run of `protocol` on `runtime` with `collectives` per
    token; else the first reason."""
    if report["runtime"] != runtime:
        return f"runtime {report['runtime']}, expected {runtime}"
    if report["collectives_per_token"] != collectives:
        return f"{report['collectives_per_token']} collectives per token, expected {collectives}"
    if report["out_lengths"] != [protocol.out] * protocol.reps:
        return f"output lengths {report['out_lengths']}, expected {protocol.reps} x {protocol.out}"
    if report["out_of_vocab"]:
        return f"ids outside the vocabulary: {report['out_of_vocab']}"
    if not report["deterministic"]:
        return f"greedy output differs between requests ({', '.join(report['drift'])} vs the first)"
    wanted = ["ttft_ms", "itl_p50_ms", "itl_p95_ms", "decode_tok_s", "e2e_tok_s"]
    wanted += ["peak_hbm_bytes"] if runtime == "mirage" else []
    missing = [k for k in wanted if report[k] is None]
    if missing:
        return f"not measured: {', '.join(missing)} (step observations: itl_resolution {report['itl_resolution']})"
    if len(report["first_ids"]) != protocol.first_ids:
        return f"{len(report['first_ids'])} first ids, expected {protocol.first_ids}"
    return None


def summary(report: dict[str, Any]) -> str:
    hbm = report["peak_hbm_bytes"]
    p = report["protocol"]
    layout = f"{report['world']} card{'s' if report['world'] > 1 else ''}" + (
        f" {report['cut']}" if report["cut"] else "")
    return (f"{report['engine']}/{report['runtime']} {layout}, {report['dtype']} activations, {report['weights']} "
            f"weights, in {p['prompt']} out {p['out']}: {report['collectives_per_token']} collectives/token = "
            f"{report['collective_ms_per_token']} ms at alpha {report['alpha_us']} us, ttft {report['ttft_ms']} ms, itl p50 {report['itl_p50_ms']} / "
            f"p95 {report['itl_p95_ms']} ms, {report['decode_tok_s']} tok/s decode ({report['e2e_tok_s']} e2e), "
            f"peak HBM {'n/a' if hbm is None else f'{hbm / 1e9:.2f} GB'}, ids {report['first_ids'][:8]}")


# -- the device and the fixture ------------------------------------------------------------------------------------

def device_problem(need_bytes: int, cards: int = 1) -> str | None:
    """Why this process cannot run on CUDA devices 0..cards-1 (each SM90, each holding `need_bytes` of weights within
    HBM_FRACTION), or None."""
    try:
        import torch
    except ImportError as exc:
        return f"torch does not import ({exc})"
    if not torch.cuda.is_available():
        return f"no CUDA device visible (torch {torch.__version__}, cuda {torch.version.cuda})"
    if torch.cuda.device_count() < cards:
        return f"{torch.cuda.device_count()} CUDA device(s) visible, the layout needs {cards} SM90 cards (H200)"
    for i in range(cards):
        name = torch.cuda.get_device_name(i)
        major, minor = torch.cuda.get_device_capability(i)
        if (major, minor) != (9, 0):
            return f"device {i} is {name}, sm_{major}{minor}; the packed SM90 tasks need an SM90 card (H200)"
        total = torch.cuda.get_device_properties(i).total_memory
        if need_bytes > HBM_FRACTION * total:
            return (f"device {i} is {name} with {total / 1e9:.1f} GB; {need_bytes / 1e9:.1f} GB of weights per card "
                    f"exceed {HBM_FRACTION} of it")
    return None


def release_cut(world: int = 8, protocol: Protocol | None = None) -> dict[str, Any]:
    """The (world, world, world) cut of the W4A8 release plan at the protocol's lengths, from the release's tensor
    headers alone: each rank's plan, its collectives per token and its device weight bytes (its slices as stored,
    FP8 scales expanded per row)."""
    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes
    from superinfer.mpk.builders import weights
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.tp_shard import rank_parameters, tp_shards

    protocol = protocol or PROTOCOL
    index = weights.release_index()
    plan = build_v41_graph(index.config, seq_len=protocol.prompt, max_new=protocol.out)
    pmap = weights.map_parameters(index, plan)
    shards = tp_shards(plan, world, config=index.config)
    held = [device_weight_bytes(s.plan, rank_parameters(pmap, plan, s)) for s in shards]
    source = {i: plan.ops[src].name for i, src in enumerate(shards[0].source) if src is not None}
    kinds: dict[str, int] = {}
    for i, op in enumerate(shards[0].plan.ops):
        if op.name == "argmax_allreduce":
            kinds["argmax"] = kinds.get("argmax", 0) + 1
        elif op.name == "allreduce":  # named by the plan op it follows
            before = next(source[j] for j in range(i - 1, -1, -1) if j in source)
            kinds[before] = kinds.get(before, 0) + 1
    return {"plan": plan, "pmap": pmap, "shards": shards, "rank_bytes": held, "unmapped": pmap.unmapped_ops,
            "collectives": [len(s.allreduces) for s in shards], "kinds": kinds, "weights": plan.weights,
            "layers": index.config["text_config"]["num_hidden_layers"]}


def fixture_device_bytes() -> int:
    """The fixture's weight bytes on the device, as stored (packed codes and scales), from its headers alone."""
    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes
    from superinfer.mpk.builders import fixture
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.weights import map_parameters

    index = fixture.fixture_index()
    plan = build_v41_graph(index.config, seq_len=PROTOCOL.prompt, max_new=PROTOCOL.out)
    return device_weight_bytes(plan, map_parameters(index, plan))


def ensure_fixture(root: Path, *, log: Any = print) -> Path:
    """`root` holding the full fixture with values: written when absent, refused when it is another checkpoint."""
    from superinfer.mpk.builders import fixture
    from superinfer.mpk.builders.weights import open_checkpoint

    want = fixture.fixture_index()
    if not (root / "config.json").exists():
        root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(root).free
        if free < 1.02 * want.total_bytes:
            raise Refused(f"{root}: {free / 2**30:.1f} GiB free, the fixture needs {want.total_bytes / 2**30:.1f} GiB")
        t = time.perf_counter()
        log(f"writing the fixture into {root} ({want.total_bytes / 2**30:.1f} GiB)")
        fixture.write_fixture(root)
        log(f"fixture written in {time.perf_counter() - t:.0f}s")
    have = open_checkpoint(root)
    meta = have.config.get("fixture") or {}
    if meta.get("release_layers") != list(fixture.SMOKE_LAYERS) or "experts" in meta or meta.get("values") is False:
        raise Refused(f"{root} is not the full fixture with values (config fixture: {meta}); move it away or pass "
                      "another --fixture")
    got = {n: (t.dtype, t.shape) for n, t in have.tensors.items()}
    if got != {n: (t.dtype, t.shape) for n, t in want.tensors.items()}:
        raise Refused(f"{root}: tensors differ from fixture_index (stale fixture? rewrite it)")
    return root


# -- the dry run ---------------------------------------------------------------------------------------------------

def _engram_break(wire: Any, plans: Sequence[Any], log: Any, release_layers: Sequence[int]) -> str | None:
    """The device wiring's Engram refusal (`wire.require_engram_support`), checked here without the native core:
    a plan that omits Engram is refused before any registration, so a card would fail exactly here. Returns the
    REFUSED verdict's reason (the release's Engram layers whose lookups go unmeasured), or None."""
    for plan in plans:
        try:
            wire.require_engram_support(plan)
        except wire.WiringError as exc:
            log(f"DRY engram: {exc}")
            ids = ",".join(str(i) for i in release_layers)
            return f"Engram: layer{'s' if len(release_layers) != 1 else ''} {ids} lookups not measured"
    log("DRY engram: modelled or absent, not refused")
    return None


def _native_imports() -> str | None:
    """None when the native core imports here, else why not."""
    try:
        import importlib

        importlib.import_module("superinfer.mpk.adapters.mirage.runtime.persistent_kernel")
        return None
    except Exception as exc:  # noqa: BLE001 - any import failure means: no native registration here
        return f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"


CUT_SYNTHETIC = dict(layers=3, experts=16, tiny=True, quant="packed")  # tests/mpk/test_cpu_group.py "packed"


def dry_run_cut(protocol: Protocol, world: int = 8, *,
                log: Any = print) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """No device. The release's (world, world, world) cut checked on the CPU (its collectives, each rank's bytes
    against one H200, wiring, rank 0's native registration when the core imports), then `protocol` on the CPU
    group runtime: `world` in-process ranks of a packed synthetic, the allreduces summed in rank order.
    Returns (report, the break that fails the run, the refusal that leaves it unmeasured)."""
    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.builders import weights
    from superinfer.mpk.builders.deepseek_v4_1 import H200_HBM_BYTES

    cut = release_cut(world)
    shards, held = cut["shards"], cut["rank_bytes"]
    want = 2 * cut["layers"] + 1
    log(f"DRY release cut: {cut['layers']} layers, {cut['weights']} weights, {world} ranks of "
        f"{len(shards[0].plan.ops)} ops; collectives per token per rank {sorted(set(cut['collectives']))} "
        f"({', '.join(f'after {k} {v}' for k, v in sorted(cut['kinds'].items()))}), expected {want}")
    log(f"DRY rank weights on the device: max {max(held) / 2**30:.2f} GiB, min {min(held) / 2**30:.2f} GiB, "
        f"budget {HBM_FRACTION} x H200 {HBM_FRACTION * H200_HBM_BYTES / 2**30:.2f} GiB")
    text = weights.release_index().config["text_config"]
    tables = sum(text.get("engram_num_embeddings", [])) * text.get("engram_head_dim", 0) * 2  # bf16 rows
    if tables:
        log(f"DRY engram tables: {' + '.join(map(str, text['engram_num_embeddings']))} rows x "
            f"{text['engram_head_dim']} x 2 B = {tables / 2**30:.2f} GiB, {tables / world / 2**30:.2f} GiB per rank "
            f"over {world}; resident beside the weights {(max(held) + tables / world) / 2**30:.2f} GiB, headroom "
            f"{(HBM_FRACTION * H200_HBM_BYTES - max(held) - tables / world) / 2**30:.2f} GiB per rank (memory fits; "
            "the gather and the gate are what is missing)")
    log(f"DRY collective time at alpha {ALPHA_US} us: {want} x {ALPHA_US} us = {want * ALPHA_US / 1e3:.3f} ms per "
        "token (derived, docs/reports/alpha-measured-8xh200.md)")
    if cut["unmapped"] or set(cut["collectives"]) != {want} or max(held) > HBM_FRACTION * H200_HBM_BYTES:
        return None, (f"the release cut does not hold: unmapped {len(cut['unmapped'])}, collectives "
                      f"{sorted(set(cut['collectives']))} (expected {want}), max rank "
                      f"{max(held) / 2**30:.2f} GiB"), None
    for shard in shards:
        unwired = wire.unwired_kinds(shard.plan)
        if unwired:
            return None, f"rank {shard.rank}: unwired op kinds {', '.join(unwired)}", None
        wire.resolve(shard.plan)
    log(f"DRY wiring: ranks 0-{world - 1} resolve, unwired kinds none")
    engram = weights.release_index().config["text_config"].get("engram_layer_ids", [])
    broken = _engram_break(wire, [s.plan for s in shards], log, engram)
    native = _native_imports()
    if broken:
        log("DRY register rank 0: not attempted, the wiring refuses the plan (above)")
    elif native:
        log(f"DRY register rank 0: skipped, the native core does not import here ({native})")
    else:
        with tempfile.TemporaryDirectory(prefix="w4a8-dry-") as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(weights.release_index().config))
            rc = wire.register_only(path, PROTOCOL.out, [0] * PROTOCOL.prompt, target_cc=90, num_sms=132,
                                    packed_release=True, world=world, rank=0)
        if rc:
            return None, f"rank 0 of the {LAYOUTS[world]} cut does not register natively", None
    with tempfile.TemporaryDirectory(prefix="w4a8-dry-") as tmp:
        model = weights.write_synthetic(Path(tmp) / "cut", **CUT_SYNTHETIC,
                                        widths={"o_groups": world, "moe_intermediate_size": 256})
        log(f"DRY protocol on the CPU group runtime ({world} in-process ranks), packed synthetic, "
            f"{CUT_SYNTHETIC['layers']} layers: {asdict(protocol)}")
        os.environ.pop("SUPERINFER_MPK_RUNTIME", None)
        report = measure(model, protocol, runtime_name="cpu", world=world, log=lambda m: log(f"DRY {m}"))
    return report, judge(report, protocol, runtime="cpu", collectives=2 * CUT_SYNTHETIC["layers"] + 1), broken


def dry_run(protocol: Protocol, *, log: Any = print) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """No device. The fixture plan checked on the CPU, then `protocol` on the CPU runtime (tiny W4A8 synthetic).
    Returns (report, the break that fails the run, the refusal that leaves it unmeasured), as dry_run_cut."""
    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes, packed_refusal
    from superinfer.mpk.builders import fixture, weights
    from superinfer.mpk.builders.deepseek_v4_1 import H200_HBM_BYTES, build_v41_graph

    index = fixture.fixture_index()
    cfg = index.config
    plan = build_v41_graph(cfg, seq_len=PROTOCOL.prompt, max_new=PROTOCOL.out)
    log(f"DRY fixture: release layers {cfg['fixture']['release_layers']}, {len(index.tensors)} tensors, "
        f"{index.total_bytes / 2**30:.2f} GiB; plan {len(plan.ops)} ops, {plan.dtype} activations, "
        f"{plan.weights} weights")
    pmap = weights.map_parameters(index, plan)
    held = device_weight_bytes(plan, pmap)
    refusal = packed_refusal(plan, pmap)
    log(f"DRY map: {len(pmap.unmapped_ops)} unmapped ops, {len(pmap.packed)} packed tensors, packed refusal "
        f"{refusal or 'none'}; {held / 2**30:.2f} GiB on the device, budget {HBM_FRACTION} x H200 "
        f"{HBM_FRACTION * H200_HBM_BYTES / 2**30:.2f} GiB")
    if pmap.unmapped_ops or refusal or held > HBM_FRACTION * H200_HBM_BYTES or plan.weights != "w4a8":
        return None, "the fixture plan does not map, refuses, or does not fit one H200", None
    unwired = wire.unwired_kinds(plan)
    wire.resolve(plan)
    log(f"DRY wiring: {len(plan.ops)} ops resolve, unwired kinds {unwired or 'none'}")
    if unwired:
        return None, f"unwired op kinds: {', '.join(unwired)}", None
    text = cfg.get("text_config", cfg)
    release = cfg["fixture"]["release_layers"]  # the fixture renumbers its layers; name the release's
    broken = _engram_break(wire, [plan], log, [release[i] for i in text.get("engram_layer_ids", [])])
    native = _native_imports()
    if broken:
        log("DRY register: not attempted, the wiring refuses the plan (above)")
    elif native:
        log(f"DRY register: skipped, the native core does not import here ({native})")
    else:
        with tempfile.TemporaryDirectory(prefix="w4a8-dry-") as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(cfg))
            rc = wire.register_only(path, PROTOCOL.out, [0] * PROTOCOL.prompt, target_cc=90, num_sms=132,
                                    packed_release=True)
        if rc:
            return None, "the fixture plan does not register natively", None
    with tempfile.TemporaryDirectory(prefix="w4a8-dry-") as tmp:
        model = weights.write_synthetic(Path(tmp) / "tiny", layers=4, experts=8, tiny=True, quant="packed")
        log(f"DRY protocol on the CPU runtime, tiny W4A8 synthetic: {asdict(protocol)}")
        os.environ.pop("SUPERINFER_MPK_RUNTIME", None)
        report = measure(model, protocol, runtime_name="cpu", log=lambda m: log(f"DRY {m}"))
    return report, judge(report, protocol, runtime="cpu"), broken


# -- the commands --------------------------------------------------------------------------------------------------

def run(kind: str, argv: list[str] | None = None) -> int:
    tag = f"{kind.upper()}-W4A8"
    p = argparse.ArgumentParser(prog=f"python -m superinfer.mpk.adapters.mirage.single_card {kind}")
    p.add_argument("--fixture", type=Path, default=FIXTURE_DIR, help=f"fixture checkpoint dir (default {FIXTURE_DIR})")
    p.add_argument("--dry-run", action="store_true", help="no device: plan checks and the protocol on the CPU")
    p.add_argument("--report", type=Path, help="also append the REPORT JSON to this file")
    if kind == "bench":
        for flag in ("prompt", "out", "warmup", "reps"):
            p.add_argument(f"--{flag}", type=int)
        p.add_argument("--layout", type=int, choices=sorted(LAYOUTS), default=1,
                       help="1: one card, the G3 fixture; 8: eight cards, the (8, 8, 8) cut of --model")
        p.add_argument("--model", type=Path, help="with --layout 8: the W4A8 release checkpoint dir")
    a = p.parse_args(argv)
    world = getattr(a, "layout", 1)
    base = DRY_PROTOCOL if a.dry_run else PROTOCOL
    if kind == "bench":
        base = replace(base, **{k: getattr(a, k) for k in ("prompt", "out", "warmup", "reps")
                                if getattr(a, k) is not None})
        base = replace(base, first_ids=min(base.first_ids, base.out))
    print(f"{tag}: protocol {json.dumps(asdict(base))}, layout {world} card{'s' if world > 1 else ''}"
          f"{f' {LAYOUTS[world]}' if world > 1 else ''}{' (dry run: no device)' if a.dry_run else ''}", flush=True)
    refused = None  # a refusal leaves the run unmeasured without breaking it: its own verdict, exit 0
    try:
        if a.dry_run:
            report, reason, refused = dry_run_cut(base, world) if world > 1 else dry_run(base)
        elif world > 1:
            cut = release_cut(world, base)
            problem = device_problem(max(cut["rank_bytes"]), cards=world)
            if problem:
                raise Refused(f"{problem}; nothing loaded or launched (--dry-run runs the CPU path)")
            if a.model is None or not (a.model / "config.json").is_file():
                raise Refused(f"--layout {world} needs --model DIR, the W4A8 release checkpoint (got {a.model})")
            try:
                report = measure(a.model, base, runtime_name="mirage", world=world)
            except RuntimeError as exc:
                if "cut in one process" not in str(exc):
                    raise
                raise Refused(f"the {world}-card device run needs one process per rank with an NVSHMEM launch "
                              f"(docs/reports/8card-design.md task 9), which does not exist yet: {exc}") from exc
            reason = judge(report, base, runtime="mirage", collectives=cut["collectives"][0])
        else:
            problem = device_problem(fixture_device_bytes())
            if problem:
                raise Refused(f"{problem}; nothing written or launched (--dry-run runs the CPU path)")
            model = ensure_fixture(a.fixture)
            report = measure(model, base, runtime_name="mirage")
            reason = judge(report, base, runtime="mirage")
    except Refused as exc:
        print(f"{tag}: FAIL {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - any crash Python sees is a verdict; scripts/smoke-w4a8.sh covers the rest
        import traceback

        traceback.print_exc()
        first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        print(f"{tag}: FAIL {type(exc).__name__}: {first}", flush=True)
        return 1
    if report is not None:
        line = json.dumps(report)
        print(f"REPORT {line}")
        if a.report:
            with a.report.open("a") as f:
                f.write(line + "\n")
    if reason:
        print(f"{tag}: FAIL {reason}")
        return 1
    if refused:
        print(f"{tag}: REFUSED {refused}")
        return 0
    print(f"{tag}: {'DRY-RUN ' if a.dry_run else ''}PASS {summary(report)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("smoke", "bench"):
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    return run(argv[0], argv[1:])


if __name__ == "__main__":
    sys.exit(main())
