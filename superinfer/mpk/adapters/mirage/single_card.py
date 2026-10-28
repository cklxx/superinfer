"""The single-card W4A8 run: the G6 protocol measured on the G3 fixture (docs/checklist-w4a8-mpk.md G5, G6).

    python -m superinfer.mpk.adapters.mirage.single_card smoke [--fixture DIR] [--dry-run]   # scripts/smoke-w4a8.sh
    python -m superinfer.mpk.adapters.mirage.single_card bench [--fixture DIR] [--model DIR] [--dry-run]
        [--layout all|single|eight] [--prompt N --out N --warmup N --reps N]                 # scripts/bench-w4a8.sh

`smoke` runs PROTOCOL as fixed, nothing overridable: one request, batch 1, a 2048-token prompt, 256 tokens out,
greedy, 100 warmup requests, then 3 measured ones. It prints one REPORT line (JSON) with TTFT, ITL p50/p95,
tok/s, peak HBM, the first 32 output ids, `engine`, `runtime` and the plan's dtypes, and then one verdict line:
`SMOKE-W4A8: PASS ...` or `SMOKE-W4A8: FAIL <the reason>`.
`bench` runs both the fixture and the eight-card (8,8,8) release shard, with lengths and counts overridable.
It uses this REPORT schema plus layout, collective count and alpha-based collective ms. Device Engram refusals
still apply; bench --dry-run checks target headers and measures tiny CPU synthetics with 0 and 81 collectives.
Its verdict line is `BENCH-W4A8: ...`.

The single-card layout takes the fixture generator's checkpoint (superinfer.mpk.builders.fixture).
The eight-card device layout takes --model RELEASE_DIR and launches eight MPI ranks on one host.
Without --fixture the single-card layout uses
~/.cache/superinfer/w4a8-fixture, and write it there (57.7 GiB) when it is absent. The device is checked first:
anything but one SM90 card with room for the fixture fails, naming what it found, before the fixture is written.

--dry-run needs no device, for either command (`dry_run(protocol, world=)`). It checks the layout's target on the
CPU at the release widths (`target_plan`: the fixture on one card, the release's (8,8,8) cut on eight): every rank's
plan maps, nothing refuses, it fits one H200 per card, every op has a wired task and the dataflow resolves, and when
the native core imports and the wiring does not refuse the plan, rank 0 registers. It then runs the whole protocol
path (the same generate, timeline, statistics and verdict code) on the CPU runtime against a tiny W4A8 synthetic
with the target's layer count, at DRY_PROTOCOL's lengths.
For one card, an existing --fixture config is used; otherwise the generated default has no Engram module.

Timing. The CPU runtime is timed per token on the host. The device runs the request as one persistent-kernel launch:
prefill, then decode to the end. A host thread reads the device's step counter through a side stream while that
launch runs (`wire.WiredKernel.generate(timeline=...)`), so per-token times are observed, not inferred. TTFT is
the launch to the first step at or past the prompt's end. ITL is the time between two observations divided by
the steps between them. `itl_resolution` is the share of decode steps seen one at a time. `decode_tok_s` is
(out - 1) / (end - TTFT). `e2e_tok_s` is out / end.

Each REPORT row names its `mode`. `report_metrics` also accepts spec_fixed/spec_confidence verification records
for reporting only; the executable bench still runs base. Accepted/verified/rejected counts refer to drafts,
excluding the correction/bonus token. Confidence buckets use raw scores and only drafts sent for verification.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import re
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

from superinfer.mpk.adapters.mirage import diagnostic
from superinfer.mpk.adapters.mirage.bind import HBM_FRACTION

ENGINE = "mpk"
ALPHA_US = 34.68  # one 10,240 B allreduce over 8 H200s, NCCL p50 (docs/reports/alpha-measured-8xh200.md)
LAYOUTS = {1: None, 4: "(4, 4, 4)", 8: "(8, 8, 8)"}  # world -> the tensor- and expert-parallel cut, none on one card
# REPORT fields that only a real card fills; on the CPU (the dry run) they are null, or host timings of the CPU
# runtime (`measured_on` says which)
DEVICE_FIELDS = ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "decode_tok_s", "e2e_tok_s", "peak_hbm_bytes",
                 "torch_peak_bytes", "collective_share_of_itl")
# The Engram-free subset is an explicit, recorded omission; the wrapper script turns it on.
DROP_ENGRAM = os.environ.get("W4A8_DROP_ENGRAM", "") == "1"
# Engram with its tables in host memory: each device rank maps the unsharded tables of the W4A8_LOCAL_DIR snapshot
# (engram_host.map_host_tables, one page-cache copy per node) and wires them into its plan (bench-eight --world 4)
ENGRAM_HOST = os.environ.get("W4A8_ENGRAM_HOST", "") == "1"
FIXTURE_DIR = Path.home() / ".cache" / "superinfer" / "w4a8-fixture"


def prefill_rows() -> dict[str, int]:
    """build_v41_graph's rows=R under W4A8_PREFILL_ROWS=R (1..R_MAX): the device plan carries R tokens per pass, and
    the offline scheduler feeds a prompt R tokens per iteration (chunked prefill; decode stays one token). Unset: {},
    the one-row plan."""
    from superinfer.mpk.builders.deepseek_v4_1 import R_MAX

    value = os.environ.get("W4A8_PREFILL_ROWS", "")
    if not value:
        return {}
    if not value.isdigit() or not 1 <= int(value) <= R_MAX:
        raise ValueError(f"W4A8_PREFILL_ROWS={value!r}: 1..{R_MAX} tokens per pass (the rings hold R_MAX)")
    return {"rows": int(value)} if int(value) > 1 else {}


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

# The pinned release tokenizer's <｜Assistant｜> and <think> (DeepSeek-V4.1-Flash-1017 @ 1bae0e10): the generation
# prefix a thinking-mode request ends in (superinfer/models/chat.py; scripts/node_reference.py CHAT frames its prompts so)
GENERATION = (128804, 128821)


def ends_in_generation(vocab: int, ids: Sequence[int]) -> bool:
    """Whether a prompt ends in GENERATION; always true for a vocabulary without those ids (the small test
    checkpoints')."""
    return vocab <= max(GENERATION) or tuple(ids[-2:]) == GENERATION


def prompt_ids(vocab: int, n: int, seed: int = 0) -> list[int]:
    """The protocol's prompt: `n` seeded ids, the same on every run, the last two GENERATION when the vocabulary holds
    them; or, when W4A8_PROMPT_IDS names a file, the JSON list of ids in it (tokenized text,
    scripts/node-reference-check.sh), which must hold exactly `n` ids below `vocab` and end in GENERATION."""
    path = os.environ.get("W4A8_PROMPT_IDS", "")
    if path:
        ids = [int(t) for t in json.loads(Path(path).read_text())]
        if len(ids) != n or not all(0 <= t < vocab for t in ids):
            raise Refused(f"W4A8_PROMPT_IDS={path}: {len(ids)} ids in [{min(ids, default=None)}, "
                          f"{max(ids, default=None)}]; the protocol needs {n} ids below {vocab}")
        if not ends_in_generation(vocab, ids):
            raise Refused(f"W4A8_PROMPT_IDS={path}: ends {ids[-2:]}, not <｜Assistant｜><think> {list(GENERATION)}")
        return ids
    ids = [int(t) for t in np.random.default_rng(seed).integers(0, vocab, n)]
    if vocab > max(GENERATION) and n >= len(GENERATION):
        ids[-len(GENERATION):] = GENERATION
    return ids


def token_diff(a: Sequence[int], b: Sequence[int]) -> dict[str, Any]:
    """Exact output-id comparison; positions are zero-based, excluding the prompt."""
    different = [i for i in range(max(len(a), len(b))) if i >= min(len(a), len(b)) or a[i] != b[i]]
    return {"lengths": [len(a), len(b)], "different_ids": len(different),
            "first_differing_position": different[0] if different else None}


def _argmax_tasks(vocab: int, runtime_name: str, world: int = 1) -> int:
    if runtime_name == "mirage" and world == 1:
        from superinfer.mpk.adapters.mirage.runtime._native.utils import get_configurations_from_gpu

        workers, _ = get_configurations_from_gpu(0)
        return workers if vocab % workers == 0 else 1
    return 1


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


def measure(model: Path, protocol: Protocol, *, runtime_name: str, log: Any = print,
            world: int = 1, rank: int | None = None, barrier: Any = None,
            alpha: float | None = ALPHA_US) -> dict[str, Any]:
    """Load `model` on `runtime_name` ("mirage" or "cpu"), run `protocol`, return the report. `alpha` None: no
    allreduce latency measured at this world (4), so the collective estimate is null."""
    commit = _commit()  # Resolve before loading weights or running an untraceable measurement.
    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.builders.bind import bind_runtime
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.weights import map_parameters, open_checkpoint

    index = open_checkpoint(model)
    if diag := diagnostic.describe(index.config):
        log(f"DIAG {diag}")
    cfg = diagnostic.config(index.config)
    text = cfg.get("text_config", cfg)
    argmax_tasks = _argmax_tasks(text["vocab_size"], runtime_name, world)
    plan = build_v41_graph(cfg, seq_len=protocol.prompt, max_new=protocol.out, argmax_tasks=argmax_tasks,
                           drop_engram_layers=DROP_ENGRAM, **diagnostic.plan_options(), **prefill_rows())
    log(f"plan: {len(plan.ops)} ops, activations {plan.dtype}, weights {plan.weights}, "
        f"{plan.param_bytes / 2**30:.2f} GiB")
    t = time.perf_counter()
    host = {}
    if ENGRAM_HOST and runtime_name == "mirage":
        from superinfer.mpk.adapters.mirage.engram_host import map_host_tables, token_table

        snapshot = Path(os.environ["W4A8_LOCAL_DIR"])
        host["host_tables"] = map_host_tables(snapshot, cfg, register=True, log=log, world=world)
        # the compressed n-gram vocabulary: tokenizer id -> Engram id, int32 [vocab] (the decoder's engram_ngram)
        host["extra_meta"] = {"engram_token_table": token_table(snapshot / "tokenizer.json")}
    runtime = bind_runtime(plan, device=runtime_name, max_batch_size=1, max_model_len=protocol.prompt + protocol.out,
                           weights=map_parameters(index, plan), config=cfg, world=world, rank=rank, **host)
    take = rank_loader(runtime, plan, rank, world) if runtime_name == "mirage" and world > 1 else runtime.load_weight
    collectives = sum(op.name in ("allreduce", "argmax_allreduce") for op in runtime.plan.ops)
    if world > 1 and rank is None:
        collectives = len(runtime.shards[0].allreduces)
    log(f"layout: {world} rank{'s' if world > 1 else ''}, {collectives} collectives per token")
    # a diagnostic plan leaves layers or the hc weights out: their bytes are not read at all
    wanted = None if diag is None else (lambda name: name in runtime.weights.entries or name in runtime.weights.scale_of)
    report = load_checkpoint(model, take, wanted=wanted)
    load_s = time.perf_counter() - t
    log(f"loaded {report.tensors} tensors in {load_s:.1f}s on {runtime.metrics()['runtime']}")
    device = runtime_name == "mirage"
    generate = _generate_device if device else _generate_cpu
    torch = None
    if device:
        import torch

        torch.cuda.set_device(runtime.device)
        t = time.perf_counter()
        runtime.kernel()
        log(f"compiled the persistent kernel in {time.perf_counter() - t:.1f}s")
    prompt = prompt_ids(text["vocab_size"], protocol.prompt)
    if os.environ.get("W4A8_PROMPT_IDS"):
        log(f"prompt: {len(prompt)} ids from W4A8_PROMPT_IDS={os.environ['W4A8_PROMPT_IDS']}, {prompt[:8]}...")
    reference: list[int] | None = None
    drift: list[str] = []
    drift_details: list[dict[str, Any]] = []
    t = time.perf_counter()
    held: list[int] = []  # device bytes in use after each warmup launch: N launches must hold one launch's
    for i in range(protocol.warmup):
        if barrier is not None:
            barrier()  # align MPI requests before starting the timed kernel launch
        ids, _ = generate(runtime, prompt, protocol.out)
        reference = reference or ids
        if ids != reference:
            drift.append(f"warmup {i}")
            if len(drift_details) < 8:
                drift_details.append({"request": drift[-1], **token_diff(reference, ids)})
        if device:
            held.append(_hbm_used(torch, runtime.device))
        log(f"warmup {i + 1}/{protocol.warmup}: {time.perf_counter() - t:.1f}s since the first")
    warmup_s = time.perf_counter() - t
    log(f"warmup: {protocol.warmup} requests in {warmup_s:.1f}s")
    if held:
        log(f"warmup device bytes in use: after launch 1 {held[0]}, after launch {len(held)} {held[-1]}, "
            f"max {max(held)} (+{max(held) - held[0]} over launch 1)")
    reps, outputs, peaks, timelines = [], [], [], []
    for i in range(protocol.reps):
        if barrier is not None:
            barrier()
        ids, timeline = generate(runtime, prompt, protocol.out)
        reference = reference or ids
        if ids != reference:
            drift.append(f"rep {i}")
            if len(drift_details) < 8:
                drift_details.append({"request": drift[-1], **token_diff(reference, ids)})
        outputs.append(ids)
        reps.append(stats(timeline, protocol.prompt, protocol.out))
        # Seconds after the launch: stats() of this list gives the same floats, so the report can be re-derived.
        timelines.append([[t - timeline[0][0], step] for t, step in timeline])
        if device:
            peaks.append(_hbm_used(torch, runtime.device))
        r = reps[-1]
        log(f"rep {i}: {len(ids)} ids, ttft {_ms(r['ttft_s'])} ms, {len(timeline) - 1} step observations")
    vocab = text["vocab_size"]
    metrics = report_metrics(reps, protocol)
    collective_ms = None if alpha is None else round(collectives * alpha / 1e3, 4)
    itl_p50 = metrics["itl_p50_ms"]
    return {
        "protocol": asdict(protocol), "engine": ENGINE, "runtime": runtime.metrics()["runtime"],
        "dtype": plan.dtype, "weights": plan.weights, "model": str(model), "fixture": cfg.get("fixture"),
        "device": torch.cuda.get_device_name(runtime.device) if device else "cpu", "commit": commit,
        **metrics,
        "peak_hbm_bytes": max(peaks) if peaks else None,
        "torch_peak_bytes": runtime.peak_hbm_bytes() if device else None,
        "first_ids": outputs[0][:protocol.first_ids] if outputs else [],
        "out_lengths": [len(o) for o in outputs],
        "deterministic": not drift, "drift": drift[:8], "drift_details": drift_details,
        "out_of_vocab": sorted({t for o in outputs for t in o if not 0 <= t < vocab})[:8],
        "load_s": round(load_s, 1), "warmup_s": round(warmup_s, 1),
        "world": world, "cut": LAYOUTS[world], "collectives_per_token": collectives, "alpha_us": alpha,
        "collective_ms_per_token": collective_ms,
        "collective_share_of_itl": round(collective_ms / itl_p50, 4) if device and itl_p50 and collective_ms else None,
        "measured_on": "device" if device else "cpu", "device_fields": list(DEVICE_FIELDS),
        "timelines_s": timelines,
    }


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds * 1e3, 3)


def _known_commit(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{40}", value) is not None and value != "0" * 40


def _commit() -> str:
    """Packaged source first, then this checkout, then an explicit operator-supplied revision."""
    root = Path(__file__).resolve().parents[4]
    record = root / "SOURCE_REVISION"
    try:
        lines = record.read_text().splitlines()
    except FileNotFoundError:
        pass
    else:
        if lines and _known_commit(lines[0].strip()):
            return lines[0].strip().lower()
        raise Refused(f"invalid source revision in {record}: expected a full 40-character commit SHA")
    try:
        done = subprocess.run(["git", "rev-parse", "--show-toplevel", "HEAD"], capture_output=True, text=True,
                              timeout=10, cwd=root)
        lines = done.stdout.strip().splitlines()
        # A copied tree nested inside another checkout must not inherit that checkout's revision.
        if done.returncode == 0 and len(lines) == 2 and Path(lines[0]).resolve() == root and _known_commit(lines[1]):
            return lines[1].lower()
    except (OSError, subprocess.TimeoutExpired):
        pass
    commit = os.environ.get("SUPERINFER_SOURCE_COMMIT", "").strip()
    if _known_commit(commit):
        return commit.lower()
    raise Refused("unknown source revision: need SOURCE_REVISION, a git checkout, or "
                  "SUPERINFER_SOURCE_COMMIT with a full 40-character commit SHA")


def judge(report: dict[str, Any], protocol: Protocol, *, runtime: str, collectives: int = 0) -> str | None:
    """None when the report is a complete, deterministic run of `protocol` on `runtime` with `collectives` per
    token; else the first reason."""
    if not _known_commit(report.get("commit")):
        return f"unknown source revision: commit={report.get('commit')!r}; expected a full 40-character SHA"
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


def summary(report: dict[str, Any], *, include_layout: bool = False) -> str:
    hbm = report["peak_hbm_bytes"]
    p = report["protocol"]
    layout = f"{report['world']} card{'s' if report['world'] > 1 else ''}, " if include_layout else ""
    return (f"{report['engine']}/{report['runtime']} {layout}{report['dtype']} activations, {report['weights']} weights, "
            f"in {p['prompt']} out {p['out']}: ttft {report['ttft_ms']} ms, itl p50 {report['itl_p50_ms']} / "
            f"p95 {report['itl_p95_ms']} ms, {report['decode_tok_s']} tok/s decode ({report['e2e_tok_s']} e2e), "
            f"peak HBM {'n/a' if hbm is None else f'{hbm / 1e9:.2f} GB'}, ids {report['first_ids'][:8]}")


# -- the device and the fixture ------------------------------------------------------------------------------------

def device_problem(cards: int, need_bytes: int) -> str | None:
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
    plan = build_v41_graph(index.config, seq_len=protocol.prompt, max_new=protocol.out, drop_engram_layers=DROP_ENGRAM)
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
    plan = build_v41_graph(index.config, seq_len=PROTOCOL.prompt, max_new=PROTOCOL.out, drop_engram_layers=DROP_ENGRAM)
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

BENCH_WIDTHS = {"vocab_size": 256, "hidden_size": 64, "head_dim": 32, "q_lora_rank": 64,
                "o_lora_rank": 32, "o_groups": 8, "moe_intermediate_size": 256}


def target_plan(world: int, protocol: Protocol | None = None, *, fixture_root: Path | None = None,
                log: Any = print, alpha: float | None = ALPHA_US) -> dict[str, Any]:
    """The layout's target checked on the CPU from its tensor headers alone, nothing allocated: the G3 fixture on one
    card, the release's (world, world, world) cut on `world`, at the protocol's lengths. Refused unless every rank's
    plan maps, nothing refuses, every rank's weights fit one H200, every op has a wired task and every rank's dataflow
    resolves. The wiring's Engram refusal is recorded (`engram_refusal`), not raised. Returns the plan, each rank's
    plan and map (`plans`, `maps`; `shards` on world > 1), device weight bytes (`rank_bytes`), collectives per token
    (`collectives`, fixed by check_tp_shards), the allreduces by the plan op they follow (`kinds`), and the bench
    REPORT's target fields (`target`). `alpha` None: no allreduce latency measured at this world (4), logged n/a."""
    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes, packed_refusal
    from superinfer.mpk.builders import fixture, weights
    from superinfer.mpk.builders.deepseek_v4_1 import H200_HBM_BYTES, HC_OPS, build_v41_graph
    from superinfer.mpk.builders.tp_shard import rank_bytes, rank_parameters, tp_shards

    protocol = protocol or PROTOCOL
    if world == 1:
        config_path = fixture_root / "config.json" if fixture_root is not None else None
        cfg = json.loads(config_path.read_text()) if config_path is not None and config_path.is_file() else None
        log(f"DRY config: {config_path}" if cfg is not None else
            "DRY config: generated single-card fixture (no Engram module)")
        index = fixture.fixture_index(cfg)
    else:
        index = weights.release_index()
    if diag := diagnostic.describe(index.config):
        log(f"DIAG {diag}")
    if rows := prefill_rows().get("rows"):
        log(f"PREFILL {rows} tokens per pass (W4A8_PREFILL_ROWS): a {protocol.prompt}-token prompt in "
            f"{-(-protocol.prompt // rows)} iterations, decode one token per pass")
    cfg = diagnostic.config(index.config)
    text = cfg.get("text_config", cfg)
    plan = build_v41_graph(cfg, seq_len=protocol.prompt, max_new=protocol.out, drop_engram_layers=DROP_ENGRAM,
                           **diagnostic.plan_options(), **prefill_rows())
    pmap = weights.map_parameters(index, plan)
    shards, kinds = None, {}
    if world == 1:
        plans, maps, collectives = [plan], [pmap], [0]
    else:
        shards = tp_shards(plan, world, config=cfg)  # check_tp_shards fixes every rank's allreduce count
        plans = [s.plan for s in shards]
        maps = [rank_parameters(pmap, plan, s) for s in shards]
        collectives = [len(s.allreduces) for s in shards]
        want = 2 * text["num_hidden_layers"] + 1
        if collectives != [want] * world:
            raise Refused(f"target collective counts {collectives}; expected {want} per rank/token")
        source = {i: plan.ops[src].name for i, src in enumerate(shards[0].source) if src is not None}
        for i, op in enumerate(shards[0].plan.ops):
            if op.name == "argmax_allreduce":
                kinds["argmax"] = kinds.get("argmax", 0) + 1
            elif op.name == "allreduce":  # named by the plan op it follows
                before = next(source[j] for j in range(i - 1, -1, -1) if j in source)
                kinds[before] = kinds.get(before, 0) + 1
    held = [device_weight_bytes(p, m) for p, m in zip(plans, maps, strict=True)]
    budget = HBM_FRACTION * H200_HBM_BYTES
    if world == 1:
        log(f"DRY fixture: release layers {cfg['fixture']['release_layers']}, {len(index.tensors)} tensors, "
            f"{index.total_bytes / 2**30:.2f} GiB; plan {len(plan.ops)} ops, {plan.dtype} activations, "
            f"{plan.weights} weights")
    else:
        log(f"DRY release cut: {text['num_hidden_layers']} layers, {plan.weights} weights, {world} ranks of "
            f"{len(plans[0].ops)} ops; collectives per token per rank {sorted(set(collectives))} "
            f"({', '.join(f'after {k} {v}' for k, v in sorted(kinds.items()))})")
    unmapped = [op for m in maps for op in m.unmapped_ops]
    refusal = next((r for r in (packed_refusal(p, m) for p, m in zip(plans, maps, strict=True)) if r), None)
    spread = "" if world == 1 else f" (max rank; min {min(held) / 2**30:.2f} GiB)"
    log(f"DRY map: {len(unmapped)} unmapped ops, {len(pmap.packed)} packed tensors, packed refusal "
        f"{refusal or 'none'}; {max(held) / 2**30:.2f} GiB on the device{spread}, budget {HBM_FRACTION} x H200 "
        f"{budget / 2**30:.2f} GiB")
    name = "fixture plan" if world == 1 else f"{LAYOUTS[world]} release cut"
    if unmapped or refusal or max(held) > budget or plan.weights != "w4a8":
        raise Refused(f"the {name} does not map, refuses, or does not fit one H200")
    unwired = sorted({kind for p in plans for kind in wire.unwired_kinds(p)})
    for p in plans:
        wire.resolve(p)
    ranks = "" if world == 1 else f" on each of {world} ranks"
    log(f"DRY wiring: {len(plans[0].ops)} ops resolve{ranks}, unwired kinds {unwired or 'none'}")
    if unwired:
        raise Refused(f"unwired op kinds: {', '.join(unwired)}")
    engram_refusal = None
    for p in plans:
        try:
            wire.require_engram_support(p)
        except wire.WiringError as exc:
            engram_refusal = str(exc)
            break
    log(f"DRY engram: {engram_refusal}" if engram_refusal else "DRY engram: modelled or absent, not refused")
    hc = sum(op.name in HC_OPS for op in plan.ops)
    log(f"DRY hc: {hc} hyper-connection ops on SM90 tasks (v41_hc_hopper.cuh)" if hc else "DRY hc: absent from the config")
    release = cfg["fixture"]["release_layers"] if world == 1 else range(text["num_hidden_layers"])
    tables = sum(text.get("engram_num_embeddings", [])) * text.get("engram_head_dim", 0) * 2  # bf16 rows
    if world > 1 and tables:
        log(f"DRY engram tables: {' + '.join(map(str, text['engram_num_embeddings']))} rows x "
            f"{text['engram_head_dim']} x 2 B = {tables / 2**30:.2f} GiB, {tables / world / 2**30:.2f} GiB per rank "
            f"over {world}; resident beside the weights {(max(held) + tables / world) / 2**30:.2f} GiB, headroom "
            f"{(budget - max(held) - tables / world) / 2**30:.2f} GiB per rank "
            + ("(memory fits; the gather and the gate are what is missing)" if max(held) + tables / world <= budget
               else "(does not fit on the device; the tables must stay in host memory)"))
    if world > 1 and alpha is None:
        log(f"DRY collective time: {collectives[0]} x alpha n/a (no {world}-rank allreduce measured; the 8-rank "
            "alpha is not inherited)")
    elif world > 1:
        log(f"DRY collective time at alpha {alpha} us: {collectives[0]} x {alpha} us = "
            f"{collectives[0] * alpha / 1e3:.3f} ms per token (derived from the {world}-rank alpha report)")
    tensors = [(n, info.dtype, info.shape) for n, info in index.tensors.items()]
    experts = plan.derived["n_routed_experts"][0]
    stored = max(rank_bytes(tensors, rank, world, experts) for rank in range(world))
    return {"plan": plan, "pmap": pmap, "shards": shards, "plans": plans, "maps": maps, "rank_bytes": held,
            "unmapped": unmapped, "collectives": collectives, "kinds": kinds, "weights": plan.weights,
            "layers": text["num_hidden_layers"], "config": cfg, "engram_refusal": engram_refusal,
            "engram_layers": [release[i] for i in text.get("engram_layer_ids", [])],
            "target": {"layout": [world, world, world], "cards": world,
                       "target": "G3 fixture (~63 GB in use)" if world == 1 else f"release ({world},{world},{world}) shard",
                       "target_mapped_weight_bytes_per_card": max(held), "target_stored_bytes_per_card": stored,
                       "target_device_refusal": engram_refusal.splitlines()[0] if engram_refusal else None,
                       "collective_count": collectives[0]}}


def _native_imports() -> str | None:
    """None when the native core imports here, else why not."""
    try:
        import importlib

        importlib.import_module("superinfer.mpk.adapters.mirage.runtime.persistent_kernel")
        return None
    except Exception as exc:  # noqa: BLE001 - any import failure means: no native registration here
        return f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"



def dry_run(protocol: Protocol, *, world: int = 1, cut: dict[str, Any] | None = None,
            fixture_root: Path | None = None, log: Any = print,
            alpha: float = ALPHA_US) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """No device. `target_plan(world)` (or the `cut` it returned), rank 0's native registration when the core imports
    and the wiring does not refuse the plan, then `protocol` on the CPU runtime against a tiny W4A8 synthetic with the
    target's layer count: on one card, or on `world` in-process ranks (the CPU group, its allreduces summed in rank
    order), so the synthetic runs the target's collectives per token. Returns (report, the break that fails the run,
    the refusal that leaves it unmeasured). Release-header cuts retain the three-layer, seven-collective CPU
    rehearsal; its measured count is separate from the release target's 81 collectives."""
    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.builders import weights
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.tp_shard import tp_shards

    release_entry = cut is not None and "config" not in cut
    if release_entry:
        release = cut
        cut = target_plan(world, protocol, log=log, alpha=alpha)
        for key in ("rank_bytes", "collectives", "unmapped", "weights"):
            if release[key] != cut[key]:
                raise Refused(f"release cut differs from target: {key}")
    if cut is None:
        try:
            cut = target_plan(world, protocol, fixture_root=fixture_root, log=log, alpha=alpha)
        except Refused as exc:
            return None, str(exc), None
    layers = cut["engram_layers"]
    broken = (f"Engram: layer{'s' if len(layers) != 1 else ''} {','.join(map(str, layers))} lookups not measured"
              if cut["engram_refusal"] else None)
    native = _native_imports()
    rank = "" if world == 1 else " rank 0"
    if broken:
        log(f"DRY register{rank}: not attempted, the wiring refuses the plan (above)")
    elif native:
        log(f"DRY register{rank}: skipped, the native core does not import here ({native})")
    else:
        with tempfile.TemporaryDirectory(prefix="w4a8-dry-") as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(cut["config"]))
            rc = wire.register_only(path, PROTOCOL.out, [0] * PROTOCOL.prompt, target_cc=90, num_sms=132,
                                    packed_release=True, world=world, rank=0)
        if rc:
            return None, ("the fixture plan does not register natively" if world == 1 else
                          f"rank 0 of the {LAYOUTS[world]} cut does not register natively"), None
    with tempfile.TemporaryDirectory(prefix=f"w4a8-dry-{world}-") as tmp:
        synthetic_layers = 3 if release_entry else cut["layers"]
        model = weights.write_synthetic(Path(tmp) / "tiny", layers=synthetic_layers,
                                        experts=16 if release_entry else 8, tiny=True,
                                        quant="packed", widths=BENCH_WIDTHS)
        synthetic_cfg = weights.open_checkpoint(model).config
        synthetic_plan = build_v41_graph(synthetic_cfg, seq_len=protocol.prompt, max_new=protocol.out)
        counts = [0] if world == 1 else [len(s.allreduces) for s in tp_shards(synthetic_plan, world, config=synthetic_cfg)]
        expected = 7 if release_entry and world > 1 else cut["collectives"][0]
        if counts != [expected] * world:
            raise Refused(f"CPU measurement collective counts differ: {counts}; expected {expected} per rank/token")
        where = "" if world == 1 else f", {world} in-process ranks"
        log(f"DRY protocol on the CPU runtime, tiny W4A8 synthetic, {synthetic_layers} layers{where}: {asdict(protocol)}")
        # The dry run selects the CPU runtime explicitly. Restore a caller's forced adapter afterwards.
        forced = os.environ.pop("SUPERINFER_MPK_RUNTIME", None)
        try:
            report = measure(model, protocol, runtime_name="cpu", world=world, log=lambda m: log(f"DRY {m}"), alpha=alpha)
        finally:
            if forced is not None:
                os.environ["SUPERINFER_MPK_RUNTIME"] = forced
    return report, judge(report, protocol, runtime="cpu", collectives=expected), broken


def dry_run_cut(protocol: Protocol, world: int = 8, *,
                log: Any = print, alpha: float = ALPHA_US) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Release-header entry point to the shared CPU rehearsal."""
    return dry_run(protocol, world=world, cut=release_cut(world, protocol), log=log, alpha=alpha)


# -- the commands --------------------------------------------------------------------------------------------------

def run(kind: str, argv: list[str] | None = None) -> int:
    tag = f"{kind.upper()}-W4A8"
    p = argparse.ArgumentParser(prog=f"python -m superinfer.mpk.adapters.mirage.single_card {kind}")
    p.add_argument("--fixture", type=Path, default=FIXTURE_DIR, help=f"fixture checkpoint dir (default {FIXTURE_DIR})")
    p.add_argument("--dry-run", action="store_true", help="no device: plan checks and the protocol on the CPU")
    p.add_argument("--report", type=Path, help="also append the REPORT JSON to this file")
    a = p.parse_args(argv)
    base = DRY_PROTOCOL if a.dry_run else PROTOCOL
    print(f"{tag}: protocol {json.dumps(asdict(base))}{' (dry run: no device)' if a.dry_run else ''}", flush=True)
    refused = None
    try:
        _commit()  # Refuse unidentified source before writing a fixture or touching a device.
        if a.dry_run:
            report, reason, refused = dry_run(base, fixture_root=a.fixture)
        else:
            problem = device_problem(1, fixture_device_bytes())
            if problem:
                raise Refused(f"{problem}; nothing written or launched; nothing loaded or launched (--dry-run runs the CPU path)")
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
    print(f"{tag}: {'DRY-RUN ' if a.dry_run else ''}PASS {summary(report, include_layout=True)}")
    return 0


# -- the two-layout bench (the smoke's REPORT schema, extended with layout and collective fields) --------------------

def rank_loader(runtime: Any, plan: Any, rank: int, world: int) -> Any:
    """Stream only a rank's stored slices into its fused buffers, including packed code/scale bytes."""
    import torch

    from superinfer.mpk.builders.tp_shard import rank_tensor

    experts = plan.derived["n_routed_experts"][0]

    def take(name: str, dtype: str, shape: tuple[int, ...], data: memoryview) -> None:
        if name not in runtime.weights.entries and name not in runtime.weights.scale_of:
            return
        part = rank_tensor(name, dtype, shape, data, rank, world, experts)
        if part is None:
            raise Refused(f"rank {rank}: mapped tensor {name} has no slice")
        runtime.load_weight(name, dtype, tuple(part.shape), memoryview(part.view(torch.uint8).numpy()))

    return take


def bench_eight(model: Path, protocol: Protocol, *, alpha: float | None = ALPHA_US, world: int = 8) -> dict[str, Any]:
    """One host, `world` (8 or 4) MPI processes, one NVSHMEM PE and one sliced checkpoint per process."""
    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.builders import weights
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.tp_shard import tp_shards

    index = weights.open_checkpoint(model)
    cfg = diagnostic.config(index.config)
    plan = build_v41_graph(cfg, seq_len=protocol.prompt, max_new=protocol.out, drop_engram_layers=DROP_ENGRAM,
                           **diagnostic.plan_options(), **prefill_rows())
    shards = tp_shards(plan, world, config=cfg)  # check_tp_shards fixes every rank's allreduce count
    layers = [c.get("text_config", c)["num_hidden_layers"]
              for c in (index.config, json.loads(weights.FIXTURE_CONFIG.read_text()))]
    if layers[0] != layers[1] or plan.weights != "w4a8":
        raise Refused(f"{world}-card model must be the {layers[1]}-layer W4A8 release; it has {layers[0]} layers and "
                      f"{plan.weights} weights")
    counts = [len(s.allreduces) for s in shards]
    want = 2 * cfg.get("text_config", cfg)["num_hidden_layers"] + 1  # W4A8_DIAG_LAYERS cuts the plan, not the model
    if counts != [want] * world:
        raise Refused(f"device model collective counts {counts}; expected {want} collectives per rank/token")
    wire.require_engram_support(shards[0].plan)  # before an MPI launch or any weight upload
    wire.resolve(shards[0].plan)
    launcher = shutil.which("mpirun")
    if launcher is None:
        raise Refused(f"{world}-card device run needs mpirun and mpi4py")
    with tempfile.TemporaryDirectory(prefix="bench-w4a8-mpi-") as tmp:
        report_path = Path(tmp) / "report.jsonl"
        command = [launcher, "-n", str(world), sys.executable, "-m", "superinfer.mpk.adapters.mirage.single_card", "bench-rank", "--model", str(model.resolve()),
                   "--protocol-json", json.dumps(asdict(protocol)), "--alpha-us", str(alpha), "--report", str(report_path),
                   "--collectives", str(len(shards[0].allreduces))]
        if world != 8:
            command += ["--world", str(world)]
        if os.environ.get("W4A8_EIGHT_LOGS"):
            command[4:7] = ["-m", "scripts.bench_eight_w4a8", "worker"]
            report_path = Path(os.environ["W4A8_EIGHT_LOGS"]) / "mpi-report.jsonl"
            command[command.index("--report") + 1] = str(report_path)
        if os.environ.get("W4A8_EIGHT_LOGS"):
            with (Path(os.environ["W4A8_EIGHT_LOGS"]) / "mpi-launcher.txt").open("w") as log:
                done = subprocess.run(command, check=False, stdout=log, stderr=subprocess.STDOUT)
        else:
            done = subprocess.run(command, check=False)
        if done.returncode:
            raise Refused(f"{world}-rank MPI run exited {done.returncode}")
        return json.loads(report_path.read_text())


def bench_rank(argv: list[str]) -> int:
    """Internal MPI worker; rank 0 writes the existing report schema for the parent to print."""
    comm = None
    try:
        import torch
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        p = argparse.ArgumentParser()
        p.add_argument("--model", type=Path, required=True)
        p.add_argument("--protocol-json", required=True)
        p.add_argument("--alpha-us", type=lambda v: None if v == "None" else float(v), default=ALPHA_US,
                       help="'None': no allreduce latency measured at this world")
        p.add_argument("--report", type=Path, required=True)
        p.add_argument("--collectives", type=int, required=True, help="the shard's allreduces per token")
        p.add_argument("--world", type=int, choices=(4, 8), default=8)
        a = p.parse_args(argv)
        rank, world = comm.Get_rank(), comm.Get_size()
        if world != a.world or comm.Split_type(MPI.COMM_TYPE_SHARED).Get_size() != a.world:
            raise Refused(f"bench-rank needs exactly {a.world} MPI ranks on one host")
        if os.environ.get("W4A8_EIGHT_MODEL_ROOT"):
            a.model = Path(os.environ["W4A8_EIGHT_MODEL_ROOT"]) / f"rank-{rank}"
        protocol = Protocol(**json.loads(a.protocol_json))
        torch.cuda.set_device(rank)
        comm.Barrier()
        report = measure(a.model, protocol, runtime_name="mirage", world=world, rank=rank, barrier=comm.Barrier,
                         log=lambda message: print(f"rank {rank}: {message}", flush=True), alpha=a.alpha_us)
        reason = judge(report, protocol, runtime="mirage", collectives=a.collectives)
        if reason:
            raise Refused(f"rank {rank}: {reason}")
        reports = comm.gather(report, root=0)
        if rank == 0:
            if any(r["first_ids"] != report["first_ids"] for r in reports):
                if not diagnostic.local_allreduce():
                    raise Refused(f"first output ids differ across the {world} ranks")
                # each rank decodes from its own partial sums: their ids are expected to differ
                print(f"DIAG first ids per rank (local allreduce): {[r['first_ids'] for r in reports]}", flush=True)
            report["peak_hbm_bytes"] = max(r["peak_hbm_bytes"] for r in reports)
            report["torch_peak_bytes"] = max(r["torch_peak_bytes"] for r in reports)
            report["timing_rank"] = 0
            report["rank_metrics"] = [{k: r[k] for k in ("device", "ttft_ms", "itl_p50_ms", "itl_p95_ms",
                                                       "decode_tok_s", "e2e_tok_s", "peak_hbm_bytes")}
                                      for r in reports]
            a.report.write_text(json.dumps(report) + "\n")
        comm.Barrier()
        return 0
    except Exception as exc:  # all ranks must stop when one fails, including a compiler/native runtime error
        first = str(exc).splitlines()[0] if str(exc) else ""
        print(f"BENCH-W4A8: FAIL MPI worker {type(exc).__name__}: {first}", flush=True)
        if comm is not None:
            comm.Abort(1)
        return 1


def rank_device_weights(model: Path, rank: int, world: int, protocol: Protocol | None = None) -> tuple[int, dict]:
    """Rank `rank`'s weight bytes on its card (`device_weight_bytes`) and the stored bytes of each tensor it maps,
    from `model`'s headers alone: a checkpoint directory or a fetch() rank directory holding manifest.json, either way
    at the uncut shapes. Tensors it does not map (the host-resident Engram tables) stay off the card."""
    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes
    from superinfer.mpk.builders import weights
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.tp_shard import rank_parameters, tp_shards

    protocol = protocol or PROTOCOL
    index = weights.open_checkpoint(model)
    plan = build_v41_graph(index.config, seq_len=protocol.prompt, max_new=protocol.out, drop_engram_layers=DROP_ENGRAM)
    pmap = weights.map_parameters(index, plan)
    shard = tp_shards(plan, world, config=index.config)[rank]
    params = rank_parameters(pmap, plan, shard)
    return device_weight_bytes(shard.plan, params), dict(params.nbytes)


def copy_manifest(rank_dir: Path, rank: int, world: int, experts: int) -> dict[str, Any]:
    """The manifest of a `--copy` rank directory (bench_eight_w4a8.py fetch(no_copy=False)): its sparse shards keep
    the release header and offsets, so each held slice is read in place. Refused unless the fetch journal covers
    every byte of every slice, since an unfetched hole reads back as zeros."""
    from superinfer.engine._manifest import ranges
    from superinfer.mpk.builders.tp_shard import rank_slice
    from superinfer.mpk.builders.weights import _WIDTH, release_index

    allowed = release_index().tensors
    manifest: dict[str, Any] = {"rank": rank, "world": world, "headers": {}, "tensors": {}}
    journal = rank_dir / "completed.jsonl"
    done: dict[str, list[tuple[int, int]]] = {}
    for line in journal.read_text().splitlines() if journal.is_file() else ():
        name, lo, hi = json.loads(line)
        done.setdefault(name, []).append((lo, hi))
    for path in sorted(rank_dir.glob("*.safetensors")):
        with path.open("rb") as file:
            length = int.from_bytes(file.read(8), "little")
            header = json.loads(file.read(length))
        manifest["headers"][path.name] = str(path.resolve())
        covered = sorted(done.get(path.name, ()))
        starts = [lo for lo, _ in covered]
        for tensor, entry in header.items():
            canonical = tensor.removeprefix("model.")
            if tensor == "__metadata__" or canonical not in allowed or canonical.startswith("mtp."):
                continue
            cut = rank_slice(tensor, entry["shape"], rank, world, experts)
            if cut is None:
                continue
            base = 8 + length + entry["data_offsets"][0]
            for lo, hi in ranges(entry["shape"], cut, _WIDTH[entry["dtype"]]):
                lo, hi = lo + base, hi + base
                while lo < hi:  # journal chunks are contiguous pieces of each interval
                    i = bisect.bisect_right(starts, lo) - 1
                    if i < 0 or covered[i][1] <= lo:
                        break
                    lo = covered[i][1]
                if lo < hi:
                    raise Refused(f"{path.name}: {tensor} byte {lo:,} was never fetched ({journal.name})")
            manifest["tensors"][tensor] = dict(entry, source=str(path.resolve()), data_start=8 + length,
                                               slice=[[c.start, c.stop] for c in cut])
    return manifest


def load_only(argv: list[str]) -> int:
    """One rank of the (8,8,8) cut, loaded alone from its manifest (or its `--copy` shards): no MPI, no NVSHMEM,
    no kernel launch.

    Reads every tensor of the rank's manifest with read_tensor, checks each against its slice size and the total
    against tp_shard.rank_bytes over the shard headers, and predicts the rank's HBM from the plan
    (`rank_device_weights`). --dry-run keeps one tensor in host memory at a time. Without it, the tensors the plan
    maps are copied as stored bytes onto CUDA device 0 and held there, and the card's HBM is measured; the Mirage
    runtime's fused buffers and FP8 row-scale expansion are not built (that needs all eight PEs), so measured HBM
    covers stored weights plus the CUDA context. With no CUDA device it refuses and measures nothing.
    Prints one `LOAD-ONLY:` verdict line."""
    try:
        from superinfer.engine._manifest import read_tensor
        from superinfer.mpk.builders.deepseek_v4_1 import H200_HBM_BYTES
        from superinfer.mpk.builders.tp_shard import rank_bytes, rank_slice
        from superinfer.mpk.builders.weights import _WIDTH, release_index

        p = BenchParser(prog="python -m superinfer.mpk.adapters.mirage.single_card load-only",
                        description="load one rank's manifest (scripts/bench_eight_w4a8.py --fetch-only)")
        p.add_argument("--model", type=Path, required=True, help="fetch() cache dir holding rank-R/manifest.json")
        p.add_argument("--rank", type=int, required=True)
        p.add_argument("--world", type=int, default=8, help="the cut of a --copy rank directory (a manifest names its own)")
        p.add_argument("--dry-run", action="store_true", help="host reads only; no device")
        a = p.parse_args(argv)
        rank_dir = a.model / f"rank-{a.rank}"
        path = rank_dir / "manifest.json"
        if path.is_file():
            manifest = json.loads(path.read_text())
        elif list(rank_dir.glob("*.safetensors")):
            config = json.loads((rank_dir / "config.json").read_text())
            manifest = copy_manifest(rank_dir, a.rank, a.world, config.get("text_config", config)["n_routed_experts"])
        else:
            raise Refused(f"no manifest or shards in {rank_dir}; run scripts/bench_eight_w4a8.py --fetch-only first")
        world = manifest["world"]
        if manifest["rank"] != a.rank or not 0 <= a.rank < world:
            raise Refused(f"{path} is rank {manifest['rank']} of {world}, not rank {a.rank}")
        hbm, mapped = rank_device_weights(rank_dir, a.rank, world)
        budget = HBM_FRACTION * H200_HBM_BYTES
        if hbm > budget:
            raise Refused(f"rank {a.rank}: predicted HBM {hbm / 2**30:.2f} GiB exceeds {HBM_FRACTION} x "
                          f"{H200_HBM_BYTES / 1e9:.0f} GB")
        torch = None
        if not a.dry_run:
            problem = device_problem(1, hbm)
            if problem:
                if "no CUDA device" in problem or "does not import" in problem:
                    print(f"LOAD-ONLY: REFUSED no CUDA device ({problem}); nothing loaded", flush=True)
                else:
                    print(f"LOAD-ONLY: REFUSED {problem}; nothing loaded", flush=True)
                return 0
            import torch

            torch.cuda.set_device(0)
            torch.cuda.reset_peak_memory_stats()
        config = json.loads((rank_dir / "config.json").read_text())
        experts = config.get("text_config", config)["n_routed_experts"]
        allowed = release_index().tensors
        table = []
        for header_path in manifest["headers"].values():
            raw = Path(header_path).read_bytes()
            header = json.loads(raw[8:8 + int.from_bytes(raw[:8], "little")])
            table += [(n.removeprefix("model."), e["dtype"], e["shape"]) for n, e in header.items()
                      if n != "__metadata__" and n.removeprefix("model.") in allowed]
        want = rank_bytes(table, a.rank, world, experts)
        began = time.perf_counter()
        total = placed = 0
        held = []
        for name, entry in manifest["tensors"].items():
            cut = rank_slice(name, entry["shape"], a.rank, world, experts)
            data = read_tensor(manifest, name)
            if cut is None or len(data) != _WIDTH[entry["dtype"]] * int(np.prod([s.stop - s.start for s in cut])):
                raise Refused(f"rank {a.rank}: {name} read {len(data)} B, not its slice")
            total += len(data)
            if torch is not None and name.removeprefix("model.") in mapped and data:
                held.append(torch.frombuffer(bytearray(data), dtype=torch.uint8).to("cuda:0"))
                placed += len(data)
        if torch is not None:
            torch.cuda.synchronize()
        seconds = time.perf_counter() - began
        if total != want:
            raise Refused(f"rank {a.rank}: read {total:,} B, rank_bytes over the headers says {want:,} B")
        head = f"rank {a.rank}: {len(manifest['tensors']):,} tensors, {total:,} B read in {seconds:.1f} s"
        tail = f"predicted HBM {hbm / 2**30:.2f} GiB ({hbm:,} B) of {HBM_FRACTION} x {H200_HBM_BYTES / 1e9:.0f} GB"
        if torch is None:
            print(f"LOAD-ONLY: DRY-RUN PASS {head}, {tail}", flush=True)
            return 0
        used = _hbm_used(torch, "cuda:0")
        peak = torch.cuda.max_memory_allocated(0)
        if used > budget:
            raise Refused(f"{head}: measured HBM {used / 2**30:.2f} GiB exceeds {HBM_FRACTION} x "
                          f"{H200_HBM_BYTES / 1e9:.0f} GB")
        print(f"LOAD-ONLY: PASS {head}, {placed:,} B stored weights on {torch.cuda.get_device_name(0)}, measured HBM "
              f"{used / 2**30:.2f} GiB (torch peak {peak / 2**30:.2f} GiB), {tail}", flush=True)
        return 0
    except Exception as exc:
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        print(f"LOAD-ONLY: FAIL {reason}", flush=True)
        return 1


class BenchParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise Refused(message)


def bench(argv: list[str], *, alpha: float | None = None, alpha_four: dict[str, Any] | None = None) -> int:
    """Run both layouts and emit exactly one smoke-compatible REPORT JSON line per attempted layout. `alpha` is the
    8-rank alpha; `alpha_four` {alpha_us, source, label} the measured 4-rank one (scripts/nvshmem-alpha.sh), else
    world 4's collective time is n/a."""
    try:
        p = BenchParser(description="W4A8 base bench: single-card fixture and eight-card (8,8,8) release shard")
        p.add_argument("--fixture", type=Path, default=FIXTURE_DIR)
        p.add_argument("--model", type=Path, help="full release checkpoint for the eight- or four-card device run")
        p.add_argument("--layout", choices=("all", "single", "eight", "four", "1", "8", "4"), default="all")
        p.add_argument("--dry-run", action="store_true", help="CPU synthetic timing; no GPU or full fixture write")
        p.add_argument("--report", type=Path, help="append the same REPORT JSON lines to this file")
        for name in ("prompt", "out", "warmup", "reps"):
            p.add_argument(f"--{name}", type=int)
        a = p.parse_args(argv)
        base = DRY_PROTOCOL if a.dry_run else PROTOCOL
        protocol = replace(base, **{k: getattr(a, k) for k in ("prompt", "out", "warmup", "reps")
                                    if getattr(a, k) is not None})
        protocol = replace(protocol, first_ids=min(protocol.first_ids, protocol.out))
        if protocol.prompt < 1 or protocol.out < 2 or protocol.warmup < 0 or protocol.reps < 1:
            raise Refused("need prompt >= 1, out >= 2, warmup >= 0 and reps >= 1")
        alpha = ALPHA_US if alpha is None else alpha
        if not np.isfinite(alpha) or alpha <= 0:
            raise Refused(f"invalid measured alpha {alpha}")
        worlds = ((1, 8) if a.layout == "all" else (1,) if a.layout in ("single", "1") else
                  (4,) if a.layout in ("four", "4") else (8,))
        refusals = []
        failures = []
        for world in worlds:
            # each world its own alpha, never inherited; world 1 has no collectives
            at = (alpha_four["alpha_us"] if alpha_four else None) if world == 4 else alpha
            four = world == 4 and alpha_four is not None
            report = {"protocol": asdict(protocol), "engine": ENGINE, "runtime": "cpu" if a.dry_run else "mirage",
                      "dtype": "bf16", "weights": "w4a8", "layout": [world] * 3, "cards": world,
                      "dry_run": a.dry_run, "commit": _commit(), "ttft_ms": None, "itl_p50_ms": None,
                      "itl_p95_ms": None, "decode_tok_s": None, "e2e_tok_s": None, "peak_hbm_bytes": None,
                      "collective_count": None, "collective_ms": None}
            try:
                log = print if a.layout in ("1", "8", "4") else lambda message: print(f"[{world} card(s)] {message}")
                cut = target_plan(world, protocol, fixture_root=a.fixture, log=log, alpha=at)
                report.update(cut["target"])
                report.update(collective_ms=None if at is None else round(cut["target"]["collective_count"] * at / 1000, 8),
                              collective_alpha_us=at,
                              collective_time_source=(f"{alpha_four['label']} per token" if four else
                                                      "NCCL alpha estimate per token") + "; not measured Mirage time",
                              collective_alpha_source=alpha_four["source"] if four else
                              "docs/reports/alpha-measured-8xh200.md",
                              peak_hbm_scope="max per card")
                if a.dry_run:
                    measured, dry_reason, refusal = dry_run(protocol, world=world,
                        cut=release_cut(world, protocol) if a.layout in ("8", "4") else cut, log=log, alpha=at)
                    if dry_reason:
                        raise Refused(dry_reason)
                    if refusal and a.layout in ("1", "8", "4"):
                        refusals.append(refusal)
                elif world == 1:
                    problem = device_problem(1, fixture_device_bytes())
                    if problem:
                        raise Refused(f"{problem}; nothing written or launched; nothing loaded or launched")
                    if report["target_device_refusal"]:
                        raise Refused(report["target_device_refusal"])
                    measured = measure(ensure_fixture(a.fixture), protocol, runtime_name="mirage", alpha=alpha)
                else:
                    if a.model is None:
                        raise Refused(f"{world}-card device run needs --model RELEASE_DIR; nothing loaded or launched")
                    problem = device_problem(world, report["target_mapped_weight_bytes_per_card"])
                    if problem:
                        raise Refused(f"{problem}; nothing written or launched; nothing loaded or launched")
                    measured = bench_eight(a.model, protocol, alpha=at, world=world)
                report.update(measured)
                reason = judge(report, protocol, runtime="cpu" if a.dry_run else "mirage",
                               collectives=7 if a.dry_run and a.layout in ("8", "4") else report["collective_count"])
                if reason:
                    raise Refused(reason)
                report["status"] = "dry-run" if a.dry_run else "pass"
                report["measurement_scope"] = "tiny CPU synthetic" if a.dry_run else "device"
            except Exception as exc:
                first = str(exc).splitlines()[0] if str(exc) else ""
                reason = f"layout ({world},{world},{world}): {type(exc).__name__}: {first}"
                report.update(status="fail", reason=reason)
                failures.append(reason)
            line = json.dumps(report, allow_nan=False)
            print(f"REPORT {line}", flush=True)
            if a.report:
                with a.report.open("a") as f:
                    f.write(line + "\n")
        if failures:
            raise Refused("; ".join(failures))
        # summary() describes one layout only, so name that layout or the line over-claims
        last = worlds[-1]
        if refusals:
            print("BENCH-W4A8: REFUSED " + "; ".join(refusals))
            return 0
        print(f"BENCH-W4A8: {'DRY-RUN ' if a.dry_run else ''}PASS {summary(report)} "
              f"[layout {(last, last, last)}]; layouts " + ", ".join(str((w, w, w)) for w in worlds),
              flush=True)
        return 0
    except Exception as exc:
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        print(f"BENCH-W4A8: FAIL {reason}", flush=True)
        return 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "bench-rank":
        return bench_rank(argv[1:])
    if argv and argv[0] == "bench":
        return bench(argv[1:])
    if argv and argv[0] == "load-only":
        return load_only(argv[1:])
    if not argv or argv[0] != "smoke":
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    return run(argv[0], argv[1:])


if __name__ == "__main__":
    sys.exit(main())
