"""The single-card W4A8 run: the G6 protocol measured on the G3 fixture (docs/checklist-w4a8-mpk.md G5, G6).

    python -m superinfer.mpk.adapters.mirage.single_card smoke [--fixture DIR] [--dry-run]   # scripts/smoke-w4a8.sh
    python -m superinfer.mpk.adapters.mirage.single_card bench [--fixture DIR] [--dry-run]   # scripts/bench-w4a8.sh
        [--prompt N --out N --warmup N --reps N]

`smoke` runs PROTOCOL as fixed, nothing overridable: one request, batch 1, a 2048-token prompt, 256 tokens out,
greedy, 100 warmup requests, then 3 measured ones. It prints one REPORT line (JSON) with TTFT, ITL p50/p95,
tok/s, peak HBM, the first 32 output ids, `engine`, `runtime` and the plan's dtypes, and then one verdict line:
`SMOKE-W4A8: PASS ...` or `SMOKE-W4A8: FAIL <the reason>`. `bench` is the same measurement on the same fixture,
with the lengths and counts overridable, for sweeps once the smoke is green. Its verdict line is `BENCH-W4A8: ...`.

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

Each REPORT row names its `mode`. `report_metrics` also accepts spec_fixed/spec_confidence verification records
for reporting only; the executable bench still runs base. Accepted/verified/rejected counts refer to drafts,
excluding the correction/bonus token. Confidence buckets use raw scores and only drafts sent for verification.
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


def measure(model: Path, protocol: Protocol, *, runtime_name: str, log: Any = print) -> dict[str, Any]:
    """Load `model` on `runtime_name` ("mirage" or "cpu"), run `protocol`, return the report."""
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
                           weights=map_parameters(index, plan), config=cfg)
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
    return {
        "protocol": asdict(protocol), "engine": ENGINE, "runtime": runtime.metrics()["runtime"],
        "dtype": plan.dtype, "weights": plan.weights, "model": str(model), "fixture": cfg.get("fixture"),
        "device": torch.cuda.get_device_name(runtime.device) if device else "cpu", "commit": _commit(),
        **report_metrics(reps, protocol),
        "peak_hbm_bytes": max(peaks) if peaks else None,
        "torch_peak_bytes": runtime.peak_hbm_bytes() if device else None,
        "first_ids": outputs[0][:protocol.first_ids] if outputs else [],
        "out_lengths": [len(o) for o in outputs],
        "deterministic": not drift, "drift": drift[:8],
        "out_of_vocab": sorted({t for o in outputs for t in o if not 0 <= t < vocab})[:8],
        "load_s": round(load_s, 1), "warmup_s": round(warmup_s, 1),
    }


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds * 1e3, 3)


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                              cwd=Path(__file__).resolve().parent).stdout.strip() or None
    except OSError:
        return None


def judge(report: dict[str, Any], protocol: Protocol, *, runtime: str) -> str | None:
    """None when the report is a complete, deterministic run of `protocol` on `runtime`; else the first reason."""
    if report["runtime"] != runtime:
        return f"runtime {report['runtime']}, expected {runtime}"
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
    return (f"{report['engine']}/{report['runtime']} {report['dtype']} activations, {report['weights']} weights, "
            f"in {p['prompt']} out {p['out']}: ttft {report['ttft_ms']} ms, itl p50 {report['itl_p50_ms']} / "
            f"p95 {report['itl_p95_ms']} ms, {report['decode_tok_s']} tok/s decode ({report['e2e_tok_s']} e2e), "
            f"peak HBM {'n/a' if hbm is None else f'{hbm / 1e9:.2f} GB'}, ids {report['first_ids'][:8]}")


# -- the device and the fixture ------------------------------------------------------------------------------------

def device_problem(need_bytes: int) -> str | None:
    """Why this process cannot run the single-card smoke on CUDA device 0, or None."""
    try:
        import torch
    except ImportError as exc:
        return f"torch does not import ({exc})"
    if not torch.cuda.is_available():
        return f"no CUDA device visible (torch {torch.__version__}, cuda {torch.version.cuda})"
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) != (9, 0):
        return f"device 0 is {name}, sm_{major}{minor}; the packed SM90 tasks need an SM90 card (H200)"
    total = torch.cuda.get_device_properties(0).total_memory
    if need_bytes > HBM_FRACTION * total:
        return (f"device 0 is {name} with {total / 1e9:.1f} GB; the fixture's {need_bytes / 1e9:.1f} GB of weights "
                f"exceed {HBM_FRACTION} of it")
    return None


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

def dry_run(protocol: Protocol, *, log: Any = print) -> tuple[dict[str, Any] | None, str | None]:
    """No device. The fixture plan checked on the CPU, then `protocol` on the CPU runtime (tiny W4A8 synthetic)."""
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
        return None, "the fixture plan does not map, refuses, or does not fit one H200"
    unwired = wire.unwired_kinds(plan)
    wire.resolve(plan)
    log(f"DRY wiring: {len(plan.ops)} ops resolve, unwired kinds {unwired or 'none'}")
    if unwired:
        return None, f"unwired op kinds: {', '.join(unwired)}"
    try:
        import importlib

        importlib.import_module("superinfer.mpk.adapters.mirage.runtime.persistent_kernel")
        native = None
    except Exception as exc:  # noqa: BLE001 - any import failure means: no native registration here
        native = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
    if native:
        log(f"DRY register: skipped, the native core does not import here ({native})")
    else:
        with tempfile.TemporaryDirectory(prefix="w4a8-dry-") as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(cfg))
            rc = wire.register_only(path, PROTOCOL.out, [0] * PROTOCOL.prompt, target_cc=90, num_sms=132,
                                    packed_release=True)
        if rc:
            return None, "the fixture plan does not register natively"
    with tempfile.TemporaryDirectory(prefix="w4a8-dry-") as tmp:
        model = weights.write_synthetic(Path(tmp) / "tiny", layers=4, experts=8, tiny=True, quant="packed")
        log(f"DRY protocol on the CPU runtime, tiny W4A8 synthetic: {asdict(protocol)}")
        os.environ.pop("SUPERINFER_MPK_RUNTIME", None)
        report = measure(model, protocol, runtime_name="cpu", log=lambda m: log(f"DRY {m}"))
    return report, judge(report, protocol, runtime="cpu")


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
    a = p.parse_args(argv)
    base = DRY_PROTOCOL if a.dry_run else PROTOCOL
    if kind == "bench":
        base = replace(base, **{k: getattr(a, k) for k in ("prompt", "out", "warmup", "reps")
                                if getattr(a, k) is not None})
        base = replace(base, first_ids=min(base.first_ids, base.out))
    print(f"{tag}: protocol {json.dumps(asdict(base))}{' (dry run: no device)' if a.dry_run else ''}", flush=True)
    try:
        if a.dry_run:
            report, reason = dry_run(base)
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
