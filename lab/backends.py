"""Where measurements come from.

- `FakeBackend` (`--dry-run`): synthetic, deterministic numbers from a small latency model, so the whole
  pipeline runs without a GPU. The numbers depend on the config, seed, grid point and the kernels the
  profile resolves, so a kernel override moves them and `lab/compare.py` has something to decide. Its clock
  is simulated device time from the config's cost assumptions, which makes the wall-clock abort testable.
- `KernelBackend` (`--backend cuda|cpu`): the case functions of `superinfer.bench.kernels` (M1/M2/M3/M7)
  on the config's grid, with the config's warmups and repetitions, and the peak allocated HBM per case.
- `ServeBackend` (`--backend serve --url URL`): the O7 fixed load of `superinfer.bench.serve`, one timed
  request per measurement, against an already running server; with a `draft_lengths` sweep, one running
  server per draft length (`--url K=URL` each).

Serve records with a draft axis also carry `acceptance_rate` (the terminal chunk's) and `tokens_identical`
(1.0 when the output ids equal the baseline draft length's for the same seed, prompt and repetition).
Every serve record keeps the generated ids in `detail.output_ids` (the fake's depend only on the prompt, so
two engines agree), which `lab.rules.mpk_verdict` compares across runs, and the stream's inter-event times in
`detail.intervals_ms` (superinfer/logs/run_log.py turns them into per-token step latencies).

`open` reports `driver`, the NVIDIA driver version of the measuring host (`fake` for the fake backend,
None without nvidia-smi). A serve run refuses a server whose `/server_info` engine is not the config's
`engine`; the kernel backend measures DeepInfer's kernels only and refuses any other `engine`.

Each `measure` returns one dict per candidate kernel the step times at that point (M7 times two).
`capabilities` is what the profile is built from: the platform row's (None) for the fake backend and for a
server, whose build capabilities `/server_info` does not report; the ones detected in this process for the
local GPU, as the engine detects them.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import statistics
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from lab.config import ARM_AXES, DRAFT_AXIS, STEP_TIMINGS, ConfigError, Experiment, ResolvedKernel

NULL_SERVING = {"ttft_ms": None, "itl_p50_ms": None, "itl_p95_ms": None, "accepted_tok_s": None}
# Fake speculation: acceptance falls with the draft length; each draft position costs a share of a step.
FAKE_ACCEPTANCE, FAKE_ACCEPTANCE_DECAY, FAKE_DRAFT_COST = 0.78, 0.02, 0.08


class Refused(RuntimeError):
    """The backend cannot run this config on this machine."""


class MeasurementError(RuntimeError):
    """One measurement failed; the runner records it and applies `abort.max_errors`."""


def _gemm_shapes(experiment: Experiment) -> dict[str, Any]:
    """name -> GemmShape for the config's checkpoint (M1 dense+expert, M7 low-M dense)."""
    from superinfer.bench import shapes as S

    cfg = _model_config(experiment)
    known = {s.name: s for s in (S.gemm_shapes(cfg) if experiment.step in ("m1", "precision") else S.low_m_shapes(cfg))}
    if missing := [name for name in experiment.sweep["shapes"] if name not in known]:
        raise ConfigError(f"{experiment.name}.sweep.shapes: {missing!r} not derived from the checkpoint; known {sorted(known)!r}")
    return known


def _model_config(experiment: Experiment) -> dict[str, Any]:
    from superinfer.bench import shapes as S

    if experiment.model_config is None:
        raise ConfigError(f"{experiment.name}.model.config: required for kernel steps (or pass --model DIR)")
    if not experiment.model_config.is_file():
        raise ConfigError(f"{experiment.model_config} not found; --model must be a checkpoint directory with config.json")
    return S.text_config(json.loads(experiment.model_config.read_text()))


def _percentiles(samples: list[float]) -> tuple[float, float]:
    from superinfer.bench.serve import percentile

    return percentile(samples, 50), percentile(samples, 95)


# ---- fake ---------------------------------------------------------------------------------------------

# Synthetic accuracy metrics per step: (metric, typical value, relative spread). Well inside the
# thresholds, so a dry run passes; tests inject faults to exercise FAIL and ABORT.
_FAKE_ACCURACY = {
    "m1": (("kernel_rms_rel_err", 2.0e-3, 0.3), ("rms_rel_err", 3.8e-2, 0.05), ("max_abs_err", 4.0e-2, 0.2)),
    "m2": (("max_abs_err", 3.0e-3, 0.3), ("fp8_kv_max_abs_err", 2.0e-2, 0.2), ("rms_rel_err", 1.0e-3, 0.3)),
    "m3": (("topk_overlap", 0.985, 0.005), ("topk_overlap_min_row", 0.97, 0.01), ("logit_rms_rel_err", 1.5e-2, 0.2)),
    "m7": (("rms_rel_err", 4.0e-3, 0.3), ("max_abs_err", 1.0e-3, 0.3)),
}
_M7_CANDIDATES = ("torch.matmul bf16 (cuBLASLt)", "deep_gemm.bf16_gemm_nt")
_STEP_CANDIDATE = {"m1": "deep_gemm.fp8_gemm_nt", "m2": "attention_backend.decode_mla_mqa_sparse",
                   "m3": "deep_gemm.fp8_fp4_mqa_logits (non-MX)"}
HBM_BYTES_PER_GPU = 141 * 10**9
FP8_TFLOPS, BF16_TFLOPS, HBM_TBPS = 1979e12 / 2, 989e12, 4.8e12  # H200 dense peaks; the fake runs at a fraction


def _unit(*parts: Any) -> random.Random:
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


@dataclass
class FakeBackend:
    name: str = "fake"
    synthetic: bool = True
    # Fault injection for tests: measurement indices that produce NaN, report HBM, or raise.
    nan_at: frozenset[int] = frozenset()
    hbm_bytes_at: dict[int, int] = field(default_factory=dict)
    error_at: frozenset[int] = frozenset()
    scale_metric: dict[str, float] = field(default_factory=dict)  # multiply a metric, e.g. to force a FAIL
    _elapsed_s: float = 0.0
    _shapes: dict[str, Any] = field(default_factory=dict)

    def capabilities(self, experiment: Experiment) -> frozenset[str] | None:
        return None  # deterministic: the platform row, whatever this machine has built

    def open(self, experiment: Experiment) -> dict[str, Any]:
        self._elapsed_s += experiment.cost.setup_minutes * 60
        if experiment.step in ("m1", "m7", "precision"):
            self._shapes = _gemm_shapes(experiment)
        elif experiment.kind == "kernel":
            _model_config(experiment)
        return {"arch": experiment.platform, "device": "fake", "driver": "fake"}

    def clock(self) -> float:
        return self._elapsed_s

    def close(self) -> None:
        pass

    def _kernel_factor(self, experiment: Experiment, kernels: dict[str, ResolvedKernel]) -> float:
        """Roles under test that resolve to a fallback run at 1.0; a probed kernel at 0.55-0.65."""
        factor = 1.0
        for role in experiment.roles_under_test:
            k = kernels[role]
            factor *= 1.0 if k.fallback else 0.55 + 0.1 * _unit(k.kernel).random()
        return factor

    def _base_latency_ms(self, experiment: Experiment, point: dict[str, Any], candidate: str) -> float:
        step, b = experiment.step, point.get("batch", 1)
        if step in ("m1", "m7"):
            shape = self._shapes[point["shape"]]
            n, k = shape.n.value, shape.k.value
            fp8 = step == "m1"
            flops = 2 * b * n * k / ((FP8_TFLOPS if fp8 else BF16_TFLOPS) * 0.6)
            bytes_ = (n * k * (1 if fp8 else 2) + b * (n + k) * 2) / (HBM_TBPS * 0.7)
            split = 0.8 if candidate == "deep_gemm.bf16_gemm_nt" and b <= 4 else 1.0
            return 0.006 + max(flops, bytes_) * 1e3 * split
        if step == "m2":  # 64 heads x 512 dim over the top-k selected tokens of an FP8 KV page set
            topk = min(1024, point["context"])
            return 0.02 + b * 64 * 512 * topk * 4 / (BF16_TFLOPS * 0.05) * 1e3 + b * point["context"] * 528 / HBM_TBPS * 1e3
        if step == "m3":
            return 0.01 + b * 64 * 128 * point["context"] * 2 / (FP8_TFLOPS * 0.3) * 1e3
        raise AssertionError(step)

    def _peak_hbm_bytes(self, experiment: Experiment, point: dict[str, Any]) -> int:
        """1 GiB of context plus the step's live tensors (M2: bf16 KV, FP8 records and two fp32 copies)."""
        b = point["batch"]
        if experiment.step in ("m1", "m7"):
            shape = self._shapes[point["shape"]]
            live = (b * shape.k.value + shape.n.value * shape.k.value + b * shape.n.value) * 4
        else:
            live = b * point["context"] * (5120 if experiment.step == "m2" else 128 * 2 * 3)
        return 2**30 + live

    def measure(self, experiment: Experiment, index: int, seed: int, point_index: int, point: dict[str, Any],
                repetition: int | None, kernels: dict[str, ResolvedKernel]) -> list[dict[str, Any]]:
        if index in self.error_at:
            raise MeasurementError(f"injected failure at measurement {index}")
        names = {role: k.kernel for role, k in kernels.items()}
        factor = self._kernel_factor(experiment, kernels)
        if experiment.kind == "serve":
            return [self._serve(experiment, index, seed, point, repetition, names, factor)]
        if experiment.arms:
            return [self._ablation(experiment, index, seed, point)]
        candidates = _M7_CANDIDATES if experiment.step == "m7" else (_STEP_CANDIDATE[experiment.step],)
        iterations = experiment.warmups + experiment.repetitions
        self._elapsed_s += experiment.cost.seconds_per_point + STEP_TIMINGS[experiment.step] * iterations * experiment.cost.seconds_per_iteration
        out = []
        for candidate in candidates:
            rng = _unit(experiment.name, seed, point, candidate, names)
            base = self._base_latency_ms(experiment, point, candidate) * factor
            samples = [base * (1 + 0.03 * abs(rng.gauss(0, 1))) for _ in range(experiment.repetitions)]
            p50, p95 = _percentiles(samples)
            metrics = {m: v * (1 + spread * rng.uniform(-1, 1)) * self.scale_metric.get(m, 1.0)
                       for m, v, spread in _FAKE_ACCURACY[experiment.step]}
            metrics |= {"cand_ms": p50, "ref_ms": p50 * (1.6 + 0.2 * rng.random())}
            nan = index in self.nan_at
            if nan:
                metrics = {m: math.nan for m in metrics}
            hbm = self.hbm_bytes_at.get(index, self._peak_hbm_bytes(experiment, point))
            out.append({**NULL_SERVING, "candidate": candidate, "latency_p50_ms": math.nan if nan else p50,
                        "latency_p95_ms": math.nan if nan else p95, "peak_hbm_bytes": hbm, "metrics": metrics,
                        "finite": not nan, "has_nan": nan, "detail": {"samples": len(samples)}})
        return out

    def _ablation(self, experiment: Experiment, index: int, seed: int, point: dict[str, Any]) -> dict[str, Any]:
        """Synthetic protocol plumbing only: no quantization, fused kernels, or source tensors execute."""
        from lab.ablation import recipe_ids

        recipes = recipe_ids(experiment, seed, point)
        rng = _unit(recipes["inputs_recipe_sha256"])
        arm = point["arm"]
        if experiment.step == "precision":
            shape = self._shapes[point["shape"]]
            base = 0.006 + shape.n.value * shape.k.value / HBM_TBPS * 1e3
            speed = {"fp8": 1.0, "w4a16": 0.86, "w4a8": 0.78}[arm]
            error = {"fp8": 0.04, "w4a16": 0.09, "w4a8": 0.11}[arm]
            metric = "source_rms_rel_err"
        else:
            base = 0.006 + point["batch"] * point["hidden"] * 8 / HBM_TBPS * 1e3
            speed, error, metric = (1.0 if arm == "off" else 0.7), 0.003, "rms_rel_err"
        samples = [base * speed * (1 + 0.03 * abs(rng.gauss(0, 1))) for _ in range(experiment.repetitions)]
        p50, p95 = _percentiles(samples)
        metrics = {metric: error * (1 + 0.05 * rng.random()) * self.scale_metric.get(metric, 1.0)}
        nan = index in self.nan_at
        self._elapsed_s += (experiment.cost.seconds_per_point + STEP_TIMINGS[experiment.step]
                            * (experiment.warmups + experiment.repetitions) * experiment.cost.seconds_per_iteration)
        return {**NULL_SERVING, **recipes, "candidate": arm, "arm": arm,
                "latency_p50_ms": math.nan if nan else p50, "latency_p95_ms": math.nan if nan else p95,
                "metrics": {metric: math.nan} if nan else metrics,
                "peak_hbm_bytes": self.hbm_bytes_at.get(index, 2**30), "finite": not nan, "has_nan": nan,
                "detail": {"samples": len(samples), "protocol": experiment.step,
                           "scope": "synthetic preregistration; recipe IDs, no tensors generated"}}

    def _serve(self, experiment: Experiment, index: int, seed: int, point: dict[str, Any], repetition: int | None,
               names: dict[str, str], factor: float) -> dict[str, Any]:
        rng = _unit(experiment.name, seed, point, repetition, names)
        draft = point.get("draft", 0)
        acceptance = FAKE_ACCEPTANCE - FAKE_ACCEPTANCE_DECAY * draft + 0.01 * rng.random() if draft else None
        speedup = (1 + acceptance * draft) / (1 + FAKE_DRAFT_COST * draft) if draft else 1.0
        itl = 18.0 * factor / speedup * (1 + 0.02 * rng.random())
        intervals = [itl * (1 + 0.15 * abs(rng.gauss(0, 1))) for _ in range(point["output_len"] - 1)]
        ttft = 25.0 + point["input_len"] * 0.045 * factor * (1 + 0.03 * rng.random())
        span_s = sum(intervals) / 1e3
        self._elapsed_s += (ttft / 1e3 + span_s) * (1 + (experiment.warmups if repetition == 0 else 0))
        p50, p95 = _percentiles(intervals)
        nan = index in self.nan_at
        tok_s = (point["output_len"] - 1) / span_s
        prompt_seed = _prompt_seed(seed, point, repetition)
        ids = _unit("output_ids", prompt_seed)
        metrics: dict[str, Any] = {"output_tokens": point["output_len"]}
        if experiment.baseline_draft is not None:
            metrics |= _speculation_metrics(experiment, draft, acceptance, identical=True)
        metrics = {m: v * self.scale_metric.get(m, 1.0) if v is not None else None for m, v in metrics.items()}
        return {"candidate": "server", "ttft_ms": math.nan if nan else ttft, "itl_p50_ms": p50, "itl_p95_ms": p95,
                "accepted_tok_s": tok_s, "latency_p50_ms": None, "latency_p95_ms": None,
                "peak_hbm_bytes": self.hbm_bytes_at.get(index, int(84.65e9)),
                "metrics": metrics, "finite": not nan, "has_nan": nan,
                "detail": {"prompt_seed": prompt_seed,
                           "output_ids": [ids.randrange(1000, 100_000) for _ in range(point["output_len"])]}}


def _speculation_metrics(experiment: Experiment, draft: int, acceptance: float | None, identical: bool | None) -> dict[str, Any]:
    """`acceptance_rate` (None when nothing was drafted) and, off the baseline, `tokens_identical`."""
    baseline = draft == experiment.baseline_draft
    return {"acceptance_rate": acceptance,
            "tokens_identical": None if baseline or identical is None else float(identical)}


# ---- real kernels -------------------------------------------------------------------------------------


def _prompt_seed(seed: int, point: dict[str, Any], repetition: int | None, warm: int = 0) -> int:
    return seed * 1_000_003 + point["input_len"] * 7 + point["output_len"] * 13 + (repetition or 0) + 100_000 * warm


@dataclass
class KernelBackend:
    """`superinfer.bench.kernels` cases on the config grid. Torch and the native packages load in `open`."""

    device: str = "cuda"
    allow_arch: bool = False
    name: str = "cuda"
    synthetic: bool = False
    _ctx_type: Any = None
    _torch: Any = None
    _arch: str = ""
    _cfg: dict[str, Any] = field(default_factory=dict)
    _shapes: dict[str, Any] = field(default_factory=dict)
    _attention: Any = None

    def __post_init__(self) -> None:
        self.name = self.device

    def capabilities(self, experiment: Experiment) -> frozenset[str] | None:
        self._require_native_protocol(experiment)
        from deepinfer.platform import detect_capabilities, platform_facts

        return detect_capabilities(platform_facts(experiment.platform)) if self.device == "cuda" else None

    def open(self, experiment: Experiment) -> dict[str, Any]:
        self._require_native_protocol(experiment)
        if experiment.kind != "kernel":
            raise Refused(f"{experiment.name} is a serve experiment; use --backend serve --url URL")
        if experiment.engine != "deepinfer":
            raise Refused(f"engine {experiment.engine}: no kernel backend measures it here; the cases time DeepInfer's "
                          "kernels, and MPK has no device backend (superinfer/engine/mpk.py _create_backend raises) "
                          "nor a wired Mirage GEMM task; only --dry-run runs this config")
        if experiment.kernel_overrides:
            raise Refused("kernel_overrides select an engine kernel; the kernel step times its fixed candidate, so an "
                          "override cannot be honored here (fake backend only until per-shape selection is wired)")
        from superinfer.bench import kernels as K

        self._cfg = _model_config(experiment)
        if experiment.step in ("m1", "m7"):
            self._shapes = _gemm_shapes(experiment)
        import torch

        capability = tuple(torch.cuda.get_device_capability()) if self.device == "cuda" and torch.cuda.is_available() else None
        try:
            self._arch = K.check_arch(self.device, capability, self.allow_arch)
        except K.Refused as exc:
            raise Refused(str(exc)) from exc
        self._torch = torch
        self._ctx_type = _timed_ctx_type(K)
        if experiment.step == "m2":
            self._attention = K._sm90_attention_backend(self._ctx_type(torch=torch, device=self.device, arch=self._arch, seed=0, iters=1))
        return {"arch": self._arch, "device": self.device, "torch": torch.__version__, "driver": _nvidia_driver(),
                "gpu": torch.cuda.get_device_name() if self.device == "cuda" else None}

    @staticmethod
    def _require_native_protocol(experiment: Experiment) -> None:
        if experiment.step in ARM_AXES:
            raise Refused(f"{experiment.name}: {experiment.step} is a pre-registered protocol without a native "
                          "measurement backend; use --dry-run for synthetic validation")

    def clock(self) -> float:
        return time.monotonic()

    def close(self) -> None:
        pass

    def measure(self, experiment: Experiment, index: int, seed: int, point_index: int, point: dict[str, Any],
                repetition: int | None, kernels: dict[str, ResolvedKernel]) -> list[dict[str, Any]]:
        from superinfer.bench import kernels as K
        from superinfer.bench import shapes as S

        torch = self._torch
        ctx = self._ctx_type(torch=torch, device=self.device, arch=self._arch, seed=seed,
                             iters=experiment.repetitions, warmups=experiment.warmups)
        outer, inner = (experiment.sweep[a] for a in experiment.axes)
        i, j = outer.index(point[{"shapes": "shape", "context_lengths": "context"}[experiment.axes[0]]]), inner.index(point["batch"])
        salt = 100 * i + 10 * j  # the salt scheme of superinfer.bench.kernels, over the config's axes
        init_std = float(self._cfg.get("initializer_range", 0.02))
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        step = experiment.step
        try:
            if step == "m1":
                cases = [K._m1_case(ctx, self._shapes[point["shape"]], point["batch"], init_std, salt)]
            elif step == "m7":
                cases = list(K._m7_cases(ctx, self._shapes[point["shape"]], point["batch"], init_std, salt))
            elif step == "m2":
                att = S.attention_shape(self._cfg)
                cases = [K._m2_case(ctx, att, point["batch"], point["context"], salt, self._attention)]
            else:
                cases = [K._m3_case(ctx, S.indexer_shape(self._cfg), point["batch"], point["context"], salt)]
        except torch.cuda.OutOfMemoryError as exc:
            raise MeasurementError(f"CUDA out of memory: {exc}") from exc
        peak = torch.cuda.max_memory_allocated() if self.device == "cuda" else None
        # The candidate's samples: the last timed loop before each case was produced.
        candidate_samples = ctx.samples[-len(cases):] if step == "m7" else [ctx.samples[-1]]
        out = []
        for case, samples in zip(cases, candidate_samples, strict=True):
            p50, p95 = _percentiles(samples)
            metrics = {k: v for k, v in case.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            detail = {k: v for k, v in case.items() if k not in metrics and k not in ("finite", "has_nan", "candidate")}
            out.append({**NULL_SERVING, "candidate": case["candidate"], "latency_p50_ms": p50, "latency_p95_ms": p95,
                        "peak_hbm_bytes": peak, "metrics": metrics, "finite": bool(case["finite"]),
                        "has_nan": bool(case["has_nan"]), "detail": detail})
        return out


def _timed_ctx_type(K: Any) -> type:
    """`superinfer.bench.kernels.Ctx` with the config's warmup count and every timed sample kept."""

    @dataclass(slots=True)
    class TimedCtx(K.Ctx):
        warmups: int = 1
        samples: list[list[float]] = field(default_factory=list)

        def time_ms(self, fn: Any) -> tuple[Any, float]:
            result = None
            for _ in range(max(1, self.warmups)):
                result = fn()
            samples = []
            for _ in range(self.iters):
                self.sync()
                start = time.perf_counter()
                result = fn()
                self.sync()
                samples.append((time.perf_counter() - start) * 1e3)
            self.samples.append(samples)
            return result, statistics.median(samples)

    return TimedCtx


# ---- real serving -------------------------------------------------------------------------------------


def _nvidia_smi_peak_bytes() -> int | None:
    """The largest per-GPU `memory.used` now, or None without nvidia-smi."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    used = [int(line) for line in out.split() if line.strip().isdigit()]
    return max(used) * 2**20 if used else None


def _nvidia_driver() -> str | None:
    """The NVIDIA driver version of this host, or None without nvidia-smi."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    versions = sorted({line.strip() for line in out.splitlines() if line.strip()})
    return ",".join(versions) or None


@dataclass
class ServeBackend:
    url: str | Mapping[int, str]  # one server, or draft length -> the server started for it
    timeout_s: float = 600.0
    # An httpx.Client (or draft length -> client) to use instead of opening one (tests pass the app's TestClient).
    client: Any = None
    name: str = "serve"
    synthetic: bool = False
    _clients: dict[int | None, Any] = field(default_factory=dict)
    _models: dict[int | None, str] = field(default_factory=dict)
    _baseline_ids: dict[str, list[int]] = field(default_factory=dict)

    def capabilities(self, experiment: Experiment) -> frozenset[str] | None:
        return None  # the server's build capabilities are not on /server_info

    def open(self, experiment: Experiment) -> dict[str, Any]:
        if experiment.kind != "serve":
            raise Refused(f"{experiment.name} is a kernel experiment; use --backend cuda")
        if experiment.kernel_overrides:
            raise Refused("kernel_overrides cannot be applied to an already running server")
        import httpx

        from superinfer.bench import serve as B

        drafts = experiment.sweep.get(DRAFT_AXIS)
        if drafts is None:
            if not isinstance(self.url, str):
                raise Refused(f"{experiment.name} has no {DRAFT_AXIS} sweep; give one --url, not one per draft length")
            urls: dict[int | None, str] = {None: self.url}
        else:
            if isinstance(self.url, str) or set(self.url) != set(drafts):
                raise Refused(f"{experiment.name} sweeps {DRAFT_AXIS} {list(drafts)}: give one --url K=URL per draft "
                              f"length, each server started with {experiment.server_env(drafts[0])!r} for K={drafts[0]} "
                              f"(launch.per_draft_env for the others)")
            urls = dict(self.url)
        given = self.client if isinstance(self.client, Mapping) else dict.fromkeys(urls, self.client)
        servers = {}
        for draft, url in urls.items():
            self._clients[draft] = given.get(draft) or httpx.Client(base_url=url, timeout=self.timeout_s)
            try:
                facts = B.server_facts(self._clients[draft])
            except httpx.HTTPError as exc:
                raise Refused(f"{url}/server_info: {exc!r}") from exc
            if facts.get("engine") != experiment.engine:
                raise Refused(f"{url}/server_info reports engine {facts.get('engine')!r}; {experiment.name} measures "
                              f"engine {experiment.engine!r}")
            self._models[draft] = facts.get("model_id", "")
            servers[draft] = {"url": url, "server_info": facts, "env": experiment.server_env(draft)}
        if drafts is None:
            return {"arch": experiment.platform, "device": "server", "server_info": servers[None]["server_info"], "url": self.url,
                    "driver": _nvidia_driver()}
        return {"arch": experiment.platform, "device": "server", "servers": servers, "driver": _nvidia_driver()}

    def clock(self) -> float:
        return time.monotonic()

    def close(self) -> None:
        given = self.client if isinstance(self.client, Mapping) else {}
        for draft, client in self._clients.items():
            if client is not self.client and client is not given.get(draft):
                client.close()

    def measure(self, experiment: Experiment, index: int, seed: int, point_index: int, point: dict[str, Any],
                repetition: int | None, kernels: dict[str, ResolvedKernel]) -> list[dict[str, Any]]:
        import httpx

        from superinfer.bench import serve as B

        inp, outp = point["input_len"], point["output_len"]
        draft = point.get("draft")
        client, model, body = self._clients[draft], self._models[draft], experiment.request_extra(draft)
        try:
            if repetition == 0:
                for w in range(experiment.warmups):
                    B.one_run(client, "generate", B.prompt_ids(inp, _prompt_seed(seed, point, None, w + 1)), outp, model, extra=body)
            prompt_seed = _prompt_seed(seed, point, repetition)
            m, facts = B.one_run(client, "generate", B.prompt_ids(inp, prompt_seed), outp, model, extra=body)
        except (B.BenchError, httpx.HTTPError) as exc:
            raise MeasurementError(str(exc)) from exc
        finite = all(math.isfinite(v) for v in (m.ttft_ms, m.p50_ms, m.p95_ms, m.tok_s))
        metrics: dict[str, Any] = {"output_tokens": m.output_tokens}
        output_ids = facts.pop("output_ids")
        if draft is not None:
            key = json.dumps([seed, inp, outp, repetition])  # the same prompt under every draft length
            if draft == experiment.baseline_draft:
                self._baseline_ids[key] = output_ids
            reference = self._baseline_ids.get(key)
            metrics |= _speculation_metrics(experiment, draft, (facts["speculation"] or {}).get("acceptance_rate"),
                                            None if reference is None else output_ids == reference)
        detail = facts | {"prompt_seed": prompt_seed, "output_ids": output_ids, "intervals_ms": list(m.intervals_ms),
                          "output_sha256": hashlib.sha256(json.dumps(output_ids).encode()).hexdigest()}
        return [{"candidate": "server", "ttft_ms": m.ttft_ms, "itl_p50_ms": m.p50_ms, "itl_p95_ms": m.p95_ms,
                 "accepted_tok_s": m.tok_s, "latency_p50_ms": None, "latency_p95_ms": None,
                 "peak_hbm_bytes": _nvidia_smi_peak_bytes(), "metrics": metrics,
                 "finite": finite, "has_nan": not finite, "detail": detail}]


# Extras an OpenAI-compatible server may reject. vLLM and SGLang take `ignore_eos`; vLLM returns `token_id:<n>`
# in logprobs.tokens with `return_tokens_as_token_ids`. `logprobs: 0` (standard) is always sent: one logprobs
# entry per generated token is how arrivals are counted when a token decodes to no text.
_REF_EXTRAS = ({"return_tokens_as_token_ids": True}, {"ignore_eos": True})
_REF_BODY = {"temperature": 0.0, "logprobs": 0}


@dataclass
class RefBackend:
    """An external OpenAI-compatible server (vLLM, SGLang) as the reference row: /v1/completions only.

    No /server_info is read. `open` sends a 1-token probe with every extra of `_REF_EXTRAS` and, per HTTP 400,
    drops the extra the error names (else the first); `facts["ref_extras"]` records what held. Without
    `return_tokens_as_token_ids` the token ids are unknown (`detail.output_ids` None); without `ignore_eos` a run
    that stops early is an error, as in superinfer.bench serve. `facts["server_version"]` is /version's
    `version`, else the first /v1/models card's `version`, else "unknown".
    """

    url: str
    timeout_s: float = 600.0
    client: Any = None
    name: str = "ref"
    engine: str = "ref"  # what the summary reports instead of the config's engine
    synthetic: bool = False
    _client: Any = None
    _model: str = ""
    _extras: dict[str, Any] = field(default_factory=dict)

    def capabilities(self, experiment: Experiment) -> frozenset[str] | None:
        return None

    def open(self, experiment: Experiment) -> dict[str, Any]:
        if experiment.kind != "serve" or DRAFT_AXIS in experiment.sweep:
            raise Refused(f"{experiment.name}: the ref backend measures a serve config without a {DRAFT_AXIS} sweep")
        import httpx

        self._client = self.client or httpx.Client(base_url=self.url, timeout=self.timeout_s)
        try:
            models = self._client.get("/v1/models")
            models.raise_for_status()
            cards = models.json().get("data") or []
        except (httpx.HTTPError, ValueError) as exc:
            raise Refused(f"{self.url}/v1/models: {exc!r}") from exc
        if not cards:
            raise Refused(f"{self.url}/v1/models lists no model")
        self._model = cards[0]["id"]
        version = None
        try:
            response = self._client.get("/version")
            if response.status_code == 200:
                version = response.json().get("version")
        except (httpx.HTTPError, ValueError):
            pass
        version = version or cards[0].get("version") or "unknown"
        extras = [dict(e) for e in _REF_EXTRAS]
        while True:
            body = {"model": self._model, "prompt": [1, 2, 3], "max_tokens": 1} | _REF_BODY
            for e in extras:
                body |= e
            try:
                response = self._client.post("/v1/completions", json=body)
            except httpx.HTTPError as exc:
                raise Refused(f"{self.url}/v1/completions: {exc!r}") from exc
            if response.status_code == 200:
                break
            if response.status_code != 400 or not extras:
                raise Refused(f"{self.url}/v1/completions probe: HTTP {response.status_code}: {response.text[:300]}")
            named = [e for e in extras if any(k in response.text for k in e)]
            extras.remove(named[0] if named else extras[0])
        self._extras = {k: v for e in extras for k, v in e.items()}
        return {"arch": experiment.platform, "device": "server", "url": self.url, "driver": _nvidia_driver(),
                "model_id": self._model, "server_version": version, "ref_extras": sorted(self._extras)}

    def clock(self) -> float:
        return time.monotonic()

    def close(self) -> None:
        if self._client is not None and self._client is not self.client:
            self._client.close()

    def _one(self, ids: list[int], output_len: int) -> tuple[Any, list[int] | None]:
        from superinfer.bench import serve as B

        body = {"model": self._model, "prompt": ids, "max_tokens": output_len, "stream": True,
                "stream_options": {"include_usage": True}} | _REF_BODY | self._extras
        sent, arrivals, token_ids, tokens, done = time.perf_counter(), [], [], None, False
        with self._client.stream("POST", "/v1/completions", json=body) as response:
            if response.status_code != 200:
                raise B.BenchError(f"/v1/completions returned HTTP {response.status_code}: {response.read().decode(errors='replace')[:300]}")
            for data in B._sse_data(response.iter_lines()):
                now = time.perf_counter()
                if data == "[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise B.BenchError(f"server error in stream: {event['error']}")
                for choice in event.get("choices") or []:
                    got = ((choice.get("logprobs") or {}).get("tokens")) or []
                    if choice.get("text") or got:
                        arrivals.append((now, max(len(got), 1)))
                    token_ids += [int(t.split(":", 1)[1]) for t in got if t.startswith("token_id:")]
                if event.get("usage"):
                    tokens = event["usage"]["completion_tokens"]
        if not done:
            raise B.BenchError("stream ended without [DONE]")
        metrics = B.run_metrics(sent, arrivals, tokens)
        if metrics.output_tokens < output_len:
            raise B.BenchError(f"run returned {metrics.output_tokens} tokens, expected {output_len}"
                               + ("" if "ignore_eos" in self._extras else " (the server refused ignore_eos)"))
        return metrics, token_ids if "return_tokens_as_token_ids" in self._extras and len(token_ids) == metrics.output_tokens else None

    def measure(self, experiment: Experiment, index: int, seed: int, point_index: int, point: dict[str, Any],
                repetition: int | None, kernels: dict[str, ResolvedKernel]) -> list[dict[str, Any]]:
        import httpx

        from superinfer.bench import serve as B

        inp, outp = point["input_len"], point["output_len"]
        try:
            if repetition == 0:
                for w in range(experiment.warmups):
                    self._one(B.prompt_ids(inp, _prompt_seed(seed, point, None, w + 1)), outp)
            prompt_seed = _prompt_seed(seed, point, repetition)
            m, output_ids = self._one(B.prompt_ids(inp, prompt_seed), outp)
        except (B.BenchError, httpx.HTTPError, ValueError) as exc:
            raise MeasurementError(str(exc)) from exc
        finite = all(math.isfinite(v) for v in (m.ttft_ms, m.p50_ms, m.p95_ms, m.tok_s))
        detail = {"prompt_seed": prompt_seed, "output_ids": output_ids, "output_tokens": m.output_tokens,
                  "intervals_ms": list(m.intervals_ms)}
        return [{"candidate": "server", "ttft_ms": m.ttft_ms, "itl_p50_ms": m.p50_ms, "itl_p95_ms": m.p95_ms,
                 "accepted_tok_s": m.tok_s, "latency_p50_ms": None, "latency_p95_ms": None,
                 "peak_hbm_bytes": _nvidia_smi_peak_bytes(), "metrics": {"output_tokens": m.output_tokens},
                 "finite": finite, "has_nan": not finite, "detail": detail}]
