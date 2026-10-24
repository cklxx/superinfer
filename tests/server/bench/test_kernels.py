from __future__ import annotations

import io
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

from superinfer.bench import kernels as K
from superinfer.bench import shapes as S

ROOT = Path(__file__).resolve().parents[3]
V41 = ROOT / "tests/server/models/checkpoints/deepseek_v4_1"
VERDICT = re.compile(r"^(M\d): (PASS|FAIL|ABORT) — (\w+)=(\S+) \(threshold (\S+)\) ([\d.]+) min \[(\w+)\]$")


def test_threshold_table_is_the_lead_numbers_and_matches_the_docstring():
    assert {k: (t.metric, t.op, t.value, t.abort, t.gpu_minutes) for k, t in K.THRESHOLDS.items()} == {
        "m1": ("rms_rel_err", "<=", 2e-2, "nan_or_inf", 15),
        "m2": ("max_abs_err", "<=", 1e-2, "nan", 20),
        "m3": ("topk_overlap", ">=", 0.95, "nan", 10),
        "m7": ("rms_rel_err", "<=", 2e-2, "nan_or_inf", 10),
    }
    rows = re.findall(r"^\| (M\d) +\|[^|]+\| (\w+) \(worst\) +\| (\S+) (\S+) +\|", K.__doc__, re.M)
    assert [(s.lower(), metric, op, float(v)) for s, metric, op, v in rows] == [
        (k, t.metric, t.op, t.value) for k, t in K.THRESHOLDS.items()]


def test_arch_gate_refuses_non_sm90_unless_allowed():
    assert K.check_arch("cpu", None, False) == "cpu"
    assert K.check_arch("cuda", (9, 0), False) == "sm90"
    with pytest.raises(K.Refused, match="sm89 is not sm90; pass --allow-arch"):
        K.check_arch("cuda", (8, 9), False)
    assert K.check_arch("cuda", (8, 9), True) == "sm89"
    assert K.check_arch("cuda", (10, 0), True) == "sm100"
    with pytest.raises(K.Refused, match="no CUDA device"):
        K.check_arch("cuda", None, True)


def _case(**kw):
    return {"has_nan": False, "finite": True, **kw}


def test_verdict_worst_case_and_abort_rules():
    assert K.verdict("m1", [_case(rms_rel_err=0.01), _case(rms_rel_err=0.019)]) == ("PASS", 0.019)
    assert K.verdict("m1", [_case(rms_rel_err=0.01), _case(rms_rel_err=0.03)]) == ("FAIL", 0.03)
    assert K.verdict("m1", [_case(rms_rel_err=0.01, finite=False)])[0] == "ABORT"  # Inf aborts M1
    assert K.verdict("m2", [_case(max_abs_err=0.001, finite=False)])[0] == "PASS"  # M2 aborts on NaN only
    assert K.verdict("m2", [_case(max_abs_err=0.001, has_nan=True, finite=False)])[0] == "ABORT"
    assert K.verdict("m3", [_case(topk_overlap=0.99), _case(topk_overlap=0.96)]) == ("PASS", 0.96)
    assert K.verdict("m3", [_case(topk_overlap=0.99), _case(topk_overlap=0.90)]) == ("FAIL", 0.90)
    assert K.verdict("m7", [])[0] == "ABORT"
    line = K.verdict_line("m3", "PASS", 0.96, 0.5, "cpu")
    assert VERDICT.match(line).groups() == ("M3", "PASS", "topk_overlap", "0.96", "0.95", "0.50", "cpu")


def test_bench_package_imports_without_torch():
    code = ("import sys; import superinfer.bench, superinfer.bench.__main__, superinfer.bench.kernels, "
            "superinfer.bench.serve, superinfer.bench.shapes; assert 'torch' not in sys.modules, 'torch imported'")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=60)


def test_bad_model_dir_fails_before_torch(tmp_path):
    with pytest.raises(FileNotFoundError):
        K.bench(K.KernelArgs(step="m1", model=tmp_path, device="cpu"), io.StringIO())


# ---- torch: numerics helpers and the CPU path of every step ----------------------------------------------


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def test_error_stats_and_overlap_arithmetic(torch):
    ref = torch.tensor([[3.0, 4.0]])
    stats = K.error_stats(ref, torch.tensor([[3.0, 4.5]]))
    assert stats["max_abs_err"] == pytest.approx(0.5) and stats["rms_rel_err"] == pytest.approx(0.1)
    assert stats["finite"] and not stats["has_nan"]
    bad = K.error_stats(ref, torch.tensor([[math.nan, math.inf]]))
    assert bad["has_nan"] and not bad["finite"]
    a = torch.tensor([[5.0, 4.0, 3.0, 2.0], [1.0, 2.0, 3.0, 4.0]])
    b = torch.tensor([[5.0, 1.0, 3.0, 2.0], [1.0, 2.0, 3.0, 4.0]])
    assert K.topk_overlap(torch, a, b, 2) == [0.5, 1.0]


def test_quantize_rows_scales_and_round_trip(torch):
    x = torch.linspace(-3, 5, 256).reshape(2, 128)
    q, sf = K.quantize_rows(torch, x, 128, power_of_two=True)
    assert q.dtype == torch.float8_e4m3fn and sf.shape == (2, 1)
    assert torch.equal(sf.log2(), sf.log2().round())  # round_sf=True: exact powers of two
    assert (q.float().abs().amax(dim=-1) <= K.FP8_MAX).all()
    err = (K.dequantize_rows(q, sf, 128) - x).abs() / x.abs().clamp_min(1e-3)
    assert err.max() <= 2 ** -4 + 1e-6  # E4M3: half of the 2^-3 mantissa step
    q, sf = K.quantize_rows(torch, x, 128, power_of_two=False)
    assert torch.allclose(q.float().abs().amax(dim=-1), torch.full((2,), K.FP8_MAX))
    with pytest.raises(ValueError, match="multiple of 32"):
        K.quantize_rows(torch, torch.zeros(1, 40), 32, power_of_two=True)


def test_v41_kv_records_decode_like_production_reader(torch, monkeypatch):
    import deepinfer

    # The harness pins the SM90 platform process-wide; undo it so later tests see the default platform.
    monkeypatch.delitem(deepinfer.__dict__, "PLATFORM", raising=False)
    monkeypatch.delitem(sys.modules, "deepinfer.model_executor.layers.attention_backend", raising=False)
    ctx = K.Ctx(torch=torch, device="cpu", arch="cpu", seed=0, iters=1)
    backend = K._sm90_attention_backend(ctx)
    kv = ctx.randn((2 * K.PAGE, 512), 1, torch.bfloat16)
    records, decoded = K.v41_kv_records(torch, kv)
    assert records.shape == (2, K.PAGE, 1, 528) and records.dtype == torch.uint8
    idx = torch.tensor([[0, 5, 127, 64]], dtype=torch.int32)
    values, valid = backend._selected_cache_tokens(records, idx)
    assert valid.all() and torch.equal(values[0], decoded[idx[0].long()])


def test_dense_masked_attention_matches_softmax_with_sink(torch):
    q = torch.tensor([[1.0, 0.0]])
    kv = torch.tensor([[1.0, 2.0], [0.0, 1.0], [3.0, 3.0]])
    sink = torch.tensor([0.5])
    out = K.dense_masked_attention(torch, q, kv, torch.tensor([0, 1]), 1.0, sink)
    weights = torch.tensor([math.exp(1.0), math.exp(0.0)]) / (math.exp(1.0) + math.exp(0.0) + math.exp(0.5))
    torch.testing.assert_close(out, (weights[:, None] * kv[:2]).sum(0, keepdim=True))




@pytest.mark.parametrize("step", K.STEPS)
def test_cpu_step_end_to_end(torch, tmp_path, step):
    sink = tmp_path / f"{step}.jsonl"
    run = subprocess.run([sys.executable, "-m", "superinfer.bench", "kernels", step, "--model", str(V41),
                          "--device", "cpu", "--iters", "1", "--out", str(sink)],
                         cwd=ROOT, capture_output=True, text=True, timeout=120)
    lines = run.stdout.strip().splitlines()
    m = VERDICT.match(lines[-1])
    assert m, run.stdout[-2000:] + run.stderr[-2000:]
    label, status, metric, value, threshold, _, arch = m.groups()
    assert (label, metric, float(threshold), arch) == (step.upper(), K.THRESHOLDS[step].metric, K.THRESHOLDS[step].value, "cpu")
    assert run.returncode == K.EXIT[status]
    records = [json.loads(line) for line in lines[:-1]]
    assert [json.loads(line) for line in sink.read_text().splitlines()] == records
    *cases, summary = records
    assert summary["summary"] and summary["status"] == status and summary["value"] == pytest.approx(float(value), rel=1e-3)
    assert all(c["kind"] == "bench_kernels" and c["device"] == "cpu" and c["arch"] == "cpu" and c["step"] == step
               for c in records)
    cfg = S.load_config(V41)
    if step == "m1":
        assert [(c["name"], c["m"]) for c in cases] == [(s.name, m) for s in S.gemm_shapes(cfg) for m in S.GEMM_M]
        # Kernel error is BF16 output rounding; the gated error vs BF16 is the E4M3 format floor (~0.038),
        # above the lead's 2e-2, so a correct FP8 path reports FAIL here. See the kernels module docstring.
        assert max(c["kernel_rms_rel_err"] for c in cases) < 3e-3
        assert all(0.03 < c["rms_rel_err"] < 0.045 for c in cases) and status == "FAIL"
    elif step == "m2":
        assert [(c["batch"], c["context"], c["heads"], c["head_dim"], c["topk"]) for c in cases] == [
            (1, 1024, 64, 512, 512), (32, 1024, 64, 512, 512)]
        assert all(c["candidate_dtype"] == "bfloat16" and c["fp8_kv_max_abs_err"] >= c["max_abs_err"] for c in cases)
        assert status == "PASS"
    elif step == "m3":
        assert [(c["batch"], c["context"], c["heads"], c["head_dim"], c["topk"]) for c in cases] == [
            (1, 8192, 32, 128, 512), (32, 8192, 32, 128, 512)]
        assert status == "PASS"
    else:
        names = [s.name for s in S.low_m_shapes(cfg)]
        assert [(c["name"], c["m"]) for c in cases] == [(n, m) for n in names for m in S.LOW_M]
        assert status == "PASS"


def test_cuda_without_a_device_is_refused(torch):
    if torch.cuda.is_available():
        pytest.skip("a CUDA device is present; the refusal path needs a CPU-only torch")
    out = io.StringIO()
    assert K.bench(K.KernelArgs(step="m1", model=V41, device="cuda"), out) == 3
    assert out.getvalue().startswith("M1: REFUSED — --device cuda but no CUDA device is available")
