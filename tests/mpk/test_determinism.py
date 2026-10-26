"""Diff counts and first-divergence margins use full ids and original logits."""

from __future__ import annotations

import numpy as np
import pytest

from superinfer.mpk.adapters.mirage import determinism as diag
from superinfer.mpk.adapters.mirage.single_card import token_diff


def test_diff_covers_the_whole_256_ids_not_only_first_ids():
    a = list(range(256))
    b = a.copy()
    b[40], b[255] = 4, 5
    assert token_diff(a, b) == {"lengths": [256, 256], "different_ids": 2, "first_differing_position": 40}
    assert token_diff(a, a) == {"lengths": [256, 256], "different_ids": 0, "first_differing_position": None}
    assert token_diff(a, a[:-1])["different_ids"] == 1


def test_margin_comes_from_both_original_logit_rows(tmp_path):
    a = np.array([[5, 1, 0], [0, 1.0001, 1]], dtype=np.float32)
    b = np.array([[5, 1, 0], [0, 1, 1.0002]], dtype=np.float32)
    for name, rows in (("a", a), ("b", b)):
        np.save(tmp_path / f"{name}.npy", rows)
    result = diag.compare({"ids": [0, 1], "logits_file": str(tmp_path / "a.npy")},
                          {"ids": [0, 2], "logits_file": str(tmp_path / "b.npy")})
    assert result["different_ids"] == 1 and result["first_differing_position"] == 1
    assert result["logits_at_first_difference"]["a"]["margin"] == pytest.approx(0.0001, abs=1e-7)
    assert result["logits_at_first_difference"]["b"]["margin"] == pytest.approx(0.0002, abs=1e-7)


def test_missing_capture_is_an_error_and_never_a_zero_margin(tmp_path):
    path = tmp_path / "nan.npy"
    np.save(path, np.full((1, 3), np.nan, dtype=np.float32))
    with pytest.raises(RuntimeError, match="incomplete or non-finite"):
        diag.compare({"ids": [1], "logits_file": str(path)}, {"ids": [2], "logits_file": str(path)})


def test_smoke_measurement_still_fails_on_a_late_warmup_flip(tmp_path, monkeypatch):
    from superinfer.mpk.adapters.mirage import single_card as sc
    from superinfer.mpk.builders.weights import write_synthetic

    model = write_synthetic(tmp_path / "tiny", layers=2, tiny=True, quant="packed")
    calls = 0

    def generate(runtime, prompt, out):
        nonlocal calls
        ids = [i % runtime.vocab for i in range(out)]
        if calls == 1:
            ids[200] = (ids[200] + 1) % runtime.vocab
        calls += 1
        return ids, [(0.0, -1), *[(1.0 + i * 0.001, len(prompt) + i) for i in range(out)]]

    monkeypatch.setattr(sc, "_generate_cpu", generate)
    p = sc.Protocol(warmup=2, reps=1)
    report = sc.measure(model, p, runtime_name="cpu", log=lambda _: None)
    assert not report["deterministic"] and report["drift"] == ["warmup 1"]
    assert report["drift_details"] == [{"request": "warmup 1", "lengths": [256, 256],
                                       "different_ids": 1, "first_differing_position": 200}]
    assert "greedy output differs" in sc.judge(report, p, runtime="cpu")
