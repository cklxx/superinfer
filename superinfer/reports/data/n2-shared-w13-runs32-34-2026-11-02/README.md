# N2 shared-W13 small tile: runs 32–34 (1×H200) — STOP

N2 tried to give the shared expert's W13 projection a smaller Humming tile, so that a shared CTA fits on the same SM as two routed `w13_ring` CTAs while routes become ready. All three H200 runs are **INVALID/BLOCKED** by the frozen ladder. Run 34's primary pairs show the only shippable form (Stream-K off) losing about 13 µs per changed layer. Verdict: **STOP the DP form of N2**. The split-K FP32-workspace form is unsized, because this proxy does not reproduce the serving stall. The frozen rules and every dated addendum are in [`kernels/moe_gemm/CLAIMS.md`](../../../kernels/moe_gemm/CLAIMS.md), record 4 onward.

| Run | Pack | Grade | Stopped at | What the raw data shows |
| --- | --- | --- | --- | --- |
| 32 | v1 (4 Stream-K tiles) | INVALID/BLOCKED (accuracy) | first candidate's full-layer check vs baseline | `n64k32s2` middle-layer scaled max 0.01065 > 0.01; routed bitwise |
| 33 | v2 (2 DP tiles, FP32-oracle gate) | INVALID/BLOCKED (baseline control) | shipped baseline vs oracle | baseline layer-2 scaled max 0.01002 in 2/10 repeats, relL2 ≤ 0.0060; candidates' middle layer 0.00258 / 0.00458 |
| 34 | v3.1 (relL2-only baseline controls, middle-layer median gate) | INVALID/BLOCKED (placement diagnostic) | phase parser order check | admission PASS both DP tiles; held-out net **−13.32 µs** (CI −15.13 to −11.43, 20/20 negative) |

## Run 34 primary timing (MEASURED)

Whole three-layer clamped proxy, unprofiled CUDA-event replays with a 96 MiB read flush outside timing; only the middle layer's shared W13 differs, so the paired delta is per changed layer and is not divided by 3.

| Arm | Pairs | Baseline median µs | Candidate median µs | Mean saved µs | 95% CI |
| --- | --- | --- | --- | --- | --- |
| `n64k32s3-dp` (tune) | 5 | 238.85 | 254.94 | −11.35 | — |
| `n64k64s2-dp` (tune) | 5 | 238.11 | 254.91 | −16.79 | — |
| `n64k32s3-dp` (held out) | 20 | 237.02 | 250.62 | **−13.32** (median −14.67) | [−15.13, −11.43] |

Record 4's MODEL was [0, 8.6] µs saved; the result is a miss. tok/s: not run e2e; defaults 464.2 real trace (run 29).

## Accuracy findings

- Small Stream-K tiles split K into more slices: MODEL means of 6.0–7.1 slices per tile against the baseline's 5.0 on H200, and 3.95–4.1 against 3.1 on SM89. Above 3 slices Humming reduces partials with BF16 atomics. Humming has no FP32 partial-sum option (`model-splits/`).
- SM89 shared chain against a full FP32 oracle (`local-sm89/shortlist-oracle.json`): Stream-K tiles reach 1.15–1.40× the baseline's oracle error; Stream-K-off tiles reach ≤0.53×.
- Production Humming's own output does not stay under an absolute 0.01 max error against the oracle (run 33), so v3/v3.1 gated baseline controls on relL2 only. **This rule was written after run 33's data**, as `CLAIMS.md` says.

## Attribution (diagnostic, n = 1, stamped, CUPTI)

`run34/probe/traces/placement-00-*.json`, printed by `tools/trace34.py`:
- Candidate shared W13 takes 77.8 µs against the baseline's 10.1 µs. In DP mode only 18 CTAs of 64 threads do real work at M6.
- The shared chain becomes the critical path: the join waits 7.9 µs for it.
- Routes-ready to routed end grows by 4.9 µs. The ring starts 5.1 µs after routes-ready for the candidate and 4.7 µs for the baseline, so there is no residency gain.
- The baseline's W13 had already finished 7.2 µs before routes were ready. That is a property of this proxy: in serving (runs 24/27; `CLAIMS.md` §2) the shared W13 runs 19.6–19.9 µs beside the router and ends 11.9–12.3 µs after routes-ready, and run 31's harness had it live 20/20. So this run is not evidence against the serving ring-start stall.

**Placement-order stop.** The shared W2 kernel's recorded start is 0.57 µs before the recorded end of the activation kernel that precedes it on the same stream. The two are consecutive graph nodes, and neither uses programmatic dependent launch. This is most likely CUPTI timestamp skew (hypothesis), not a dataflow error. The primary timing does not depend on it.

## Files

- `run32/`, `run33/`, `run34/`: the pull manifests (`PULL_SHA256SUMS`), adapter logs and probe JSON. Every copied file matches its run's manifest; compiled artifacts and JIT dumps are not copied. `grade-report.json` is the independent grader's output.
- `tools/grade.py`: recomputes manifest, runtime, admission, selection, bootstrap, placement and verdict from raw rows using the sealed pack's `n2_metrics.py`. `tools/test_grade.py` holds its synthetic tests.
- `pack-v3.1/`: the README, `SHA256SUMS`, gate inputs, `n2_oracle.py`, `n2_metrics.py` and `source.diff` of the pack that ran as run 34. `packs.txt` lists the hashes of all four tgz packs.
- `local-sm89/`: 4070 numerical diagnosis (shared chain only; no timing). `model-splits/`: the CPU scheduler audit.

Run a grader on a pull:

```bash
python3.12 -I -B tools/grade.py <pull>/out/out/n2 <unpacked n2-h200-v3.1 root> report.json
```

AI assistance was used; no human review is implied. No serving, gsm8k or long-context evaluation was run: no candidate reached a default proposal.
