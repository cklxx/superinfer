# Run 35 attention record 7 evidence — 2026-11-02

**Verdict: record 7 REJECTED; no gather lever opens on stamps.** The grading is in
[CLAIMS §7](../../../kernels/attn_layer/CLAIMS.md).

## Provenance

- Frozen claims: amd #48, merged before the run.
- Pack: `attn-rec7.tgz`, SHA256 `cb1f8433d00f1fbc8881d743f125421d05d0e82673b38667148d11abef2cb6e3`.
- Source: `acdd53566d55f89f5a3903ff30e425ce8ed42785` on branch `si-attn/rec7-slice`, a measurement branch that is not merged.
- Hardware: 1×H200 (Japan). The coordinator pulled the results, verified them and destroyed the node.
- `main.log`, `mutant.log`, `build.log`, `node_check.log` and `slice.log` are unmodified.
- `PULL_SHA256SUMS` is the node manifest. Every entry was verified against the full pull at `/data/tmp/run35/pull/out/out/attn-rec7/`.
- The raw `rec7-r*-c*.npz` arrays (about 32 MB) stay in that pull and are **not committed**; their hashes are in the manifest.
- `sass-check.txt`: local SM90 cuobjdump of every arm.
    - v0 is byte-identical to main.
    - Each arm has stack 0 and no STL/LDL.
    - This is not H200 timing.

## Reproduce

With NumPy, CPU only:

```bash
.venv/bin/python -I superinfer/reports/data/attn-rec7-run35-2026-11-02/grade.py \
  /data/tmp/run35/pull/out/out/attn-rec7
```

The output matches `grade.txt` byte for byte.

## How grade.py computes each figure

- **Saving:** v0 − arm, median over launches, so positive is faster.
- **Confidence intervals:** 95% bootstrap with 10,000 resamples, seed 7. The on-node grader used 2,000 resamples.
- **Spans:** integer-ns subtraction (max of mark 8 − min of mark 0).
- **Diagnostics:**
    - last-ending CTA 6 → 7;
    - CTA-median wo_a 4 → 5;
    - median MLA mark 10 over the first n_a CTAs (60 at verify points, 12 at ratio 0).
- **S stamps:** each segment is a median over launches of the median over MLA CTAs.
- **Gather lever criteria:** only the stamp halves are evaluated here. The DRAM halves need NCU on a host with counter access.
