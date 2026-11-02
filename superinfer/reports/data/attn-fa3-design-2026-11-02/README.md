# Run 30 v0 marks for the warp-specialization design (CPU only, 2026-11-02)

Input: run 30's pulled raw arrays (`/data/tmp/run30/pull/out/out/attn-front/raw/*.npz`, hashes in
[`../attn-front-run30-2026-11-02/PULL_SHA256SUMS`](../attn-front-run30-2026-11-02/PULL_SHA256SUMS)).
Only arm v0 is read. v0 is SASS-identical to main's `back_half_kernel`: 200 read-flushed marked launches a point,
1×H200, 6 rows, mHC on. Timestamps are subtracted as integers before conversion to µs.

- `marks_v0.py` → `marks_v0.txt`:
    - first / median / last CTA per mark;
    - per-CTA stage intervals;
    - the last CTA at each mark;
    - last-to-last gaps on the critical chain.
- `size_levers.py` → `size_levers.txt`:
    - 6 → 7 by wo_b tile count;
    - a replay of each launch with wo_b resident in smem, at z-load times of 0.4 / 0.8 / 1.2 µs (MODEL inputs);
    - F1, wq_b and MLA-start timing by CTA role.

Reproduce (CPU, NumPy):

```bash
.venv/bin/python -I superinfer/reports/data/attn-fa3-design-2026-11-02/marks_v0.py \
  /data/tmp/run30/pull/out/out/attn-front
```

Every table value is MEASURED from these marks. The replayed savings are MODEL: they assume each CTA's measured
GEMV time and a z-load time, and that nothing else moves. Used by CLAIMS record 7 and the design note
`/data/tmp/si-briefs/vllm/attn-fa3-ws-design.md`.
