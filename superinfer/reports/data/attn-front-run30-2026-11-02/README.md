# Run 30 attention-front evidence — 2026-11-02

**Verdict: record 6 REJECTED; STOP.** No serving changes in this result.
See [frozen predictions and full grading](../../../kernels/attn_layer/CLAIMS.md#6-regular-layer-launch-the-mla-k-gather-issued-at-launch-plus-the-q-tail-and-f1-order-fixes-frozen-2026-11-02-before-any-gpu).

## Provenance

- Frozen claims: amd #36, before GPU work.
- Prototype: `si-attn/front-g1`, commit
  `4dbf340968d3022bd74eadb281b188d344a5373f` (measurement branch, not merged).
- Pack: `attn-front-run30.tgz`, SHA256
  `3f86bd9ac2ead187071a06f38d705689f9737906f0f432eb43d40a6cbbc03ac6`.
- Coordinator pulled results and destroyed the node before this CPU grading.
- Full pull: `/data/tmp/run30/pull/out/out/attn-front/`.
- Unmodified H200 logs: `main.log`, `mutant.log`, `node_check.log`, `slice.log`.
  `PULL_SHA256SUMS` is the original node manifest; all entries verified against
  the full pull. It also lists raw arrays **not committed here**.
- Original `raw/front-r*-c*.npz` files remain in that pull (about 37 MB total).
  Their hashes are preserved in `PULL_SHA256SUMS`; reproduce CPU attribution
  against those arrays. This docs PR archives raw text logs, not the array payload.
- `local-smoke.log`, `local-mutant.log`, `sass-check.txt` are pre-H200 evidence
  from the delivered pack. SM89 correctness uses global scratch, not the SM90
  shared-bulk path. SM90 static compilation is not H200 timing evidence.
- `SHA256SUMS` covers the evidence files included in this directory, excluding
  this README and the manifest itself. It is distinct from the full-pull manifest.

## Measurement contract

One H200, six rows, mHC coefficients enabled, causal SWA slots live; four points:
ratio2/ratio1 at context 136000, ratio2 at 32768, ratio0. Each arm has 200
interleaved read-flushed marked launches and 200 unmarked CUDA-graph replays.
The resources and selected paths are in the logs. The pack ran these commands
inside its private image overlay (the first uses the frozen four-point defaults):

```bash
.venv/bin/python superinfer/kernels/attn_layer/stage_marks.py \
  --variants 0,4,2,1,3,7 --output "$O/raw"
.venv/bin/python superinfer/kernels/attn_layer/stage_marks.py \
  --variants 0,9 --mutant --check-only --points 2:32768
```

No tuning sweep was
performed: this grades the frozen implementation, not every possible early-gather
implementation. Unmarked event timing was the frozen contract, not CUPTI timing.

Fresh-cache equality passes for v0/v4/v2/v1/v3/v7 and baseline-tail at all points.
The slot-repair-disabled mutant v9 fails output equality, as required. This is
kernel correctness, **not** serving accuracy or a model evaluation. No e2e,
gsm8k, long-context or distributed performance run was made for these variants.

## CPU reproduction and estimator definitions

With NumPy installed in a project-managed environment, from the worktree:

```bash
export TMPDIR=/data/tmp
.venv/bin/python -I \
  superinfer/reports/data/attn-front-run30-2026-11-02/grade.py \
  /data/tmp/run30/pull/out/out/attn-front
```

The recorded `grade.txt` was produced with the existing image-backed Python
venv and NumPy, CPU only. `grade.py` loads arrays with `allow_pickle=False`.

- **MEASURED cost** in `grade.txt` is median(candidate) − median(control),
  so positive is slower. CLAIMS uses **savings**, the opposite sign.
- Bootstrap CIs resample matched interleaved rounds, 10000 resamples, RNG seed
  30. These are post-run attribution CIs; they do not replace the frozen
  on-node grader's 2000-resample CIs in `main.log`.
- Marked span is max(CTA mark8) − min(CTA mark0). The on-node grader converted
  absolute timestamps to float before subtraction, losing about 0.256 µs
  resolution here. `grade.py` reports that estimator and integer-first
  subtraction separately. Both reject the claim. No raw timestamps are altered.
- Per-CTA interval statistic: median over launches of median over MLA CTAs
  (first 60 CTAs for verify, first 12 for ratio0). Each runs one MLA task.
  Durations use integer differences; clock64 differences are also printed.
- Last-mark statistics are median over launches of the maximum over those
  MLA CTAs, relative to the earliest launch start. They are not medians over
  CTAs. Stage cuts in `main.log` use the last CTA per stage instead.
- Mark9→10 includes K gather/conversion, waiting/loading Q and RoPE. It cannot
  identify a pure memory-load cost. Marks 10→11, 11→12, 12→13 cover QK,
  softmax/PV and partial stores. Differences of medians need not sum.
- Teardown uses the isolated baseline-tail build: max(mark17) − max(mark8),
  with integer subtraction. It does not measure the whole launch edge.

## Attribution and limits

**MEASURED:** non-G1 v4/v2 already regress against production v0. All nonzero
variants share the experimental binary: 190 registers and 209072 B dynamic
shared memory versus baseline 177 and 205984 B; both report one block/SM and
zero local bytes. The 9→10 interval grows even without early gather. Register
pressure, shared layout, code size/layout and runtime branches co-vary; no
same-binary zero-bit arm was timed. A specific register/shared-memory/cache
cause is not established, and the non-G1 deltas are not a pure binary tax.

**MEASURED:** G1 is also a loss *within* that binary: v3−v2 unmarked cost is
+1.856/+2.432 µs at ratio2/ratio1 136K, +2.176 at 32K, +6.352 for draft.
Relative to v4, v7 adds +2.576/+2.576/+2.688/+7.216 µs, respectively, but
this adds G1 and T1 together. v1−v4 swaps G1 for I1 and is not a pure ablation.
Thus a common binary-associated penalty cannot explain away the G1 regression.

**STOP:** no demonstrated positive interval remains for this gather/front
mechanism. A matched-binary zero-bit control would improve attribution, not
establish a speed opportunity that clears the frozen bar. Chunked F1 and epoch
counters were not tested; no rejection of those implementations is claimed.
