# N2 shared-W13 H200 slice — opt-in, not a serving change

Status: **v3.1 H200 NOT RUN**. Run 32 (v1) stopped on a candidate tolerance miss; run 33 (v2) stopped because the shipped baseline's own layer-2 scaled max error vs the FP32 oracle reached 0.01002 in 2/10 repeats (relL2 ≤0.0060, routed bitwise). Both were graded INVALID, with no timing. V3 changes only the accuracy admission (dated, post-hoc CLAIMS addendum) and stops writing bytecode into the pack; binaries and other gates are unchanged. Shortlist: `n64k32s3-dp`, `n64k64s2-dp` (Stream-K off).

## Entry point

Extract into a new directory. The archive has one root, `n2-h200-v3.1/`. Verify its `SHA256SUMS` before running. Use the pinned image's explicitly identified Python (the expected image interpreter is `/usr/bin/python3.12`):

```bash
export TMPDIR=/data/tmp
N2_PY=/usr/bin/python3.12 bash n2-h200-v3.1/run.sh --dry-run \
  --out /workspace/out/n2-dry --work /workspace/n2-dry-work
N2_PY=/usr/bin/python3.12 bash n2-h200-v3.1/run.sh \
  --out /workspace/out/n2 --work /workspace/n2-work
```

Output/work paths must be new, disjoint and outside the pack. No installs. A private vLLM tree/dist-info is copied and aligned; image vLLM is not overwritten. Setup-only JIT for the actual serving CuteDSL GateLinear and Humming baseline is allowed. All work, JIT, cleanup and final manifests share a **480-second cap**, with 15 seconds reserved for finalization. No hidden retries or denominator reductions. Busy compute GPU, wrong device/image/alignment, missing artifacts, ambiguous traces, failed build or timeout fails closed. Never kill unrelated processes. `PULL_SHA256SUMS` is written after producers stop and DONE is logged; absence means finalization failed.

## Exact experiment

Three independent fixed-input BF16 layers, M6/H5120/E64/inter576/top6/D22. Recorded route IDs are relabelled E64; solved synthetic gate weights make the **actual** BF16[384,5120]→FP32 GateLinear plus `topk_softplus_sqrt` produce those IDs and downstream consumes its outputs. This is **not a checkpoint or end-to-end dataflow**. The shared branch forks before routing, routed work depends on actual routes, and the complete shared/routed join precedes the next clamped layer. Only middle-layer shared W13 changes; shared activation/down, router and routed weights/artifacts remain common.

Two explicit non-warp-specialized Humming MMA configurations, `candidate-admission.json`: `n64k32s3-dp` and `n64k64s2-dp`. Both use block `(16,64,K)`, warp `(16,32,32)` and **Stream-K off** (data-parallel), with one shared CTA/SM on a 132-CTA grid; 18 CTAs produce real output. Stream-K variants failed the local oracle gate. `n64k32s2-dp` and `n64k64s3-dp` are excluded because their stamped variants are not register-equivalent. BF16 activations, MXFP8 weights/group32, FP32 accumulation. No activation-FP8 substitution, repacking per arm, serving flag or default dispatch change.

The bounded search uses five alternating baseline/candidate pairs per configuration, then freezes one winner and takes **20 new pairs**. Primary samples are **unprofiled, unstamped CUDA-event timings around the whole three-layer graph**; they include the complete shared tail and join. Because only the middle implementation changes, report the paired whole-proxy delta, **not delta/3**. A 96 MiB read reduction precedes each replay outside timing. No allocation/JIT/capture/logging inside timing. Diagnostics use separate event/stamped/CUPTI graphs, 20 pairs; diagnostic durations never enter the primary confidence interval.

## Gates and interpretation rubric

1. **Offline resources:** both shortlisted tiles' production and placement cubins pass ≤20,480 allocated registers/CTA and conservative payload≤24,480 B, no stack/local spills; they also fit the diagnostic remainder16,384. Production ring88 regs; diagnostic ring89 actual/96 allocation-rounded. The original ≤88 diagnostic requirement **failed**; the dated coordinator amendment in `CLAIMS.md` permits the stricter diagnostic budget. Default SM90a and SM89 ring cubins are byte-identical to separately compiled unmodified `1ff8ca67a`, with raw SASS/resources/build commands retained.
2. **Runtime first:** exact loaded-and-launched functions, device limits/reserve, actual registers/static/dynamic allocation, block/grid, carveout preference100 and two-ring occupancy checked before correctness/timing; repeated in the measurement process. Shared payload is conservatively rounded to256 B for joint arithmetic. A preference is not proof of hardware residency. Runtime attribute semantics are strict: ring static21040, shared static0; unexpected values stop and remain in `*-resources-raw.json`, never silently subtract a reserve.
3. **Accuracy before timing (v3):** isolated W13 candidates need relL2 and scaled max ≤0.01 against current Humming and the FP32 oracle, and the dropped-half mutant must fail. Isolated baseline controls (v3.1), like graph controls, need finite and relL2 ≤0.01; max error is reported only. The complete layer and shared chain are compared with a **full FP32 oracle** (`n2_oracle.py`: dequantized routed MXFP4 + shared MXFP8, FP32 activation, route combine and join, TF32 off). Baseline controls (all baseline layers, plus candidate layers 0/2) need finite, relL2 ≤0.01 and bitwise routed outputs; production Stream-K does not meet an absolute max-error limit, so none applies to them. A candidate is admitted when its **middle layer**, for both paths and both metrics, is ≤ min(0.01, 1.10 × the median of five baseline repeats). Excluded configurations are logged; zero admitted → `N2 REJECTED-ACCURACY`, with no timing.
4. **Mechanism:** same-replay raw globaltimer CTA intervals with actual SM IDs. For DP tiles only CTAs 0–17 (real output) count toward overlap; padded/idle rows are retained and must be written, unmigrated and nondecreasing. Require ≥18/20 candidate replays with same-SM temporal overlap and ≥18/20 baseline replays with actual shared W13 running at real top-k completion. Record shared+one/two-ring intersections; do not infer two-ring coexistence from occupancy arithmetic. Thread0 intervals are conservative execution subintervals, not full CTA lifetimes. Never mix CUPTI, CUDA-event or globaltimer epochs. CUPTI Q/R/T decomposition uses actual clamp/top-k/ring/join kernels and retains shared duration and tail. Streams may be remapped by graphs; unique per-layer topology/timing windows are required.
5. **Net grade:** report all20 paired savings, mean/median, paired-mean bootstrap95% CI (10,000 resamples, seed31). Lower endpoint>0 plus gates establishes only a positive **fixture** bound. Mean<0 misses pre-run MODEL[0,8.6]; CI crossing0 is inconclusive. Do not clip losses. ≥4.4 µs net is the separate promotion bar. Any diagnostic mean outside-middle regression requires attribution review and blocks automatic promotion; it is not silently ignored as noise. Promotion also requires at least one actual shared+two-ring intersection. This is a conservative administrative stop, not a newly measured statistical threshold.
6. **No serving claim:** a later default proposal still requires serving b1 A/B, gsm8k **and long-context accuracy**. No tok/s conversion. The frozen run27 DAG endpoint model is sizing only; changed shared-tail branches must be modeled from matched data before transfer.

`EXECUTION COMPLETE` means the adapter completed, not that the candidate won. Read `probe/result.json`, raw pairs, resource/accuracy gates and diagnostic rows. `POSITIVE_PRIMARY_PAIRING_REQUIRES_ATTRIBUTION` is not promotion. Partial pairs/raw logs remain on failure. Preserve the entire output directory and final pull manifest.

## Local evidence (not H200 results)

- V2 SM89 shared chain vs full FP32 oracle (3 fixture layers × 5 repeats): Stream-K tiles 1.15–1.40× baseline error (fail); DP tiles ≤0.53× (pass), deterministic. Raw: `local-evidence/shortlist-sm89/`.
- SM89 direct DP cubin launch is bitwise equal to `humming_forward`, including graph replay and placement rows. The 4070 cannot run the shipped ring, so **no local full-layer result** exists; the H200 run decides.
- MODEL scheduler audit of Stream-K slices and reduction regimes: `local-evidence/splits/`. V1 SM89 correctness/ABI/plumbing evidence is retained as-is.
- CPU adapter/admission tests 32, oracle tests 5, phase parser selftest PASS. Full H200 integration, co-residency, net gains and model evals remain NOT RUN.

Sources are in the pack root (`n2_*.py`, `shared_w13*.py`) and `ring/stream.cu`; `default-stack.tgz` was built only with the repository's `superinfer/align/pack_overlay.sh`. `compile-gate.json` links exact binary/source evidence. Local evidence includes raw logs, scripts and JSON; no local timing is a candidate speed claim.
