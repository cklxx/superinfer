# Exact first-256 diagnostic acceptance capture

`dspark_launch --target-top2 --accept-window --k 5` optionally captures exact per-pass acceptance counts during the existing run-7 **mixed-ten top2-k5 diagnostic phase**. It adds no singleton launch or weight-loading phase. It is not a run-7 rental prerequisite: if this optional change is not merged, retain the unmatched-horizon caveat in `run6-agent-edit-tau.md`.

The six agent/code/mixed throughput launches remain **untraced**. These captured results are **unfused-target diagnostic tau**, not production-head throughput. Added capture and analysis overhead is unmeasured within the existing top2-k5 25-minute cap; absence of a new phase is not a zero-overhead claim. This reuse/budget interpretation was reviewed by si-world4 and approved by the coordinator.

## Capture boundary

An internal compile define `MPK_CAPTURE_ACCEPT_WINDOW` enables one int32 write in the real `v41_dspark_accept_hopper_impl`, after accepted-count clamping. During decode, the writer records `accepted drafts + bonus` at index `step - prompt_length` when that offset is in `[0,256)`. Prefill writes nothing. The existing task operands and native patch series are unchanged.

The launcher allocates a separate contiguous int32[256] tensor per rank, installs its device pointer during kernel initialization, and clears it before **every** request. Compilation requires single-request k5 and the existing unfused target-logit capture. After each launch completes, all ranks exchange the record arrays and any disagreement fails. No host polling, asynchronous readback or reconstructed histogram ordering substitutes for the exact device writes. The capture tensor remains owned by the kernel's model-tensor map.

Default-off compilation has no capture pointer, stores, tensor allocation, init injection, flags or result fields. This is a CLI diagnostic, not an environment switch. `--accept-window` without `--target-top2`, with `--base`, or at k other than 5 fails before launch. The graph registration/compile-only boundary also accepts the option for off-node compiler proof.

## Horizon convention

The CPU reducer first validates the complete captured prefix as a contiguous sequence of pass boundaries: zero/missing starts, overlapping records, out-of-range values and writes past the saved output extent fail. A terminal run with exactly 256 saved IDs has only 255 decode advances because the last prefill already emitted the first golden token.

For reported tau, use exactly the reference simulator's rule: start j=0, include a pass only while **j+k<256**, and advance j by its accepted count (matching drafts plus one bonus). Do not clip the final included count or use `256 / passes`. Therefore the committed numerator may be less than 256. Captured later boundary records are retained for validation but excluded by the reference stop rule. This matches the horizon/accounting convention, **not** the generated histories or arithmetic precision.

Each result row contains `accept_window` with the horizon, rule, committed count, pass count, tau and chronological `(offset, accepted_plus_bonus)` records. Existing whole-run tau and strict baseline verdicts remain unchanged.

## Compare with retained reference

After pulling the top2 result and frozen inputs:

```bash
"$PY" -I scripts/accept-window-compare.py \
  --result "$RUN/top2-k5/result.json" \
  --reference "$RUN6_ACCEPT" \
  --prompts "$RUN/prompts/mixed.json" \
  --reference-prompts "$RUN6_PROMPTS" \
  > "$RUN/agent-window-comparison.log"
```

This compares agent-edit-hints and agent-edit-rename. It validates the recorded boundaries and recomputes both summaries; reference tau is recomputed directly from saved greedy IDs and draft blocks using j+5<256. Supplied prompt IDs must match exactly and end in Assistant/think. Output includes first differing decoded index/common-prefix length, the two sets of exact numerator/denominator counts and source hashes. Exit zero means analysis completed, not matching IDs, improved tau or model correctness. Historical reference source/precision and generation histories may differ; the report cannot attribute a gap to 0060, Markov arithmetic or a particular task.

## CPU and compile proof

```bash
.venv/bin/python -I scripts/accept-window-check.py
# Explicit CPU emission + CUDA compilation, no GPU launch:
.venv/bin/python -m superinfer.mpk.adapters.mirage.wire \
  --register-only tests/server/models/checkpoints/deepseek_v4_1/config.json \
  --packed --world 4 --rank 0 --drop-engram --dspark-graph 5 \
  --target-top2 --accept-window --seq-len 128 --tokens 256 --compile-to OUT
```

The synthetic check drives only public metrics and comparison CLIs. Named mutants include missing acceptance writes, overlapping/stale records, a numerator changed to 256, missing reference horizon, mismatched prompt inputs and invalid capture modes. These tests are not device evidence. The gate covers the CPU checker and capture-on/off full compilation paths.

### Local evidence (2026-10-29)

- CPU public checker: **PASS 22 subprocess cases**, synthetic data only; existing target-top2/draft-row subprocess tests: **15 passed**.
- **MEASURED compiler output**, not device execution: `/data/tmp/si-green-accept-window/compile.sh` compiled the real accept task bounded probe off/on, then the same world4/oneshot/k5/top2 graph off/on (seq128, tokens256), serially with JOBS=4 and nice10. All four compiles PASS. Saved `.resources`/`.sass` report worker REG255, STACK176, LOCAL0, 0 CALLs, 59 STL and 91 LDL for both graph variants. Graph JSON is byte-identical. si-world4 independently checked the resource/SASS counts and graph SHA256 `8ea3c243f5625e94d5da76c8dfa19042e62c159cbf9d8e240992dc120f0e20bf`, and reviewed capture/window semantics plus shared target-trace initialization. This small-context compilation is a correctness/resource check, not a real-context performance model.
- Default R1, R6 and existing top2 source/JSON emissions are byte-identical to the retained pre-capture 0060 final-proof artifacts. New artifacts are `/data/tmp/si-green-accept-window/default-graphs/{r1,r6}` and `default-top2`; comparison baseline is `/data/tmp/si-green-prefill/final-proof/fixed/{r1,r6}` and `fixed-top2`.
- The bounded task cubin with capture disabled is byte-identical to a cubin built against the parent commit's original task header (`probe-baseline.cubin` versus `probe-off.cubin`). Thus header changes are also compiled out, not merely absent from graph JSON.

## Not verified

Live H200 record correctness, changed scheduling/latency from capture, matched-horizon run7 tau, or any causal explanation of the MPK/reference acceptance gap. The full GPU run must retain explicit strict-baseline mismatches and reject MPI/CUDA errors even if a result file remains. Do not use capture timings for the throughput headline.
