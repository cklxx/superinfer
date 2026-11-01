# Run31 handoff validation — 2026-11-02

**Reduced delivery: B ready for H200 diagnostic testing; A BLOCKED and skipped.**
Read ADDENDUM.md before the original README. No H200 run31 execution or e2e
measurement has occurred. No rental/instance actions were taken.

## Checks actually run

- CPU: `R31_PY=/data/tmp/wt-si-moe/.venv/bin/python bash run.sh --dry-run` PASS.
  Includes all seven frozen shared-spec CPU rubric cases, malformed/ambiguous
  raw records, frozen grade boundaries, early-start timestamp rejection,
  forced-A INVALID, B attribution/missing/duplicate/local-only cases, route
  multiplicities, syntax, owned-child deadline kill and partial-output hashes.
- CPU-only SM90a SI_STAMPS stages8/7 build PASS; resource artifacts bundled.
  No H200 kernel launch. Node build artifacts will be retained separately.
- Local4070 full adapter run3: alignment/private-import/build-evidence PASS;
  A diagnostic INVALID; B initially failed its overly strict equal-physical-stream
  assertion. This failure was retained, not relabeled successful. Output manifest:
  293/293 files verified. `/data/tmp/r31-local-out3/`, log `/data/tmp/r31-local3.log`.
- After removing only B's equal-stream requirement at the graph fork, local4070
  B rerun PASS (exit0): 60/60 matched-input outputs equal, 60 raw profiler traces,
  60 full two-bank stamp files, 12920 raw CUDA kernel rows. Each arm has20 samples;
  standalone1 W13/sample, each graph40 W13/sample. Result is explicitly
  `PLUMBING ONLY: not H200; graph-tail/input-clamp caveat`.
  Evidence `/data/tmp/r31-local-context4/`, log `/data/tmp/r31-local-context4.log`.
- Final production-A skip branch was CPU syntax/dry-tested, not executed on H200.
  Final B runtime code is the local rerun code. No numerical/performance thresholds
  were changed after GPU plumbing. Original README and shared-spec hashes unchanged.

Local GPU: RTX4070 Ti SUPER, stages5/5, known desktop occupancy allowed locally;
these timings are NOT H200 estimates. The private pinned-image interpreter was
`/data/tmp/r29f-scratch/py`; local source vLLM was the extracted pinned image.

## Handoff rubric

1. Single top dir, source SHA256SUMS, executable run.sh --dry-run: MET.
2. Private SP, alignment fail-closed, no global install: MET in local adapter.
3. Outputs `/workspace/out/r31`, final PULL_SHA256SUMS after DONE: MET; tested
   on partial failure,293/293 hashes. Deadline300s with3s final-hash reserve;
   no H200 budget measurement, slow I/O may exceed reserve (README caveat).
4. Part A repaired fork/raw collector and frozen [7,11]/18-of20 logic: CPU-tested
   but scientific validity NOT MET; production SKIPS A as INVALID/BLOCKED.
   It cannot grade S7, reopen N1–N3, or falsify the mechanism.
5. Part B recorded D22/top6, three interleaved settings, all raw rows/stamps:
   MET in local plumbing; H200 classification pending.
6. Predeclared B split bounds/VERDICT and graph-tail/input-clamp caveats: MET.
7. Instrumented resource proof, source/build hashes and pre-H200 addendum: MET;
   actual node trace/resource compatibility still pending.
8. CPU dry +4070 plumbing: MET for delivered B; original A timestamp issue remains.
9. No serving changes/e2e claims/rental/co-author trailers: MET.

Production aggregate exit code is1 because A is deliberately INVALID, even if
B completes. Read `context/result.json` and `context.log` independently. This is
not a reason to retry A, relax gates, or destroy a node automatically.
