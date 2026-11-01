# Run 30 r29f evidence

Original output files, **not raw timelines**. The executed harness discarded raw CUPTI events and warp samples; no such rows can be recovered from these JSON summaries.

- `run30/`: unmodified files pulled from `/data/tmp/run30/pull/out/out/r29f/`, including the original `PULL_SHA256SUMS`. `run.log` records 208 seconds and both scripts rc0. The scientific flush verdict is INVALID.
- `run29a/`: original `sweep.log`, `result.json` from `/data/tmp/run29a/pull/out/out/slice-moe-ring/`; original `d_sweep.py` from the run-29a batch source, for comparison of timing/route generation.
- `harness/`: exact executed `run.sh`, `flush_ab.py`, `w13_stamps.py`, and source `SHA256SUMS`, extracted from `si-gemm-r29f-v3.tgz` (SHA256 `49c19708ac00867e7b10c41540ed2f7612046edd20056931f17c639aa9d829fc`). The original manifest also lists README/default-stack, which are not duplicated here. These copies intentionally preserve the lost-raw-data defect; future source fixes are not the code that produced this run.
- `SHA256SUMS`: checksums of the preserved evidence above.

From this directory:

```bash
sha256sum -c SHA256SUMS
(cd run30 && sha256sum -c PULL_SHA256SUMS)
```

[Report](../../r29f-run30-2026-11-02.md). Units in the JSON are microseconds, except source parsing/stamp inputs explicitly labeled ns. Block min/max is not a confidence interval. CUPTI duration and stamp span come from separate passes.
