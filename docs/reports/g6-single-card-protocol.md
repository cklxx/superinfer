# G6: the single-card W4A8 smoke protocol, fixed before a card is rented

Gate G6 of `docs/checklist-w4a8-mpk.md`. The protocol lives in code, as `PROTOCOL` in
`superinfer/mpk/adapters/mirage/single_card.py`, and `tests/mpk/test_single_card.py::test_the_protocol_is_g6` pins
it. `scripts/smoke-w4a8.sh` runs it with nothing overridable. The bench (`scripts/bench-w4a8.sh`) runs the
single-card fixture and the eight-card release shard, with lengths overridable (see below).

## The protocol

| | |
|---|---|
| model | the G3 fixture: release layers 0, 1, 2, 3, 20, 21, 24, 25 (all six layer kinds) at the release widths and dtypes, 57.70 GiB, 57.56 GiB on the device |
| plan | `build_v41_graph(fixture config, seq_len=2048, max_new=256)`: 196 ops, bf16 activations, w4a8 weights |
| request | one, batch 1, 2048 prompt ids (`prompt_ids(vocab, 2048)`, seeded, the same every run), 256 tokens out |
| sampling | greedy (the graph ends in argmax), no EOS stop (the kernel's eos_token_id is -1) |
| warmup | 100 requests, the first one after the compile |
| measured | 3 requests |
| card | one SM90 card (H200), device 0. Anything else fails before the fixture is written |

## What the smoke prints

The first line is the protocol. Then one `REPORT {json}` line, also appended to `lab/runs/smoke-w4a8-*/report.jsonl`.
The last line is the verdict.

| field | meaning |
|---|---|
| `engine`, `runtime` | `mpk`, `mirage` (a CPU runtime fails the verdict) |
| `dtype`, `weights` | the plan's activation dtype `bf16` and weight format `w4a8` |
| `ttft_ms` | median over the 3 reps: from the launch to the first step at or past position 2048 |
| `itl_p50_ms`, `itl_p95_ms` | over all decode steps of the 3 reps. Time between two step observations, divided by the steps between them |
| `itl_resolution` | the share of decode steps observed one at a time. Near 1 means the ITL percentiles are per token |
| `decode_tok_s` | median of 255 / (end − TTFT) |
| `e2e_tok_s` | median of 256 / end |
| `peak_hbm_bytes` | the device's used memory after each rep (`cudaMemGetInfo`: weights, KV, workspace, context), max |
| `torch_peak_bytes` | `torch.cuda.max_memory_allocated`: the torch-allocated part |
| `first_ids` | the first 32 output ids of rep 0 |
| `deterministic`, `drift` | every one of the 103 outputs equals the first, or which ones differ |
| `load_s`, `warmup_s`, `commit`, `device` | for the record |

The same REPORT fields are produced by `single_card.report_metrics` for `base`, `spec_fixed` and
`spec_confidence`, identified by `mode` on each row. The executable bench currently runs `base` only.
The reporting helper accepts measured `VerificationStep` records separately from the engine contract:
raw confidences for verified drafts and the accepted prefix length, excluding correction/bonus tokens,
warmups and unverified proposals. Include zero-draft iterations. `verified_tokens` and `rejected_tokens`
are totals; `accepted_tokens_per_step` is `(verified_tokens - rejected_tokens) / verification_steps`.
`acceptance_rate_by_confidence_bucket` contains five raw-confidence buckets `[0,.2)`, `[.2,.4)`,
`[.4,.6)`, `[.6,.8)`, `[.8,1]`, each with verified, accepted and rejected token counts and
`acceptance_rate = accepted_tokens / verified_tokens` (null for an empty bucket). Base draft counts
and accepted tokens per step are zero. Spec rows require explicit verification records; an empty log
has null accepted tokens per step. Timings use the definitions above for each mode.

How the times are observed: the device runs a request as one persistent-kernel launch (prefill, then decode to
position 2303). While it runs, a host thread copies `step[0]` to pinned memory on a side stream and timestamps each
change (`wire.WiredKernel.generate(timeline=...)`). The copy uses a copy engine, and the kernel keeps every SM. The
poller is tested on the SM89 laptop card against a stream that advances the step (`test_the_step_poller_...`). It
has not run against the persistent kernel itself.

The memory budget, and why the first H200 run ran out (weights held twice after loading, plus about 1 GB leaked per
relaunch), are in `docs/reports/g6-single-card-memory.md`.

Whatever ends the run, the script's last line is a verdict: a crash, an out-of-memory line in the console, a signal,
a nonzero exit or a missing verdict each print `SMOKE-W4A8: FAIL <reason>` (`tests/mpk/test_smoke_script.py`).

Verdict, `SMOKE-W4A8: PASS ...` only when all of these hold:
- the runtime is mirage;
- all 3 outputs are 256 ids, every id is in the vocabulary, and all 103 outputs are identical;
- TTFT, both ITL percentiles, both rates and peak HBM were measured;
- 32 first ids were recorded.

Otherwise `SMOKE-W4A8: FAIL <the first of those that broke>`.

## On the node, in order

```
bash scripts/node-preflight.sh ~/.cache/superinfer/w4a8-fixture   # after the fixture exists; checks 7-8 are W4A8's
bash scripts/build-mirage-native.sh                                # only if check 3, 4 or 7 says so
bash scripts/smoke-w4a8.sh                                         # writes the fixture if absent, then the protocol
```

The first preflight before the fixture exists fails check 6/8 by design ("SKIPPED"/no config.json). The smoke
writes the fixture after its own device check, then preflight can be re-run against it.

## Budget

`W4A8_CAP_MIN` defaults to 90 minutes for the whole smoke. Reaching the cap is itself the verdict
(`SMOKE-W4A8: FAIL wall-clock cap ...`). The estimate behind the cap:

| step | estimate | basis |
|---|---|---|
| fixture write | ~8 min | measured locally: 4.2 GB in 33 s |
| upload | a few minutes | 57.7 GB |
| compile | ~1 min | measured locally: the 196-op plan builds sm_90a in 35 s |
| 103 requests | 4 to 16 min | 2304 steps each, at 1 to 4 ms per step. Not measured: the SIMT packed tasks' speed is unknown |

When the numbers are recorded, the card is destroyed (checklist rule).

## Rehearsed without the card (G5)

```
$ scripts/smoke-w4a8.sh --dry-run
SMOKE-W4A8: protocol {"batch": 1, "prompt": 16, "out": 8, "sampling": "greedy", "warmup": 2, "reps": 3, "first_ids": 8} (dry run: no device)
DRY map: 0 unmapped ops, 9283 packed tensors, packed refusal none; 57.56 GiB on the device, budget 0.85 x H200 111.62 GiB
DRY wiring: 196 ops resolve, unwired kinds none
REPORT {... every field above, runtime cpu ...}
SMOKE-W4A8: DRY-RUN PASS mpk/cpu bf16 activations, w4a8 weights, in 16 out 8: ttft ... ms, itl p50 ... / p95 ... ms, ...
```

The dry run uses DRY_PROTOCOL (in 16, out 8, 2 warmup, 3 reps) on a tiny W4A8 synthetic checkpoint on the CPU
runtime. The generate, timeline, statistics and verdict code are the device run's own. Only the generator differs:
host-timed CPU steps instead of the step poller.

## Not proven until an H200 runs it

- that the persistent kernel launches and decodes the fixture;
- that the step poller sees its steps;
- every number.

The fixture plan registers natively (196/196) and compiles to an sm_90a cubin (`wire --register-only <fixture
config> --packed --compile-to DIR`). The packed tasks match deepinfer's dequantise plus a BF16 GEMM on SM89
(task 1).

## Base bench: the two layouts

`export TMPDIR=/data/tmp` starts each command. The bench extends this same `REPORT` JSON schema and writes the
same `lab/runs/bench-w4a8-<stamp>-<sha7>/{console.txt,report.jsonl}` artifacts. It emits one REPORT line per layout:

- `(1,1,1)`: the G3 fixture (61.805 GB of mapped device weights, about 63 GB in use per the memory report), zero
  collectives and 0 collective ms per token;
- `(8,8,8)`: the 40-layer release cut from `tp_shards`, 81 allreduces per rank/token. Its collective estimate is
  `81 * 34.68 / 1000 = 2.80908 ms` per token, using the measured NCCL alpha from
  `alpha-measured-8xh200.md`. This is not measured Mirage/NVSHMEM time and is not added to measured ITL or TTFT.

The existing TTFT, ITL p50/p95, decode/e2e tok/s and peak HBM fields retain their meanings. Added fields are
`layout`, `cards`, `collective_count`, `collective_ms`, `collective_alpha_us` and the collective source. Target
header bytes distinguish the whole stored cut (`target_stored_bytes_per_card`, including omitted Engram tensors)
from mapped device weights (`target_mapped_weight_bytes_per_card`). Neither is reported as measured peak HBM.
The eight-card device report uses rank 0's step timeline, includes all ranks' metrics, and takes the largest peak
HBM of the eight cards, rather than their sum. MPI barriers align requests before the timed launches.

```bash
export TMPDIR=/data/tmp
PY=/path/to/venv/bin/python OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 scripts/bench-w4a8.sh --dry-run
```

The CPU dry-run checks both targets' headers and runs the same measurement/statistics/verdict path on tiny W4A8
synthetics: eight layers on one CPU runtime and forty layers on the eight-rank CPUGroupRuntime. Thus the latter
actually executes 81 collective ops per token. `dry_run=true`, `measurement_scope="tiny CPU synthetic"`, and
`peak_hbm_bytes=null` keep these timings separate from GPU results. The target device's Engram refusal is
preserved in `target_device_refusal`; a dry-run pass proves the harness, not complete device execution.

```bash
export TMPDIR=/data/tmp
scripts/bench-w4a8.sh --fixture ~/.cache/superinfer/w4a8-fixture --model /path/to/release
```

The device path needs one H200 for the fixture and eight visible H200s, `mpirun`, and `mpi4py` for the release cut.
The eight workers each load their rank's slices directly into fused buffers and wire one NVSHMEM PE. Engram is
still refused before upload/launch while its operations are missing. No GPU run is established by the CPU checks.
`--layout single|eight` selects one layout; the default is both. `--prompt`, `--out`, `--warmup` and `--reps` retain
the sweep controls. Invalid arguments, device/runtime errors, crashes, signals, timeouts and log setup failures
end with `BENCH-W4A8: FAIL <reason>` and a nonzero exit. All selected layouts must succeed for the final PASS.
