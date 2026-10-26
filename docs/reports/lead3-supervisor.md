# LEAD3 CPU supervisor cycle, 2026-10-26

All shell commands begin with `export TMPDIR=/data/tmp`. CPU execution only, existing Python 3.12 venv,
`SUPERINFER_RUN_GPU=0`; no rental, checkpoint download, dependency installation or merge into main.
Source tests run in immutable detached checkouts before integration, so continued worker edits do not change the revision tested.

## Baseline, fe4580c

```text
pytest tests/mpk -q
221 passed, 77 skipped, 2 warnings in 277.22s (0:04:37)
pytest -q -m portable
104 passed, 274 deselected, 2 warnings in 102.60s (0:01:42)
```

The release coverage command prints 901 ops, 901 wired, `unwired={}`, `plan_gaps={}` and the Engram refusal.
Unmodeled keys: `hc_mult`, `engram_layer_ids`, `quantization_config`, `candidate_topk_blocks`.
G2 has 0 NotImplementedError sites. G3 has no lowercase Python `mirage` hits outside the device adapter.
G4's Python `fake` scan has 0 hits. A whole tracked-file scan has 22 existing occurrences in vendored C++;
the old ledger's statement that the whole tracked tree had 0 was incorrect.
G5 exits 1 with four explicit refusals: CUDA 13.4, gcc 16, missing default Python and missing libz3.so.

Clean detached checkout: `/data/tmp/lead3-supervisor/review`.
CPU run: `RUNS=/data/tmp/lead3-supervisor/baseline-runs bash scripts/run-v41-mpk.sh --dry-run`.
Script exit 0; `/health` 200; blackbox 14 passed, 0 failed; ledger charges 0 GPU-min.
First HTTP response:

```json
{"request_id":"v41-mpk-first","output_ids":[2319,13571,18189,5224,3689,23066,17435,6102,17360,18993,7954,5390,4054,31789,25695,20653,4569,31658,14744,28983,24934,9963,13706,25033,26241,23222,14847,509,4927,5211,25305,16926],"finish_reason":"length"}
```

Run log `/data/tmp/lead3-supervisor/baseline-runs/mpk-20261026T102416Z-fe4580c/run.jsonl`
has 490125 bytes and 2895 records (`run`, `step`, `kernel`, `summary`).
The comparison ends `VERDICT: pending device`; these are CPU synthetic serving results, not release or H200 measurements.
Full logs: `/data/tmp/lead3-supervisor/baseline-{mpk,portable,run}.log`.

## Host-hash review and merge

Reviewed `cx-engram2` at `0a3c705`, then merged the pinned revision into `lead3` as `2c8ae2f`.
An independent harness executes the local DeepInfer `EngramLayout` and `NgramHashMapping` classes and the pinned
TileKernels 2.1.0 `make_offsets` and `engram_hash_ref` functions with CPU tensors. Three seeds (0, 1, 37), 1000 windows
each and image masks produce 36000 hash IDs, all exactly equal to the new implementation. This also checks primes,
multiplier generation and offsets independently. The harness initially needed future annotations enabled for the
AST-extracted class; after that harness correction it passed. No source fix was needed.

Supervisor validation at that immutable revision:

```text
pytest tests/mpk -q
223 passed, 77 skipped, 2 warnings in 291.33s (0:04:51)
pytest -q -m portable
106 passed, 274 deselected, 2 warnings in 101.36s (0:01:41)
```

Both tails are quoted in the merge commit. Logs: `/data/tmp/lead3-supervisor/hash-{mpk,portable}.log`.
No guard, test or device claim changed. The row gather and gate remain under worker implementation/review.

## CPU module review and merge

`cx-engram2` through `22d7c78` was tested in `/data/tmp/lead3-supervisor/review-engram` and merged as `0474f17`.
This includes `fdee8d4` (local BF16 gather), `3fb9ce6` (KV projection and gate) and `22d7c78` (adapter-specific validation).
The supplied module inputs are compressed n-gram windows and an HC trunk; the full decoder is not claimed.

```text
pytest tests/mpk -q
238 passed, 77 skipped, 2 warnings in 284.07s (0:04:44)
pytest -q -m portable
114 passed, 281 deselected, 2 warnings in 109.04s (0:01:49)
```

The pinned TileKernels CPU gate reference was independently executed at widths 8, 64 and 5120 with image masks.
Widths 8 and 64 were bit-identical (256 and 2048 values); width 5120 matched 163829 of 163840 values bit-for-bit,
with maximum difference 1 BF16 ulp. The ordinary loader and module dispatch are covered by the collision fixture.
G1 remains 901/901; G3 and Python fake scans remain 0. Full release wiring still refuses before device imports.
Logs: `/data/tmp/lead3-supervisor/engram-{mpk,portable}.log`.

Header-only release-cut arithmetic, measured at `0f4e3c2`: 984 ops and 81 collectives per rank; Engram table rows
384006168 + 384016682, 393227699200 bytes = 366.22 GiB total, 45.78 GiB per rank. Weight bytes give 36.32 GiB
per rank. Exact resident bytes round to 82.09 GiB, with budget 111.62 GiB and headroom 29.52 GiB. The brief's
82.10 GiB is the sum of already-rounded 45.78 and 36.32; it is not the rounding of the exact byte sum.

The preflight assignment moved externally to CX2 on branch `cx-runpreflight`, based on `0f4e3c2`. The supervisor
confirmed its process and branch, then held the duplicate pending CX4 prompt under `q-cx4/superseded/`; the prior
active CX4 entry completed normally. Concrete review corrections for default refusal and rounding are queued in
`q-cx2/01-supervisor-review.md`. No unrelated DSpark work was merged.
