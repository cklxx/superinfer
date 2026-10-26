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


## Preflight/subset review: tested but held unmerged

Accepted code remains through `7277e13`; the concurrently created `f0b2d6d` only rewrites STATUS.
The reviewed preflight/subset candidate is `b7d3e5f50600cf641b40f167b43f890c65b289a7`, with parents `7277e13`
and worker `7a3c9ba`. It remains in `/data/tmp/lead3-supervisor/review-integration`, detached and clean.
**It was not fast-forwarded into lead3.** Its tested tree is `f1ab6c4b2e20169f749c5fb845f7507e3ecd2029`.

The supervisor resolved wired/dropped Engram metadata, blocked subset flags from authorizing wired Engram operations,
preserved the refusal for default dry and real runs, used exact header-derived capacity bytes, and corrected failure
cleanup to stop the server before waiting for its step log pipe. No assertion was removed and no skip added.
The CPU subset kept 16 layers, including layer 14, and the unchanged S3 request load; its copied CPU config used
`LAB_TIMEOUT_S=720` instead of the device configuration's three-minute estimate. Device configs were unchanged.

Personally run supervisor tests on the exact integration tree (both tails quoted in candidate merge commit):

```text
pytest tests/mpk -q
249 passed, 77 skipped, 2 warnings in 603.94s (0:10:03)
pytest -q -m portable
117 passed, 289 deselected, 2 warnings in 124.77s (0:02:04)
```

Logs: `/data/tmp/lead3-supervisor/final-mpk.log`, `final-portable.log`; focused guards passed 36 tests,
and post-launch cleanup/preflight passed 6. Skips are device checks; CPU results make no GPU correctness or performance claim.

Default refusal, run from the clean candidate with `RUNS=/data/tmp/lead3-supervisor/final-refusal-runs`:

```sh
export TMPDIR=/data/tmp
bash scripts/run-v41-mpk.sh --dry-run
```

```text
REFUSED: Engram layers 1,14 lookups not run; release tables 366.22 GiB, 45.78 GiB per rank over 8, 82.09 GiB of the 111.62 GiB budget, 29.52 GiB headroom per rank; use --drop-engram-layers for the named subset (dry run: device refusal audited)
STEP preflight exit=3 6s PASS (expected Engram refusal; no model loaded)
ledger: dry REFUSED 0 GPU-min
```

Actual script exit: 3. No checkpoint was generated/loaded. Log: `/data/tmp/lead3-supervisor/final-refusal.log`.
Session: `final-refusal-runs/v41-mpk-20261026T112442Z-b7d3e5f` under the evidence root.

Final subset attempt (same clean candidate and CPU/offline environment):

```sh
export TMPDIR=/data/tmp
export RUNS=/data/tmp/lead3-supervisor/final-subset-runs
export MPK_PORT=30931 DEEPINFER_PORT=30930
bash scripts/run-v41-mpk.sh --dry-run --drop-engram-layers
```

The synthetic checkpoint was generated locally: 16 tiny layers, 18 shards, 739 tensors, 70872448 stored bytes;
no checkpoint download. HTTP health returned 200 after about 10 s, the first response contained 32 IDs with
`finish_reason=length`, and blackbox passed 14/14. The plan and session both retained:

```text
ENGRAM-FREE SUBSET: layers 1,14 lookups not run
```

Plan metadata: `dropped_engram_layers=[1,14]`, `engram_layer_ids=[]`, and the exclusion line in
`unmodeled.engram_layer_ids`. Three of five S3 measurements finished, each with status `ok`, 256 output tokens
and finite outputs. The outer 720-second workload allowance expired before the remaining measurements.

```text
STEP mpk exit=1 824s FAIL
FAILED at step mpk: CPU rehearsal: same load, wall cap 12 min; no GPU spend
ledger: dry FAIL 0 GPU-min
SUBSET_EXIT=1
```

The logged failure text loses the timeout's specific cause and retains the cap announcement; no exact 124 exit code
was printed. The workload processes ended at the cap; the extra time includes health/HTTP checks and server shutdown.
Cleanup finished and the owned server PID 308901 no longer existed. Collected `run.jsonl`, MPK `summary.json` and
`comparison.txt` were **not created**, so their exclusion lines and a successful full rehearsal are not claimed.
Partial client measurements and the raw server log are retained. This is the second failed candidate CPU workload
attempt after the earlier three-minute failure/cleanup stall. **G6 candidate acceptance is escalated; no third attempt.**
The accepted baseline G6 evidence remains separately identified at `fe4580c`; it must not be presented as this run.

Artifacts under `/data/tmp/lead3-supervisor/`:

- `final-subset.log`
- `final-subset-runs/ledger.jsonl` (commit `b7d3e5f`, verdict FAIL, 0 GPU-min)
- `final-subset-runs/v41-mpk-20261026T112503Z-b7d3e5f/{session.log,plan.json,step-mpk.txt,cpu-s3_mpk.yaml}`
- `final-subset-runs/mpk-20261026T112503Z-b7d3e5f/{first.json,blackbox.txt,server.log}`
- `final-subset-runs/mpk-20261026T112503Z-b7d3e5f/lab/s3_mpk-20261026T112548Z-b7d3e5f/records.jsonl`
- `final-coverage.log`: 901/901, empty unwired/plan gaps, full Engram refusal.

The later worker commit `e50951f` restores four synthetic layers. It and subsequent worker edits are not merged,
and were not tested by the candidate's suite results. The supervisor's review disposition supersedes the prior
queued-review description above. The duplicate CX4 prompt and original CX2 review are preserved under queue
`superseded/` directories. Neither assigned worker was idle without a change for 30 minutes during this cycle.

## Concurrent ledger reconciliation

While the immutable candidate was running, another session committed `f0b2d6d` to lead3. Its historical H200 TMA
finding is retained: `docs/reports/h200-run-2026-10-26.md` shows unaligned bases for task type 155 on a four-layer
fixture. The current runtime enum identifies 155 as `TASK_LINEAR_SWAPAB_HOPPER`. The report was added by `9992496`
at 08:33 and has no tested revision. It therefore cannot be attributed to `7277e13`, created at 18:50, or establish
device status for today's full release. No new device execution took place in this CPU-only cycle.

The concurrent portable log `/data/tmp/gates4.log` confirms 114 passed, 281 deselected in 368.38 s. Its recorded
19:48 finish was later than the actual 19:32 file timestamp. `/data/tmp/gates6b.log` contained successful HTTP and
blackbox output when inspected, but no final script exit or collected run artifact. Those observations have not
been substituted for this supervisor's personally executed suite and baseline evidence. Existing CX1/CX3 dispatches,
remote refs and main history are preserved. This cycle performed no main merge or push.

The single full-release blocker remains Engram integration/device execution, including HC, SM90 gather/gate and
cross-rank `engram_nvshmem_get`. The CPU candidate's failed acceptance is a separate explicit review hold.
