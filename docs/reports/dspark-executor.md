# DSpark CPU verification executor

The executor now writes the observation contract consumed by `scripts/bench-dspark.sh`.
The branch originally lacked that bench; its shell, reducer, alpha transcription and CLI tests
were recovered from local commit `0edcf7f47ca28b9bd116b5ddf531a37d2faaa0bc` without merging
its older runtime code. The shared confidence buckets remain in `single_card.report_metrics`.

`superinfer/mpk/adapters/mirage/dspark_executor.py` runs the real CPU adapter: target layers,
three block-parallel draft layers with committed target-feature context, shared vocabulary
head, sequential Markov corrections and sigmoid confidence. Target verification uses the
strict first-mismatch prefix plus one correction/bonus, as
`runtime/tasks/speculative_decoding/target_verify_mtp.cuh` defines it. Budget clipping reserves
one output slot for that correction. Rejection rolls back logical history and KV visibility,
retains owned pages for overwrite and discards rejected target features before drafting again.

The eight-card layout is eight in-process CPU ranks. Each counted collective actually executes
a reduction across their values; participants do not multiply the charge. This CPU runtime
verifies target rows serially, and the draft block also reduces each row. Its counts therefore
differ from the proposed batched on-card plan. The step log includes capped draft work, even
when confidence selects a shorter verification prefix. Routing pairs and unique experts cover
target verification only, including its golden row, using the report's existing definitions.

Reproduce (no GPU or network installation):

```bash
export TMPDIR=/data/tmp
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
scripts/execute-dspark.sh --synthetic /data/tmp/cx3-dspark-fixture \
  --observations /data/tmp/cx3-dspark-observations.json \
  --host-timings /data/tmp/cx3-dspark-host.json
scripts/bench-dspark.sh --observations /data/tmp/cx3-dspark-observations.json
```

This uses a seeded reduced BF16 tensor checkpoint with three target layers, three draft
layers, top-6/16 target routing and top-3/16 draft routing. Its random drafter accepts zero
tokens on this prompt. These are executed counts, not release-model acceptance or performance.
The existing CPU decoder does not implement release HC/compressed attention; unsupported ops
and missing draft weights fail by name. The CPU confidence scheduling curve is measured once
and frozen under a checkpoint/prompt pairing hash. Reusing it keeps observations byte-identical.
Host measurements are optional separate artifacts; they do not enter the deterministic file.
The report identifies actual checkpoint storage: this fixture's tensors are BF16 even
though the graph's default W4A8 policy permits them. The committed-tree replay has the
same observation bytes (SHA256 `93304cfac9529d58ee2503bd3168ab1469f02e834a7ec921dc088924849b8b6e`).

| CPU ranks | Policy | Cap | Accepted/step | Acceptance | Expert-token pairs | Wasted pairs | Collectives/step | Collective ms/step at alpha |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | spec_fixed | 1 | 0 | 0 | 342 | 162 | 0 | 0.000000 |
| 1 | spec_fixed | 2 | 0 | 0 | 486 | 306 | 0 | 0.000000 |
| 1 | spec_fixed | 4 | 0 | 0 | 720 | 540 | 0 | 0.000000 |
| 1 | spec_fixed | 8 | 0 | 0 | 972 | 792 | 0 | 0.000000 |
| 1 | spec_confidence | 8 | 0 | 0 | 486 | 306 | 0 | 0.000000 |
| 8 | spec_fixed | 1 | 0 | 0 | 342 | 162 | 20.3 | 0.704004 |
| 8 | spec_fixed | 2 | 0 | 0 | 486 | 306 | 32.9 | 1.140972 |
| 8 | spec_fixed | 4 | 0 | 0 | 720 | 540 | 56 | 1.942080 |
| 8 | spec_fixed | 8 | 0 | 0 | 972 | 792 | 93.8 | 3.252984 |
| 8 | spec_confidence | 8 | 0 | 0 | 522 | 342 | 76.3 | 2.646084 |

`spec_unique_experts` contains the exact per-layer union for each step, separate from these
pair totals. For example, fixed k=1's first step has layer unions 10, 9 and 9 while its
three-layer pair count is 36. The alpha-folded collective ms are an accounting estimate
at the measured NCCL 34.68 us, not measured CPU or Mirage collective latency.

`duration_ms`, `spec_decode_ms`, `spec_ms_per_accepted_token` and device throughput remain
`n/a`. The required on-card step is the persistent DSpark logger recording CUDA-event full
iteration durations spanning draft/target/verify/commit, and launch-to-first-token TTFT.
A CPU host duration cannot fill a device field.

Before (`--dry-run --prompt 4 --out 11 --warmup 0 --reps 1`):

```text
DSPARK-BENCH: PASS mpk/cpu bf16 activations, w4a8 weights, fixed k=1,2,4,8 and variable cap=8 (measured-curve confidence policy), CPU rehearsal, alpha_us=34.68 read from report JSON, 1 cards accepted/step=n/a/n/a/n/a/n/a/n/a; 8 cards accepted/step=n/a/n/a/n/a/n/a/n/a; 1 cards base CPU ITL_p50=40.537 ms; 8 cards base CPU ITL_p50=81.783 ms, 1 card unsharded: 0 base collectives/token, 0.00000 ms at measured alpha; 8 cards (8, 8, 8): 81 base collectives/token, 2.80908 ms at measured alpha
```

After (`--observations /data/tmp/cx3-dspark-observations.json`, protocol inferred from file):

```text
DSPARK-BENCH: PASS mpk/cpu bf16 activations, bf16 weights, fixed k=1,2,4,8 and variable cap=8 (measured-curve confidence policy), recorded CPU verification steps, alpha_us=34.68 read from report JSON, 1 cards accepted/step=0/0/0/0/0; 8 cards accepted/step=0/0/0/0/0, 1 card unsharded: 0 base collectives/token, 0.00000 ms at measured alpha; 8 cards (8, 8, 8): 81 base collectives/token, 2.80908 ms at measured alpha
```

Black-box coverage in `tests/mpk/test_dspark_executor.py` invokes only the CLI and reads
observation/report files. It checks every cap and layout, prefix replay, base ID parity,
actual expert unions and pair accounting, confidence buckets and scheduling, exact output
budget, greedy tie-breaking, all-accepted bonus, byte determinism, rejected-row rollback
across the sliding window/page boundary, and refusal of corrupted observations. Zeroing
real checkpoint head tensors exercises known greedy ties and exact sigmoid(0)=0.5 without
replacing a runtime. The original reducer CLI tests also remain present.

Validation: executor black-box tests: **8 passed**; original CPU/runtime/group/bench checks:
**30 passed**. Native CPU planning checks: **4 passed**.

Full acceptance, with the existing CUDA 12 library made visible to the prebuilt native
extension (no installation, device allocation or GPU launch):

```bash
export TMPDIR=/data/tmp
source .venv/bin/activate
export LD_LIBRARY_PATH=/data/cache/superinfer/cuda-12.8/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -m pytest tests -q
```

Result: **440 passed, 98 skipped, 2 warnings in 485.02s (0:08:05)**.
The initial shell lacked `libcudart.so.12`; adding its existing cache directory resolved
four native metadata-planning import failures. The acceptance run used the final source.

## The observation (steps.json) contract

`dspark_bench.run` and `reduce_mode` read this file, and they define the contract. Every row below is a
`require(...)` in `superinfer/mpk/adapters/mirage/dspark_bench.py`. "CPU" means `runtime == "cpu"`, which
`dspark_executor.py` writes today. "Device" means anything else; nothing writes it yet.

Top level:

| field | CPU (dspark_executor) | device (required) |
|---|---|---|
| `engine` | `"mpk"` | `"mpk"` |
| `runtime` | `"cpu"` | `"mirage"` |
| `dtype` | `"bf16"` (activations) | `"bf16"` |
| `weights` | `"bf16"` or `"w4a8"`: the checkpoint's actual storage | `release_cut(8)["weights"]`, i.e. `"w4a8"` |
| `measured_on` | `"cpu"` | `"device"` |
| `protocol` | `asdict(Protocol)` of the run; the bench takes it as the default | must equal the requested protocol, default `single_card.PROTOCOL` (2048 in, 256 out, 100 warmup, 3 reps) |
| `config` | the checkpoint's `text_config`; supplies top-k, expert count and layer count | not read: the bench uses the release (top-k 6 of 384 experts, 40 target layers) |
| `layouts` | one row per requested `--layout`, each `{world, modes}` | the same; the default `--layout` is both 1 and 8 |
| `measurement_scope`, `duration_ms_note`, `checkpoint_sha256` | written | optional; copied into the report |

`layouts[].modes`: exactly the five `POLICIES`, each `{mode, draft_tokens, reps}`:
`spec_fixed` with k = 1, 2, 4, 8, and `spec_confidence` with cap 8. `reps` has `protocol.reps` entries.
Each rep has:

| field | unit | rule | CPU | device |
|---|---|---|---|---|
| `base_ids` | token ids | `protocol.out` long, equal to `output_ids` (paired greedy base) | `Executor.base` | the base engine on the same prompt |
| `output_ids` | token ids | `protocol.out` long; equals the concatenation of each step's committed prefix | the strict-verify loop | the device commit buffer |
| `ttft_ms` | ms | `null` on CPU; positive on device | `null` | launch to first token, CUDA event |
| `steps` | list | at least one; ends exactly at the output budget | `Executor.request` | the persistent on-card step log |

Each step:

| field | unit | rule |
|---|---|---|
| `draft_ids` | token ids | length L <= k; for fixed, L = min(k, remaining - 1); for confidence, L = min(`selected_length(confidences, curve)`, remaining - 1) |
| `target_ids` | token ids | L + 1: the target argmax at the golden row and at each draft row |
| `confidences` | probability in [0, 1] | exactly k values, the full capped draft block, not only the verified prefix |
| `accepted_tokens` | count | equals the first mismatch of `draft_ids` against `target_ids` (strict greedy, as in `target_verify_mtp.cuh`) |
| `duration_ms` | ms | CPU: `null` plus a non-empty `duration_ms_note`. Device: positive; one full draft/target/verify/commit iteration |
| `collectives` | count | executed allreduces in this iteration, target and draft. World 1: 0. Device world 8: at least `release_cut(8)["collectives"][0]` (81). CPU world 8: at least 2 x layers + 1 |
| `expert_ids` | expert ids | a key `"0"` .. `"<layers-1>"` for every target layer; each has L + 1 rows of top-k distinct ids below the expert count |
| `measured_step_ms_by_L` | ms | `spec_confidence` only: k + 1 positive durations, one per verify length 0..k |

What a device executor must emit, beyond what the CPU path already writes:
1. `runtime: "mirage"`, `measured_on: "device"`, `weights: "w4a8"`, and the G6 protocol, not the CPU one.
2. `ttft_ms` per rep and `duration_ms` per step, both measured with CUDA events on the card. A host timer does not
   count, and the CPU `duration_ms_note` must not appear.
3. `collectives` counted from the launched plan's allreduce tasks. On eight cards that is at least the 81 of the
   base cut.
4. `measured_step_ms_by_L` from device iterations at each forced length 0..k, the same calibration the CPU path does
   on the host (`--curve`).
5. `expert_ids` read back from the target's router top-k outputs, for all 40 layers.

Open: the release `text_config` has `dspark_block_size: 5`, but the sweep caps at 8 (`FIXED_K`, `VARIABLE_CAP`).
Rows 6..8 of an 8-row block are past the trained block. The CPU fixture sets its block size to 8, so it does not
show this.
