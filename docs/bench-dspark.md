# DSpark bench

The CPU executor produces real DSpark verification observations for the bench. It runs
checkpoint tensors through `CPURuntime` or the eight-rank `CPUGroupRuntime`, including
three draft decoder layers, target features, the context projection, shared head, sequential
Markov correction and the learned sigmoid confidence head. Neither CLI discovers or launches a GPU.

```bash
export TMPDIR=/data/tmp
scripts/execute-dspark.sh --synthetic /data/tmp/dspark-fixture \
  --observations /data/tmp/dspark-steps.json --host-timings /data/tmp/dspark-host.json
scripts/bench-dspark.sh --observations /data/tmp/dspark-steps.json
```

`--synthetic DIR` creates a seeded, reduced tensor checkpoint once and reuses it. It has
three target layers (top-6 of 16 experts), three draft layers (top-3 of 16), and all draft
heads. It executes real CPU math. It does not establish release-model acceptance or speed:
the existing CPU decoder has a plain residual stream and window attention, without the
release HC/compressed-attention implementation. `--model DIR` uses an existing checkpoint;
unsupported CPU ops or missing draft tensors fail by name. BF16 context/Markov/confidence
heads are supported; packed context projections are refused explicitly.

The executor defaults to both layouts, fixed k=1,2,4,8 and confidence cap=8. Repeat
`--layout 1` / `--layout 8`, or select `--policy fixed --k 4` to emit one arm.
`--prompt-ids '[1,2,3,4]'` supplies actual prompt IDs; otherwise `--seed` produces IDs.
It also accepts `--prompt`, `--out`, `--warmup`, `--reps`. The bench infers the protocol
from CPU observations unless overridden; a conflicting override fails. A complete bench
requires all five policies for every requested layout.

Observations are byte-identical across repeated invocations with the same checkpoint,
prompt, caps and frozen scheduling profile. Device `duration_ms` and `ttft_ms` are null,
with an on-card measurement note. Optional host timings go in a separate file and never
stand in for device durations. Thus `spec_decode_ms`, `spec_ms_per_accepted_token` and
other device throughput fields remain `n/a` on CPU. The on-card persistent DSpark logger
must record CUDA-event durations spanning draft, target, verify and commit, plus TTFT.

Confidence scheduling measures a full CPU iteration for every L=0..8 on the same prompt
and cap, then freezes the curve in `MODEL/dspark-curve-<pairing-hash>.json`. `--curve FILE`
selects an explicit profile. The checkpoint tensor hash and prompt bind the profile;
changing either gets a separate default profile. Reuse that file when reproducing a
confidence run; recalibration changes a scheduling input and can change selected lengths.
Calibration, prefill and warmup work never enter the recorded per-step collective counts.

The executor applies the strict greedy target rule: accept the longest matching prefix,
then commit one target correction or bonus token. It caps L at remaining output minus one.
Rejected KV rows become invisible immediately; owned CPU pages stay available for overwrite
and return at request completion. Draft context contains committed target features only.
Every verification row records actual routed expert IDs before rollback, including rejected
rows. All confidence counts use `single_card.report_metrics`' existing five buckets.

For the CPU group, collectives count **executed row reductions**, including the capped
draft computation. Target verification is causal and serial on this runtime, so this is
not the proposed batched on-card collective schedule. Replicated Markov/confidence math
and the host assembly of vocab slices are local CPU work. No release 81/94 constant is
substituted for observed CPU counts. Count times measured NCCL alpha remains an accounting
estimate, explicitly labeled `spec_collective_time_source`.

`--dry-run` retains the original base-only rehearsal for comparison:

```bash
export TMPDIR=/data/tmp
scripts/bench-dspark.sh --dry-run
```

The default sweeps both layouts: one card, and the release (8,8,8) shard. Repeat `--layout 1`
or `--layout 8` to select layouts. The protocol uses `single_card.PROTOCOL`; the dry run uses
`single_card.DRY_PROTOCOL`. Override `--prompt`, `--out`, `--warmup`, `--reps` as in bench-w4a8.
Each run writes `console.txt` and one `report.jsonl` row per layout under
`lab/runs/bench-dspark-*` (`RUNS` overrides the parent). `--report FILE` overrides the JSONL
destination; `PY` selects the interpreter and `DSPARK_CAP_MIN` caps wall time.

Each layout's REPORT retains single_card's runtime, operands, protocol, world/cut and timing
fields. `base` contains its original CPU report, including any Engram refusal. Host timings
belong to that tiny packed synthetic checkpoint, not the release or DSpark. The eight-rank
synthetic's collective count is distinct from the release count. The release metadata check
counts the actual shard plans and requires 81 allreduces on every rank; the single-card count
is zero. Neither check establishes that the release can execute correctly on a device.

`spec_fixed` holds k=1,2,4,8 rows and `spec_confidence` holds the variable cap=8 row. Both use
single_card's shared `report_metrics`, including `mode`, `verification_steps`, `verified_tokens`,
`rejected_tokens`, `accepted_tokens_per_step`, confidence buckets and timing fields. Absent
observations stay JSON null and print `n/a`, with the on-card step required to fill them.

The variable policy is the batch-one rule from `docs/reports/dspark-fusion.md`, also described in `docs/reports/dspark-plan.md` section 4:
choose L maximizing `(1 + sum_j<=L product_i<=j confidence_i) / measured_step_ms[L]` for L=0..8.
The denominator includes draft, target verification, sampling and communication. Ties select
the shortest prefix. No analytical byte/time curve substitutes for the measured curve.
For fixed and variable policies alike, the final iteration caps L at remaining output minus
one so the correction/bonus fits. Warmups and prefill are excluded from step logs.

Alpha comes exclusively from `docs/reports/artifacts/alpha-measured-8xh200.json`. Its
34.68 us entry transcribes the measured 10,240-byte NCCL p50 table in
`docs/reports/alpha-measured-8xh200.md`; the CLI checks agreement with that table and prints
the alpha it actually used. Reproduce the transcription:

```bash
export TMPDIR=/data/tmp
python - <<'PY'
import json
from pathlib import Path
row = next(line for line in Path('docs/reports/alpha-measured-8xh200.md').read_text().splitlines()
           if line.startswith('| 500 back-to-back,'))
measured = float(row.split('|')[4].strip().strip('*'))
report = json.loads(Path('docs/reports/artifacts/alpha-measured-8xh200.json').read_text())
assert report['alpha_us'] == measured
print(json.dumps(report, indent=2))
PY
```

The 0 / 81 base counts folded at this alpha are derived costs, printed side by side. Actual
DSpark collectives must be logged: they can exceed the base count because drafting adds work.
Their count times the measured NCCL alpha is an accounting quantity, not measured Mirage
NVSHMEM time, a measured latency for larger verify payloads, or extra time to add to an
already measured iteration duration.

When the on-card DSpark step logger exists, record both layouts on the same checkpoint and
prompts, with the exact requested protocol, and reduce it without touching GPU internals:

```bash
export TMPDIR=/data/tmp
scripts/bench-dspark.sh --observations /path/to/device-steps.json
```

`--observations` takes raw evidence, not an alternative benchmark report schema:

```text
{
  engine: "mpk", runtime: "mirage" or "cpu", dtype: "bf16",
  weights: "w4a8" or "bf16", measured_on: "device" or "cpu",
  config: {num_hidden_layers, num_experts_per_tok, n_routed_experts, ...}, // CPU only
  protocol: {batch, prompt, out, sampling, warmup, reps, first_ids},
  layouts: [{
    world: 1 or 8,
    modes: [{
      mode: "spec_fixed" or "spec_confidence", draft_tokens: compiled cap,
      reps: [{
        base_ids: [all paired base output ids], output_ids: [all speculative output ids],
        ttft_ms: measured launch-to-first-token time (null on CPU),
        steps: [{
          draft_ids: [L scheduled proposal ids], target_ids: [L+1 target argmax ids],
          confidences: [cap raw conditional confidences], accepted_tokens: accepted prefix a,
          duration_ms: measured device iteration time (null on CPU),
          duration_ms_note: on-card measurement required (CPU only), collectives: actual global count,
          expert_ids: {"0": [[six expert ids per target row], ...], ... every target layer ...},
          measured_step_ms_by_L: [measured full-iteration times for L=0..cap, variable mode only]
        }]
      }]
    }]
  }]
}
```

All requested layouts and policies are required. Each rep must complete, have all output ids
equal to its paired base, and replay exactly from the strict greedy prefix plus correction
or bonus. Each target layer must supply q=1+L routing rows of distinct release top-k expert
ids in range (CPU dimensions come from its checkpoint config). No uniform-expert assumption is used. The counts cover target verification,
not the drafter's expert work:

| REPORT field | Count or measurement |
| --- | --- |
| `accepted_tokens_per_step` | Sum accepted drafts divided by measured decode steps; excludes bonus |
| `spec_tokens_per_step` | Committed output including correction/bonus divided by steps |
| `spec_acceptance_rate` | Accepted drafts / verified drafts; null for no verified drafts |
| `spec_expert_token_pairs` | Sum q × top-k over every target layer and step |
| `spec_wasted_expert_token_pairs` | Sum (L-a) × top-k over target layers and steps |
| `spec_unique_experts` | Exact unique expert count per layer per step; never summed across steps |
| `spec_steps` | Actual L, q, pairs, waste, per-layer union size and owner-rank pair counts per step |
| `spec_verify_len_hist`, `spec_by_k` | Measured L histogram and count/routing summaries grouped by actual L, including zero and budget-capped iterations |
| `spec_decode_ms` | Total measured decode iteration duration, excluding first token/prefill/warmup |
| `spec_ms_per_accepted_token` | Total decode ms / accepted drafts; null when none accepted |
| `spec_ms_per_committed_token` | Total decode ms / emitted decode tokens, including correction/bonus |
| `spec_collectives_per_step` | Actual collective count / steps (ranks are participants, not serial charges) |
| `spec_collective_ms_per_step` | Actual count × report alpha / steps / 1000 |
| `spec_collective_ms_per_accepted_token` | Actual count × report alpha / accepted drafts / 1000 |

For variable mode, use `spec_steps` and `spec_verify_len_hist` to group fan-out by actual L;
`draft_tokens` always means the compiled cap. Counts include the golden row in q and distinguish
it from verified draft count. Timings use the existing single_card convention: distribute each
iteration's time over its committed tokens, and exclude the first output from decode throughput.
The JSON carries alpha source provenance and hash. Imported records remain attributed to the
device; a CPU reducer does not reclassify their timings as host measurements.

Black-box tests invoke only the CLI and inspect stdout and the REPORT JSON. Small authored
observation files test the arithmetic and refusal paths; they are not measured benchmark results.

```bash
export TMPDIR=/data/tmp
source .venv/bin/activate
python -m pytest tests/mpk/test_bench_dspark.py tests/mpk/test_dspark_executor.py -q
```
