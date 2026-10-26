# Integrated records, 2026-10-27

The following dated snapshots preserve both capability lines. Historical statements describe their parent revisions.

## Lead3 snapshot, 2026-10-27 (d3deae5)

# Bench harness CPU dry-run, 2026-10-26

PASS on branch `cx-w4a8-bench`, harness commit `2e7ca231840b45aa5cecce2344c8cdce482ce9aa`.
The full default CPU protocol passed for both layouts. The eight-card layout reports **81 collectives per
rank/token**, agreeing with [the alpha report](alpha-measured-8xh200.md):
**81 x 34.68 us = 2.80908 ms = 2.809 ms rounded** of estimated collective time per token.
The single-card layout reports zero collectives and zero collective time.

## Exact dry-run command

Run from `/home/ckl/projects/superinfer-wt/CX1` at 2026-10-26 09:51:06 UTC:

```bash
export TMPDIR=/data/tmp
PY=/home/ckl/projects/superinfer/.venv/bin/python OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 scripts/bench-w4a8.sh --dry-run
```

Exit status: **0**. Artifacts: `lab/runs/bench-w4a8-20261026T095106Z-2e7ca23/console.txt` and `report.jsonl` (ignored local artifacts).
The complete console, including both verbatim `REPORT` lines, follows. Temporary synthetic model directories
are removed after each layout; their paths are retained exactly as printed.

```text
DRY 1 card(s): plan: 173 ops, activations bf16, weights w4a8, 0.00 GiB
DRY 1 card(s): loaded 627 tensors in 0.0s on cpu
DRY 1 card(s): warmup: 2 requests in 2.4s
DRY 1 card(s): rep 0: 8 ids, ttft 830.84 ms, 8 step observations
DRY 1 card(s): rep 1: 8 ids, ttft 853.552 ms, 8 step observations
DRY 1 card(s): rep 2: 8 ids, ttft 832.137 ms, 8 step observations
REPORT {"protocol": {"batch": 1, "prompt": 16, "out": 8, "sampling": "greedy", "warmup": 2, "reps": 3, "first_ids": 8}, "engine": "mpk", "runtime": "cpu", "dtype": "bf16", "weights": "w4a8", "layout": [1, 1, 1], "cards": 1, "dry_run": true, "commit": "2e7ca231840b45aa5cecce2344c8cdce482ce9aa", "ttft_ms": 832.137, "itl_p50_ms": 52.082, "itl_p95_ms": 53.238, "decode_tok_s": 19.21, "e2e_tok_s": 6.68, "peak_hbm_bytes": null, "collective_count": 0, "collective_ms": 0.0, "target": "G3 fixture (~63 GB in use)", "target_mapped_weight_bytes_per_card": 61804632576, "target_stored_bytes_per_card": 61953914048, "target_device_refusal": "MPK wiring: Engram refused: no wired n-gram hash producer or row gather, and no SM90 engram_gate task; multi-card Engram additionally needs the unimplemented engram_nvshmem_get capability (NVSHMEM with peer-connected GPUs; design target 8xH200)", "collective_alpha_us": 34.68, "collective_time_source": "NCCL alpha estimate per token; not measured Mirage time", "collective_alpha_source": "docs/reports/alpha-measured-8xh200.md", "peak_hbm_scope": "max per card", "model": "/data/tmp/bench-w4a8-1-hd4dy9h8/tiny", "fixture": null, "device": "cpu", "ttft_ms_reps": [830.84, 853.552, 832.137], "itl_resolution": 1.0, "torch_peak_bytes": null, "first_ids": [162, 165, 71, 45, 63, 200, 145, 147], "out_lengths": [8, 8, 8], "deterministic": true, "drift": [], "out_of_vocab": [], "load_s": 0.0, "warmup_s": 2.4, "status": "dry-run", "measurement_scope": "tiny CPU synthetic"}
DRY 8 card(s): plan: 845 ops, activations bf16, weights w4a8, 0.01 GiB
DRY 8 card(s): loaded 3123 tensors in 0.3s on cpu
DRY 8 card(s): warmup: 2 requests in 26.6s
DRY 8 card(s): rep 0: 8 ids, ttft 9171.038 ms, 8 step observations
DRY 8 card(s): rep 1: 8 ids, ttft 9124.588 ms, 8 step observations
DRY 8 card(s): rep 2: 8 ids, ttft 9220.247 ms, 8 step observations
REPORT {"protocol": {"batch": 1, "prompt": 16, "out": 8, "sampling": "greedy", "warmup": 2, "reps": 3, "first_ids": 8}, "engine": "mpk", "runtime": "cpu", "dtype": "bf16", "weights": "w4a8", "layout": [8, 8, 8], "cards": 8, "dry_run": true, "commit": "2e7ca231840b45aa5cecce2344c8cdce482ce9aa", "ttft_ms": 9171.038, "itl_p50_ms": 578.744, "itl_p95_ms": 586.238, "decode_tok_s": 1.73, "e2e_tok_s": 0.6, "peak_hbm_bytes": null, "collective_count": 81, "collective_ms": 2.80908, "target": "release (8,8,8) shard", "target_mapped_weight_bytes_per_card": 38994460928, "target_stored_bytes_per_card": 64776101896, "target_device_refusal": "MPK wiring: Engram refused: no wired n-gram hash producer or row gather, and no SM90 engram_gate task; multi-card Engram additionally needs the unimplemented engram_nvshmem_get capability (NVSHMEM with peer-connected GPUs; design target 8xH200)", "collective_alpha_us": 34.68, "collective_time_source": "NCCL alpha estimate per token; not measured Mirage time", "collective_alpha_source": "docs/reports/alpha-measured-8xh200.md", "peak_hbm_scope": "max per card", "model": "/data/tmp/bench-w4a8-8-oxmo8qbg/tiny", "fixture": null, "device": "cpu", "ttft_ms_reps": [9171.038, 9124.588, 9220.247], "itl_resolution": 1.0, "torch_peak_bytes": null, "first_ids": [69, 43, 102, 7, 144, 212, 212, 7], "out_lengths": [8, 8, 8], "deterministic": true, "drift": [], "out_of_vocab": [], "load_s": 0.3, "warmup_s": 26.6, "status": "dry-run", "measurement_scope": "tiny CPU synthetic"}
BENCH-W4A8: DRY-RUN PASS layouts (1, 1, 1), (8, 8, 8)
```

The console above is the verbatim record of `2e7ca23`. Two things print differently today. Since `ffb0643` the
verdict line puts the summary of the layout it describes before the layout list, naming that layout:

```text
BENCH-W4A8: DRY-RUN PASS mpk/cpu bf16 activations, w4a8 weights, in 16 out 8: ttft ... ms, ... ids [...] [layout (8, 8, 8)]; layouts (1, 1, 1), (8, 8, 8)
```

`summary()` reads the last layout's REPORT, so the numbers belong to (8, 8, 8), not to both. And since the
dry-run merge (`dry_run(protocol, world=)`), target and measurement diagnostics for named bench layouts
carry the prefix `[N card(s)]`, and the target's plan
checks (`DRY <target>:`, `DRY map:`, `DRY wiring:`, `DRY register:`) print before the measurement. The REPORT
rows retain the metrics and target values shown above, with lead3's additional world, collective and timing-scope fields.

These timings measure tiny CPU synthetics using the real generation, statistics, and verdict path. The
40-layer CPU group executes the shard's 81 collective ops per token. The `collective_ms` field is the measured
NCCL alpha multiplied by the plan count; it is separate from CPU ITL and is not added to it. No GPU was used,
`peak_hbm_bytes` is null, and Mirage/NVSHMEM latency remains unmeasured. Both target headers retain their
Engram device refusal in `target_device_refusal`; this pass establishes the harness on CPU.

## Independent release-shard accounting

Exact command (exit **0**):

```bash
export TMPDIR=/data/tmp
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/ckl/projects/superinfer/.venv/bin/python - <<'PY'
from collections import Counter
from superinfer.mpk.adapters.mirage import single_card as sc
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders.tp_shard import tp_shards
index = weights.release_index()
plan = build_v41_graph(index.config, seq_len=sc.PROTOCOL.prompt, max_new=sc.PROTOCOL.out)
alpha = sc.measured_alpha()
for shard in tp_shards(plan, 8, config=index.config):
    ops = Counter(op.name for op in shard.allreduces)
    after = Counter(shard.plan.ops[i - 1].name for i, op in enumerate(shard.plan.ops) if op.name == 'allreduce')
    assert ops == {'allreduce': 80, 'argmax_allreduce': 1}, ops
    assert after == {'o_proj': 40, 'moe_combine': 40}, after
    count = sum(ops.values())
    print(f'rank {shard.rank}: {count} collectives/token; ops={dict(ops)}; allreduce_after={dict(after)}; unimplemented_engram_gathers={len(shard.gathers)}; {count} x {alpha:.2f} us = {count * alpha / 1000:.5f} ms ({count * alpha / 1000:.3f} ms rounded)')
PY
```

Output:

```text
rank 0: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
rank 1: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
rank 2: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
rank 3: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
rank 4: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
rank 5: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
rank 6: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
rank 7: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
```

Every rank counts 40 `allreduce` ops after `o_proj`, 40 after `moe_combine`, and one `argmax_allreduce`.
`argmax_pack` and `argmax_unpack` are local operations. Counts are per rank/token; the eight ranks participate
in the same 81 collective invocations. The two Engram gathers are metadata for unimplemented operations and
are excluded from the plan count; their device refusal remains explicit. There is no disagreement with 81
for the current serving shard.

## Refusal checks

`tp_shards` also runs `check_tp_shards` before returning the cuts. The integration retains the six post-validation
regression cases and their harness guards below, and the device model must still have the release config's layer
count and W4A8 weights.

Added six regression cases in [test_bench_w4a8.py](../../tests/mpk/test_bench_w4a8.py). Each changes the real
rank-7 shard after builder validation, leaving ranks 0 through 6 at 81. Removing `argmax_allreduce` gives 80;
appending another gives 82. This exercises the harness's own guards, including its check of every rank.

| Guard | Injected rank-7 counts | Required outcome verified |
| --- | --- | --- |
| Target headers (`target_plan`; formerly `bench_plan`) | 80, 82 | CLI returns 1, REPORT status is `fail`, reason includes the per-rank counts and expected 81, final verdict is `BENCH-W4A8: FAIL`, measurement never starts |
| Tiny CPU measurement plan (`dry_run`; formerly `bench_cpu`) | 80, 82 | CLI returns 1, REPORT status is `fail`, reason includes `CPU measurement` and the per-rank counts, final verdict is `BENCH-W4A8: FAIL`, measurement never starts |
| Supplied device model (`bench_eight`) | 80, 82 | `Refused` before wiring or MPI launch; no GPU is accessed in the test |

The existing guards already refuse these mismatches; no production-code change was needed. The tests also
retain the positive shell dry-run assertions for `collective_count=81`, `collective_alpha_us=34.68`, and
`collective_ms=2.80908` and the release-shard test for 80 stream allreduces plus one argmax allreduce.

Exact validation command:

```bash
export TMPDIR=/data/tmp
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/ckl/projects/superinfer/.venv/bin/python -m pytest -q tests/mpk/test_bench_w4a8.py tests/mpk/test_tp_shard.py
```

Exit status: **0**.

```text
............................                                             [100%]
28 passed in 30.09s
```


## Main snapshot, 2026-10-27 (e8f0e67)

# Bench harness CPU dry-run, 2026-10-26

PASS on branch `cx-w4a8-bench`, harness commit `2e7ca231840b45aa5cecce2344c8cdce482ce9aa`.
The full default CPU protocol passed for both layouts. The eight-card layout reports **81 collectives per
rank/token**, agreeing with [the alpha report](alpha-measured-8xh200.md):
**81 x 34.68 us = 2.80908 ms = 2.809 ms rounded** of estimated collective time per token.
The single-card layout reports zero collectives and zero collective time.

## Exact dry-run command

Run from `/home/ckl/projects/superinfer-wt/CX1` at 2026-10-26 09:51:06 UTC:

```bash
export TMPDIR=/data/tmp
PY=/home/ckl/projects/superinfer/.venv/bin/python OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 scripts/bench-w4a8.sh --dry-run
```

Exit status: **0**. Artifacts: `lab/runs/bench-w4a8-20261026T095106Z-2e7ca23/console.txt` and `report.jsonl` (ignored local artifacts).
The complete console, including both verbatim `REPORT` lines, follows. Temporary synthetic model directories
are removed after each layout; their paths are retained exactly as printed.

```text
DRY 1 card(s): plan: 173 ops, activations bf16, weights w4a8, 0.00 GiB
DRY 1 card(s): loaded 627 tensors in 0.0s on cpu
DRY 1 card(s): warmup: 2 requests in 2.4s
DRY 1 card(s): rep 0: 8 ids, ttft 830.84 ms, 8 step observations
DRY 1 card(s): rep 1: 8 ids, ttft 853.552 ms, 8 step observations
DRY 1 card(s): rep 2: 8 ids, ttft 832.137 ms, 8 step observations
REPORT {"protocol": {"batch": 1, "prompt": 16, "out": 8, "sampling": "greedy", "warmup": 2, "reps": 3, "first_ids": 8}, "engine": "mpk", "runtime": "cpu", "dtype": "bf16", "weights": "w4a8", "layout": [1, 1, 1], "cards": 1, "dry_run": true, "commit": "2e7ca231840b45aa5cecce2344c8cdce482ce9aa", "ttft_ms": 832.137, "itl_p50_ms": 52.082, "itl_p95_ms": 53.238, "decode_tok_s": 19.21, "e2e_tok_s": 6.68, "peak_hbm_bytes": null, "collective_count": 0, "collective_ms": 0.0, "target": "G3 fixture (~63 GB in use)", "target_mapped_weight_bytes_per_card": 61804632576, "target_stored_bytes_per_card": 61953914048, "target_device_refusal": "MPK wiring: Engram refused: no wired n-gram hash producer or row gather, and no SM90 engram_gate task; multi-card Engram additionally needs the unimplemented engram_nvshmem_get capability (NVSHMEM with peer-connected GPUs; design target 8xH200)", "collective_alpha_us": 34.68, "collective_time_source": "NCCL alpha estimate per token; not measured Mirage time", "collective_alpha_source": "docs/reports/alpha-measured-8xh200.md", "peak_hbm_scope": "max per card", "model": "/data/tmp/bench-w4a8-1-hd4dy9h8/tiny", "fixture": null, "device": "cpu", "ttft_ms_reps": [830.84, 853.552, 832.137], "itl_resolution": 1.0, "torch_peak_bytes": null, "first_ids": [162, 165, 71, 45, 63, 200, 145, 147], "out_lengths": [8, 8, 8], "deterministic": true, "drift": [], "out_of_vocab": [], "load_s": 0.0, "warmup_s": 2.4, "status": "dry-run", "measurement_scope": "tiny CPU synthetic"}
DRY 8 card(s): plan: 845 ops, activations bf16, weights w4a8, 0.01 GiB
DRY 8 card(s): loaded 3123 tensors in 0.3s on cpu
DRY 8 card(s): warmup: 2 requests in 26.6s
DRY 8 card(s): rep 0: 8 ids, ttft 9171.038 ms, 8 step observations
DRY 8 card(s): rep 1: 8 ids, ttft 9124.588 ms, 8 step observations
DRY 8 card(s): rep 2: 8 ids, ttft 9220.247 ms, 8 step observations
REPORT {"protocol": {"batch": 1, "prompt": 16, "out": 8, "sampling": "greedy", "warmup": 2, "reps": 3, "first_ids": 8}, "engine": "mpk", "runtime": "cpu", "dtype": "bf16", "weights": "w4a8", "layout": [8, 8, 8], "cards": 8, "dry_run": true, "commit": "2e7ca231840b45aa5cecce2344c8cdce482ce9aa", "ttft_ms": 9171.038, "itl_p50_ms": 578.744, "itl_p95_ms": 586.238, "decode_tok_s": 1.73, "e2e_tok_s": 0.6, "peak_hbm_bytes": null, "collective_count": 81, "collective_ms": 2.80908, "target": "release (8,8,8) shard", "target_mapped_weight_bytes_per_card": 38994460928, "target_stored_bytes_per_card": 64776101896, "target_device_refusal": "MPK wiring: Engram refused: no wired n-gram hash producer or row gather, and no SM90 engram_gate task; multi-card Engram additionally needs the unimplemented engram_nvshmem_get capability (NVSHMEM with peer-connected GPUs; design target 8xH200)", "collective_alpha_us": 34.68, "collective_time_source": "NCCL alpha estimate per token; not measured Mirage time", "collective_alpha_source": "docs/reports/alpha-measured-8xh200.md", "peak_hbm_scope": "max per card", "model": "/data/tmp/bench-w4a8-8-oxmo8qbg/tiny", "fixture": null, "device": "cpu", "ttft_ms_reps": [9171.038, 9124.588, 9220.247], "itl_resolution": 1.0, "torch_peak_bytes": null, "first_ids": [69, 43, 102, 7, 144, 212, 212, 7], "out_lengths": [8, 8, 8], "deterministic": true, "drift": [], "out_of_vocab": [], "load_s": 0.3, "warmup_s": 26.6, "status": "dry-run", "measurement_scope": "tiny CPU synthetic"}
BENCH-W4A8: DRY-RUN PASS layouts (1, 1, 1), (8, 8, 8)
```

The console above is the verbatim record of `2e7ca23`. Two things print differently today. Since `ffb0643` the
verdict line puts the summary of the layout it describes before the layout list, naming that layout:

```text
BENCH-W4A8: DRY-RUN PASS mpk/cpu bf16 activations, w4a8 weights, in 16 out 8: ttft ... ms, ... ids [...] [layout (8, 8, 8)]; layouts (1, 1, 1), (8, 8, 8)
```

`summary()` reads the last layout's REPORT, so the numbers belong to (8, 8, 8), not to both. And since the
dry-run merge (`target_plan(world)` and `dry_run(protocol, world=)`), each console line is prefixed
`[N card(s)]` and the target's checks (`DRY fixture:` or `DRY release cut:`, `DRY map:`, `DRY wiring:`,
`DRY engram:`, `DRY register:`) print before the measurement. The REPORT rows keep the keys, order and
non-timing values shown above.

These timings measure tiny CPU synthetics using the real generation, statistics, and verdict path. The
40-layer CPU group executes the shard's 81 collective ops per token. The `collective_ms` field is the measured
NCCL alpha multiplied by the plan count; it is separate from CPU ITL and is not added to it. No GPU was used,
`peak_hbm_bytes` is null, and Mirage/NVSHMEM latency remains unmeasured. Both target headers retain their
Engram device refusal in `target_device_refusal`; this pass establishes the harness on CPU.

## Independent release-shard accounting

Exact command (exit **0**):

```bash
export TMPDIR=/data/tmp
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/ckl/projects/superinfer/.venv/bin/python - <<'PY'
from collections import Counter
from superinfer.mpk.adapters.mirage import single_card as sc
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders.tp_shard import tp_shards
index = weights.release_index()
plan = build_v41_graph(index.config, seq_len=sc.PROTOCOL.prompt, max_new=sc.PROTOCOL.out)
alpha = sc.measured_alpha()
for shard in tp_shards(plan, 8, config=index.config):
    ops = Counter(op.name for op in shard.allreduces)
    after = Counter(shard.plan.ops[i - 1].name for i, op in enumerate(shard.plan.ops) if op.name == 'allreduce')
    assert ops == {'allreduce': 80, 'argmax_allreduce': 1}, ops
    assert after == {'o_proj': 40, 'moe_combine': 40}, after
    count = sum(ops.values())
    print(f'rank {shard.rank}: {count} collectives/token; ops={dict(ops)}; allreduce_after={dict(after)}; unimplemented_engram_gathers={len(shard.gathers)}; {count} x {alpha:.2f} us = {count * alpha / 1000:.5f} ms ({count * alpha / 1000:.3f} ms rounded)')
PY
```

Output:

```text
rank 0: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
rank 1: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
rank 2: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
rank 3: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
rank 4: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
rank 5: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
rank 6: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
rank 7: 81 collectives/token; ops={'allreduce': 80, 'argmax_allreduce': 1}; allreduce_after={'o_proj': 40, 'moe_combine': 40}; unimplemented_engram_gathers=2; 81 x 34.68 us = 2.80908 ms (2.809 ms rounded)
```

Every rank counts 40 `allreduce` ops after `o_proj`, 40 after `moe_combine`, and one `argmax_allreduce`.
`argmax_pack` and `argmax_unpack` are local operations. Counts are per rank/token; the eight ranks participate
in the same 81 collective invocations. The two Engram gathers are metadata for unimplemented operations and
are excluded from the plan count; their device refusal remains explicit. There is no disagreement with 81
for the current serving shard.

## Refusal checks

The bench no longer re-checks the collective count. `tp_shards` runs `check_tp_shards`
(`superinfer/mpk/builders/tp_shard.py`), which raises `ShardError` unless every rank has one allreduce per
`o_proj` and per `moe_combine` plus the argmax one. The REPORT's `collective_count` is that checked count,
`len(shards[0].allreduces)`. The three literal-81 copies (then in `bench_plan`, `bench_cpu` and `bench_eight`; the first two
are now `target_plan` and `dry_run`) and the six tests that corrupted rank 7 *after* `check_tp_shards` ran were deleted
(the 2026-10-26 audit, §2.2). `bench_eight` keeps one guard: the supplied model must have the release config's
layer count and W4A8 weights. `tests/mpk/test_tp_shard.py` covers the count itself.
