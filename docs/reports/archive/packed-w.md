# packed-w — the MPK loader keeps FP8/FP4 packed per rank instead of widening to BF16

Task: unblock the 8-card memory blocker. Widening every weight to BF16 materialises 1102.93 GB, which is
137.87 GB per card split eight ways (the refusal at `weights.py:283` on main). Branch `packed-w` from main `776daba`,
with `lead3` merged in at the supervisor's direction (see "Design decision"). Not merged into main. The 510 GB checkpoint
was not downloaded: every release-width number below comes from header-only synthetic checkpoints.

## The two numbers

**Peak host bytes, packed vs BF16 load.** Measured on CPU with the tiny synthetic checkpoint (4 layers, 64 experts, seed 0).
Each load runs in a fresh process, and its peak RSS (VmHWM) is reset through `clear_refs` just before the load:

| load | peak host bytes | resident weight bytes |
|---|---|---|
| BF16 (`--quant widened`), 1 rank | **133,083,136** (133.08 MB) | 86,252,672 |
| packed (`--quant packed`), 1 rank | **73,306,112** (73.31 MB) | 48,177,344 |

**Release width, per card**: the default plan (40 layers, 384 experts), cut by `shard_plan(plan, 8)` into pipeline shards of 5 layers each:

| | all weights | largest shard |
|---|---|---|
| BF16 | 1103.05 GB | 138.88 GB |
| packed | 298.19 GB | **38.27 GB** (under the 0.85 × 141 GB = 119.85 GB budget) |

The 46,400 packed tensors are the count `docs/checkpoint-v41.md` reports for the real index. The compressor and indexer
weights, whose release dtype that page doesn't list, are counted at BF16, so 38.27 GB is an upper bound.

**Id stream unchanged.** Five prompts, 8 greedy tokens each. The sha256 over every logits row is `b0e86778e05551a2…` in all six
cases: BF16 and packed, on 1 rank, on 2 pipeline ranks and on 8 pipeline ranks (one process per rank). The logits are
bit-identical, not just the ids, because every packed value is exact in BF16 and the operand tile equals the widened rows.

Per-rank peak host bytes on the tiny checkpoint:
- **2 ranks:** at most 69.31 MB BF16 vs 49.40 MB packed per rank.
- **8 ranks:** the largest ranks are the ones holding the embedding or the head. Those are BF16 in both checkpoints, so the
  maximum doesn't drop (40.32 MB BF16 vs 40.93 MB packed). The layer ranks halve, from about 34.4 MB to 17.6 MB.

At release width the embedding is 1.3 GB against about 37 GB of layers per shard, which is why the shard table above is
the number that decides the blocker.

Commands (CPU, about 2 minutes):

```sh
for q in packed widened; do .venv/bin/python -m superinfer.mpk.builders.weights --synthetic /tmp/pw/$q --layers 4 --tiny --experts 64 --quant $q; done
.venv/bin/python -m superinfer.mpk.builders.packed_measure --packed /tmp/pw/packed --widened /tmp/pw/widened --ranks 2 8
.venv/bin/python -m superinfer.mpk.builders.packed_measure --release-bytes --ranks 8
```

## What changed

- **`builders/packed.py`** (torch-free) holds the release formats and the refusals.
  - `fp8_block32` is E4M3 codes plus one F8_E8M0 scale per 32×32 block. `fp4_row32` is E2M1 pairs, low nibble first, plus one
    scale per 32 values of a row. Both are checked bit-identical against deepinfer's `dequantize_checkpoint_weight`.
  - `PackedLayoutError` names the tensor that can't stay packed: no scale, wrong code dtype, wrong scale grid, ragged
    columns, mixed formats in one fused weight, a block straddling two fused tensors, a NaN scale byte or E4M3 code, or an
    op that doesn't read the weight as a GEMM operand.
- **`builders/packed_weight.py`**: `PackedWeight` keeps codes and scales exactly as stored. `rows(a, b[, expert])` returns
  one BF16 operand tile and nothing else.
- **`builders/weights.py`**:
  - `map_parameters(..., packed_weights=True)` keeps narrow tensors packed with their scales; the engine uses it.
  - `fuse_weights` returns a `PackedWeight` for packed groups and never widens them.
  - `--synthetic --quant packed|widened` writes the release layout, or its exact BF16 widening, from the same draws.
- **CPU adapter**: each GEMM dequantises 256-row tiles, and only the selected routed experts are dequantised. Packed
  bytes are uploaded as `uint8`.
- **Per rank**: a pipeline rank (`lead3`'s `shard_plan` and `--mpk-pipeline-ranks`) maps only `shard.plan`, so other ranks' tensors
  are streamed past and never copied. Each rank reports `resident_param_bytes`, `resident_weight_bytes` and its own
  `peak_host_bytes`.
- **Mirage adapter**: refuses packed weights by name, naming the op, the tensor and the SM90 task. Its tasks read BF16
  operands, and widening is exactly what this branch avoids.
- **Measurement**: `builders/packed_measure.py`.

## Design decision

packed-w first split ranks as expert parallelism inside one process. `lead3` (the lead's integration branch, not main)
already had pipeline shards with one process per rank. With packed weights a pipeline shard is 38.27 GB, while the
expert split was 45.51 GB (it replicates the non-expert weights). The supervisor chose to merge `lead3` and keep only
pipeline shards, so `for_rank`/`join` were deleted before the merge commit `939ce88`.

## Tests

`tests/mpk/test_packed.py` has 6 tests:
- the codecs against deepinfer (all-zero block, every negative E2M1);
- every refusal branch, matched by tensor name;
- a map-time refusal for a packed tensor that a non-GEMM op reads;
- bit-identical logits for BF16 vs packed, on 1 rank and on 2 pipeline-rank processes, with fewer resident bytes;
- peak host bytes packed below BF16;
- the Mirage refusal message.

A nibble-order mutation in `PackedWeight.rows` fails three of them. Line coverage (stdlib `trace`; pytest-cov isn't
installed and I didn't install into the shared venv) is 100% for `packed.py` and `packed_weight.py`.
`packed_measure.py` shows 20% because its loads run in child processes the tracer doesn't follow.
`test_missing_checkpoint`'s fp8 case now expects the named missing-scale refusal instead of "narrower than the plan".

Gate on `5ec9284`:
- `pytest -q tests`: 130 passed, 73 skipped (every skip needs a device);
- `pytest -m portable tests`: 55 passed;
- `grep -rni fake superinfer/ tests/ --include=*.py`: 0.

## Open, and what needs a device

- **The device-side packed operand path doesn't exist.** The owned SM90 tasks (`linear_swapAB_hopper`,
  `moe_linear_swapAB_hopper`) load BF16 operands, so on a card the Mirage adapter refuses packed weights by name. Lifting
  that needs those operand loads to read E4M3/E2M1 tiles plus their UE8M0 scales and dequantise in shared memory. That is
  CUDA work that can't be verified without an SM90 card, so it isn't attempted here. Once written, the check is
  `CUDA_VISIBLE_DEVICES=0 SUPERINFER_RUN_GPU=1 .venv/bin/python -m pytest -q tests/mpk` on an H200. Then compare the
  device logits with the CPU adapter's on the same packed tiny checkpoint, which must be bit-identical up to GEMM accumulation order.
- **Mirage still refuses plan shards** (`lead3`'s "Mirage refuses shards"), so the 8-card run also needs that.
- **Release figure is computed, not measured on the real checkpoint.** 38.27 GB per shard comes from release-width headers
  with the release dtype table. The only real checkpoint fact used is its tensor list, through `docs/checkpoint-v41.md`.
