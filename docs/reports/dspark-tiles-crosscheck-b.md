# DSpark tiles: post-commit cross-check by worker B

Worker B committed its independent report as `c5134d9` before reading worker A's
`9c10abb:docs/reports/dspark-tiles-worker-a.md`. This supplement records the subsequent comparison; it does
not relabel the independent calculations as jointly derived. The main decisions agree: include W2, deduplicate
weights across target rows, use active-M packed consumption, choose 64×128 among the requested prospective
tiles, and keep replicated routing under the stipulated collective-latency model.

The most useful correction is to **include the tensor-sharded shared expert in the all-to-all comparison**.
The original B communication tables count routed vector payloads only. Their byte counts must not be used as
the complete MoE exchange. The corrected shared-inclusive table is below.

Every supplementary number is produced by these CPU commands. As in the independent report, the default
reproducer still regenerates its original tables separately.

```bash
export TMPDIR=/data/tmp; python3 the cross-check derivation (kept outside the repo, /home/ckl/agents/analysis/) --postcommit
export TMPDIR=/data/tmp; python3 the cross-check derivation (kept outside the repo, /home/ckl/agents/analysis/) --postcommit --check-report
export TMPDIR=/data/tmp; python3 the cross-check derivation (kept outside the repo, /home/ckl/agents/analysis/) --check-report
export TMPDIR=/data/tmp; CUDA_VISIBLE_DEVICES='' SUPERINFER_RUN_GPU=0 /home/ckl/projects/superinfer/.venv/bin/python -m pytest -q tests/mpk/test_dspark_tiles_crosscheck_b.py tests/mpk/test_moe_grid.py
export TMPDIR=/data/tmp; git show 9c10abb:docs/reports/dspark-tiles-worker-a.md
```

## Shared-inclusive communication

The existing layout splits the shared expert across all ranks and includes each rank's shared partial in its
MoE sum (`superinfer/mpk/builders/tp_shard.py:160`, `:171`, `:183`). A rank with no selected routed expert
still contributes a shared partial. A home-only all-to-all return must collect those contributions too.
The new CPU test explicitly exercises a route with every selected expert on the home rank, while all other
ranks still return shared partials.

Retain the original vector-payload convention: bytes sent across the node, excluding protocol, IDs, counts,
and routing-weight metadata. Start with the current path's replicated layer input. For `C=2Hk`, the
pairwise dispatch sends `q(P-1)C/P`. In the return phase each remote rank first combines its routed outputs
with its shared partial and sends **one vector for each target token**, for `(P-1)C` bytes. Owner-coalesced
dispatch sends `[expected remote owner count]*C` instead; shared-inclusive return is unchanged. Restoring the
combined state to the replicated next layer adds another `(P-1)C` broadcast.

<!-- generated:shared_return -->
| k | dispatch B | shared+routed owner return B | fused total B | coalesced total B | fused + restore B | coalesced + restore B |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 53,760.00 | 71,680.00 | 125,440.00 | 111,371.22 | 197,120.00 | 183,051.22 |
| 2 | 107,520.00 | 143,360.00 | 250,880.00 | 222,742.43 | 394,240.00 | 366,102.43 |
| 4 | 215,040.00 | 286,720.00 | 501,760.00 | 445,484.87 | 788,480.00 | 732,204.87 |
| 8 | 430,080.00 | 573,440.00 | 1,003,520.00 | 890,969.74 | 1,576,960.00 | 1,464,409.74 |
<!-- end:shared_return -->

Worker A's corresponding totals also include token/slot metadata, so its figures are slightly larger. The
vector payloads above reproduce the same shared-return logic. Both the pairwise and coalesced restored
totals exceed the independent report's ring-reference allreduce traffic. Thus even the common-bandwidth
ring proxy has **no crossover** for a comparable replicated output contract. The actual NVLS physical-byte
law and A2A latency remain unmeasured; this is not a fabric benchmark. The original home-rank bottleneck
observation also remains applicable.

The shared-inclusive home-only variant needs two collective phases; restoring replication needs another.
The reconciliation table prints their alpha-only costs. This strengthens the original preference for the
existing replicated-routing sum. It also removes the need to infer a crossover from average routed-only
bytes that do not represent the full layer.

## Reconcile tile resources, task scopes, and block reservation

Expected iid and distinct-top-k unique counts, per-rank pairs/unions, and both actual packed GEMM grids
agree for every requested length. The reports' SMEM numbers differ because B originally printed the
data-plus-barrier lower bound and A included alignment. Starting from B's lower bound, round storage up to
its alignment and add worst-case alignment headroom for the external buffer:

<!-- generated:alignment -->
| tile | B data+barrier lower bound B | aligned storage + headroom B |
| --- | --- | --- |
| 64x128 | 196800 | 196991 |
| 64x256 | 327872 | 328063 |
| 128x128 | 262336 | 262527 |
| 128x256 | 393408 | 393599 |
<!-- end:alignment -->

The aligned screen agrees exactly with A and makes the same feasibility decision. Storage alignment is
declared in `superinfer/mpk/adapters/mirage/runtime/tasks/hopper/moe_linear_swapAB_hopper.cuh:58`; external
alignment is at `:239`. None of these prospective shapes becomes a selectable packed GEMM by passing this
screen. Native registration and the BF16 descriptor remain fixed as documented in the independent report.

The default total-task difference is exactly the per-token MoE normalization tasks that B counts and A leaves
outside its MoE task scope. Both agree on routed W13/W2 registration. B's normalization grid is set in
`superinfer/mpk/adapters/mirage/wire.py:341`.

<!-- generated:task_scope -->
| k | A MoE tasks (normalization excluded) | B MoE tasks (normalization included) |
| --- | --- | --- |
| 1 | 651 | 652 |
| 2 | 721 | 723 |
| 4 | 849 | 853 |
| 8 | 1105 | 1113 |
<!-- end:task_scope -->

The one-pass byte ledgers likewise have different boundaries: A explicitly includes routing map/mask
boundaries, while B explicitly charges the preceding MoE norm and omits scratch-map traffic. Neither ledger
is a physical HBM measurement. Their complete-expert union bytes match; their small activation-ledger
differences should not be presented as a disagreement about expert occupancy or packed weight size.

For variable lengths, B's fixed maximum-row slabs are safe but over-reserve row capacity. A's bounded compact
arena is a better space policy when a device-side prefix sum is already being produced. Refine the practical
recommendation to **reserve q*kmax total row slots, then refill expert span offsets and actual rows each
layer**, without allocation on the critical path. Correlated routes merely change span sizes, not the total
capacity. The repeated-expert and disjoint-expert CPU tests both fill the same bounded arena safely.

For comparison using B's own row format, keep FP32 routing weights alongside token/slot IDs. Place the BF16
regions in separate contiguous arrays and align the metadata array. The reconciliation table prints this
compact arena versus B's fixed-slab pool, plus single-card and mean-EP unused capacity at maximum length.
Directory/count/prefix storage is additional; neither arena figure includes that directory. There is still
maximum-length allocation slack at short k, but unused rows need neither transfer nor arithmetic.

Finally, a contiguous whole-expert weight record requires **new pointer tables or explicit expert strides**.
The current kernel indexes separate dense code/scale expert arrays
(`superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_packed_linear_hopper.cuh:242`). Passing interleaved
whole-expert records to the current API unchanged would use the wrong expert offsets. This implementation
gap is separate from prefetch completion events and active-M reuse.

<!-- generated:reconciliation -->
| quantity | value |
| --- | --- |
| B independent commit / A compared commit | c5134d9 / 9c10abb |
| B row B: activations / descriptors+weight | 34,304 / 12 |
| CSR row capacity / bytes / fixed-slab pool bytes | 48 / 1,647,232 / 13,178,880 |
| CSR saves B over B's fixed-slab pool | 11,531,648 |
| non-MoE fixed weight B, after excluding already-counted MoE norms | 7,112,259,008 |
| MoE norm inventory B already counted in original report | 409,600 |
| token embedding B / Engram gathered B per target token | 10,240 / 12,672 |
| optional all-layer full-window+top-k KV B per target token | 13,516,800 |
| CSR unused B at kmax: single card / EP rank mean | 64 / 1,441,336.0 |
| two-phase / replication-restored alpha us | 69.36 / 104.04 |
<!-- end:reconciliation -->

## Whole-target inventory scenario, recomputed from the checkpoint headers

The independent report deliberately quantified the MoE stack and declined to infer total execution time.
For a fuller conditional byte model, the supplement independently enumerates the checkpoint header table:
include immutable target attention/index/compression/HC/Engram-projection/head operands, expand FP8 scales
to row scales, and exclude MoE weights, the MoE norm already charged in B's ledger, MTP, and embedding tables.
The resulting other-weight total is printed above. Adding the already-counted MoE norms reproduces A's
inventory sum; they must not be charged twice when extending B's original model.

Add one BF16 token-embedding row per position. For an explicit Engram lookup scenario, assume
`len(engram_layer_ids)*(engram_max_ngram_size-1)*engram_n_heads` row lookups per target token, each with
`engram_head_dim` FP8 codes and its row-scale bytes. These quantities come from the config and the Engram
row shapes in `tests/server/models/checkpoints/deepseek_v4_1/tensors.tsv:53`; this is a lookup assumption,
not a measured hash/cache trace. FP8 scale expansion follows
`superinfer/mpk/builders/packed_weight.py:79`.

The optional KV scenario charges every layer a full window plus full index-top-k records for every target
row. It is a conservative hypothetical saturated scenario, not the actual access pattern of layers with
compression disabled. A record has `head_dim + head_dim/32` bytes
(`superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_kv_common_hopper.cuh:53`). The table supplies results
both before and after adding that scenario:

<!-- generated:target_inventory -->
| k | MoEs+other weights+lookups B | HBM us | optional KV B | including optional KV, HBM us |
| --- | --- | --- | --- | --- |
| 1 | 13,260,461,760.00 | 4911.282 | 13,516,800 | 4916.288 |
| 2 | 17,720,590,272.00 | 6563.182 | 27,033,600 | 6573.194 |
| 4 | 26,433,729,283.50 | 9790.270 | 54,067,200 | 9810.295 |
| 8 | 43,061,310,612.80 | 15948.634 | 108,134,400 | 15988.683 |
<!-- end:target_inventory -->

These are **one-pass inventory scenarios divided by the stipulated HBM bandwidth**, not end-to-end
verification times. They may include inherited or unused weights that an optimized schedule can avoid;
attention/HC activations, full index scans, caching, arithmetic, synchronization, offload transport and DSpark
proposer/acceptance work remain separate. Engram and a complete causal verification graph are not supplied
by this arithmetic. The single-card residency limitation from the independent report still applies.

Both the independent tables and this supplement have CPU consistency checks. No device execution or GPU
performance claim is added by the cross-check.

Post-comparison acceptance: **57 CPU tests passed**, both report-table checks passed, and Ruff passed for
the arithmetic script and its test file.
