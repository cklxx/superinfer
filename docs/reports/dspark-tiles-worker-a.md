# DSpark verification tiles — worker A, independent analysis

Baseline: `cx-ranks`, `4c61137`. CPU only.
The initial independent numbers were committed as `9c10abb11485aa79f44148b3b8d63bdfe4619cc5` before
reading worker B. The current ledger includes the correction described in
`dspark-tiles-worker-a-crosscheck.md`: remove a duplicated shared read and include MoE normalization.
The numbers were checked against the CPU router and the real
Python packed-task registration methods with the native core replaced by a recorder.

Recommendation: keep expert weights resident on their EP owner; route the whole verify batch together;
refill a compact expert/token directory at each actual draft length; keep replicated routing and the existing
sum allreduce. Of the requested **prospective grouped GEMM** shapes, choose **64×128** under the pinned
eight-stage shared-memory model. For the **existing packed SIMT task**, that means considering 128 output
columns per task, without allocating or computing 64 token rows. This is a conservative feasibility choice,
not a measured speed ranking. The runtime's existing adaptive row count remains the deployable default.

Two distinctions matter: a complete expert includes the down projection, and logical grouped tiles are not
the task graph currently registered. Merely adding a prefetch cannot provide grouped weight reuse.

## Reproduce and validate

Every command here is CPU-only and starts by setting TMPDIR. No installation is needed; this existing
Python environment contains NumPy, pytest and CPU PyTorch. The arithmetic CLI, except its optional sampler,
uses only the standard library.

```bash
export TMPDIR=/data/tmp
/home/ckl/projects/superinfer/.venv/bin/python the tile derivation (kept outside the repo, /home/ckl/agents/analysis/)
```

```bash
export TMPDIR=/data/tmp
OPENBLAS_NUM_THREADS=1 /home/ckl/projects/superinfer/.venv/bin/python the tile derivation (kept outside the repo, /home/ckl/agents/analysis/) --sample --trials 20000 --seed 20261026
```

```bash
export TMPDIR=/data/tmp
OPENBLAS_NUM_THREADS=1 /home/ckl/projects/superinfer/.venv/bin/python -m pytest -q tests/mpk/test_dspark_tiles_worker_a.py
```

```bash
export TMPDIR=/data/tmp
/home/ckl/projects/superinfer/.venv/bin/python the tile derivation (kept outside the repo, /home/ckl/agents/analysis/) --check-report docs/reports/dspark-tiles-worker-a.md
```

All quantitative tables are generated verbatim by the first command and checked by the last. The sampler's
complete output is committed as `docs/reports/dspark-tiles-worker-a-sample.json`; the test regenerates it.
Thus sampling is repeatable, not a trace of the real model. The source checkout contains checkpoint headers,
not target router weights and DSpark hidden states. The CPU-oracle test feeds independent synthetic logits
through `builders.v41_moe.route_tokens` using an identity router of reduced hidden width; it also compares the
resulting routing matrix and expert mask to the proposed block plan. This checks the routing interface, not
real-model route correlations or acceptance rates.

Source-path abbreviations: `wire.py` and `runtime/...` are under `superinfer/mpk/adapters/mirage/`;
`tasks/...` and `include/...` are under that runtime directory; `builders/...` is under `superinfer/mpk/`.

The alpha report named by the brief, `docs/reports/alpha-measured-8xh200.md`, is absent here. Its alpha is
therefore a **brief-supplied input**, not a measurement independently recovered in this analysis.

## 1. Pairs, unique experts, and the EP distribution

Here k means exactly k target verification rows, as the brief's pair formula specifies. If a serving API also
verifies an anchor or bonus row, substitute its actual target-row count everywhere; accepted draft length does
not reduce work already performed for rejected rows.

With independent, uniform expert draws **with replacement**, the requested occupancy arithmetic is:

```
pairs(k) = Q k
U_iid(k) = E [1 - ((E-1)/E)^(Q k)]
U_iid(1), U_iid(2), U_iid(4), U_iid(8): substitute Qk = 6, 12, 24, 48
```

A real token's top-six set has distinct expert IDs: the CPU implementation selects a slice of argsort
(`superinfer/mpk/builders/v41_moe.py:602`). My main model is independent tokens, each uniformly choosing a
six-element subset. It gives:

```
U(k) = E [1 - (1-Q/E)^k]
U(1), U(2), U(4), U(8): substitute k = 1, 2, 4, 8
E[local pairs] = Q k / P
E[local unique] = U(k) / P
Pr(no local pairs) = [C(E-E/P,Q) / C(E,Q)]^k
Pr(M_e=m) = C(k,m) (Q/E)^m (1-Q/E)^(k-m)
Pr(local pairs = j) = coefficient of z^j in
  [sum_h C(E/P,h) C(E-E/P,Q-h) / C(E,Q) * z^h]^k
```

The with-replacement model permits the same expert twice within one token, so it slightly understates the
unique count even at the shortest draft. Tables print both instead of quietly substituting one for the other.
The within-token owner loads are hypergeometric, not independent balls.

The seeded sample also reports the maximum owner load. Synchronisation waits for that maximum, not the
mean card. In particular, its `max_unique` and `max_pairs` fields must be used for critical-path bandwidth
estimates across cards. Repeated expert sets and routes concentrated on one owner are deterministic tests,
so the policy's capacity does not rely on uniform routing.

## 2. What can actually be prefetched

For gate/up, the brief's formula is correct:

```
W13 = (2 I H)/2 + (2 I H)/32
W2  = (I H)/2 + (I H)/32
X   = W13 + W2
per-card expected union: U(k) * W13/P, or U(k) * X/P for the complete MoE
```

The missing W2 is explicit in `tests/server/models/checkpoints/deepseek_v4_1/tensors.tsv:19` and `:20`;
gate and up are `:17`–`:18` and `:21`–`:22`. The builder likewise emits both expert projections
(`superinfer/mpk/builders/deepseek_v4_1.py:631`, `:636`). The prefetch table prints both interpretations.
Shared experts are FP8 in the headers (`tensors.tsv:26`), unlike routed experts; runtime row-scale expansion
in `superinfer/mpk/builders/packed_weight.py:79` increases their operand bytes. Both stored and expanded
shared sizes are printed. I use the expanded size in the runtime bandwidth model.

**Order and dependency:** first compute the target layer's router for all verification rows. Deduplicate IDs,
filter by owner, and group token/slot descriptors by expert. Start the first W13 tiles in increasing expert ID
and column order; overlap them with the independently runnable shared-expert branch and routing bookkeeping.
Stream subsequent W13 tiles while processing previous tiles. Fetch each W2 tile while W13/activation work
runs, then combine routed outputs with the shared partial before the layer allreduce. Prefer tiles needed
soonest if a dependency-based schedule is available; increasing IDs alone is a deterministic fallback.

Exact future-layer target routes are not known before target hidden states exist. DSpark proposer routes
are not an exact prefetch oracle. A pre-verify union based on proposer routes is speculative: it needs miss
handling and may read extra experts. No formula here assumes that information is available early.

The full expert pool should already reside in the owner's HBM. The printed union is weight consumption,
not mandatory PCIe or NVLink migration on every verify. If using an offload tier, the owner needs a bounded,
asynchronous transfer queue, residency map, completion dependencies, and misses that block only the consumers.
A transfer is hidden only if independent work lasts at least its transfer time, its destination remains live,
and it does not contend for the same limiting HBM/interconnect bandwidth. HBM weight bytes remain in the
bandwidth budget even when latency is overlapped. A whole-layer expert union is not assumed to fit in cache.

**Runtime gap:** `_moe_packed` immediately registers the consuming tasks
(`superinfer/mpk/adapters/mirage/wire.py:419`–`:430`); its layer API accepts codes/scales/routing/mask,
not a prefetch handle (`runtime/persistent_kernel.py:2548`–`:2571`). No union-driven expert-data prefetch call
exists on this path. `prefetch_tma_descriptor` in `tasks/hopper/linear_swapAB_hopper.cuh:218` fetches a
**descriptor**, not expert weights. Proposed `prefetch_expert_blocks(layer, ids, destination, completion)`
and an expert-pointer/stride interface are missing; this is a proposed API, not an available runtime call.

## 3. Tile shape, padding, task count, and runtime feasibility

For each expert let M_e be its routed token count. W13 has N=2I, K=H; W2 has N=H, K=I.
For each candidate:

```
useful W13 tiles = sum_e ceil(M_e/B_M) * ceil(2I/B_N)
useful W2  tiles = sum_e ceil(M_e/B_M) * ceil(H/B_N)
padding waste = 1 - sum_e M_e / [B_M * sum_e ceil(M_e/B_M)]
```

For all requested lengths, an active expert uses a single M tile. The printed M=1 waste is a **padded output
work fraction**, the useful interpretation of “lane waste” for a tensor-core tile. It is not a claim that the
same fraction of CUDA lanes is idle. All N dimensions divide both requested column widths exactly.
The same tiles/expert apply for every k; the number of active experts, not the per-expert M grid, mostly grows.

The pinned runtime constraints and resulting statuses are:

- `runtime/include/mirage/persistent_kernel/runtime_header.h:33`–`:36`, `:42`–`:43`, `:55`–`:59`: subtract
  reserved worker storage from online/offline dynamic shared memory. The table prints both non-Grace budgets.
  `:83`–`:86` caps descriptor inputs/outputs and worker count; worker count is **not** a cap on registered tasks.
- `tasks/hopper/moe_linear_swapAB_hopper.cuh:95`, `:113`, `:118`, `:196`–`:237` establish eight pipeline stages,
  a warpgroup, K tiles, and A/B staging. Storage fields and barriers are at `:58`–`:64`, with alignment at
  `:239`–`:243`. The table's **prospective BF16** storage screen is
  `round_up(stages * B_K * (B_M+B_N) * sizeof(BF16) + three barrier arrays, alignment) + alignment headroom`.
  It gives a necessary budget check, not a compile result for a new grouped kernel. Larger shapes need a
  different stage count/layout; this screen does not apply to the packed SIMT task.
- The legacy BF16 MoE registration pins its MMA to **output columns × tokens**, rather than the question's
  tokens × output columns: `mirage@63af900000d8928a885f7af7889a3448621e18a9:src/kernel/task_register.cc:3664`–`:3668`
  fixes expert strides, the MMA dimensions and stage count. Its header also fixes its output atom and copy
  layout (`tasks/hopper/moe_linear_swapAB_hopper.cuh:312`–`:319`, `:335`–`:342`). None of the four requested
  logical grouped shapes is a selectable implementation of that legacy task.
- The actual MXFP4 path is SIMT: `tasks/hopper/v41_packed_linear_hopper.cuh:49` requires warp-multiple blocks
  and uses no shared memory; `:114` requires whole row-scale groups. The Python contract checks contiguous
  uint8 code/scale rows (`runtime/persistent_kernel.py:2520`–`:2529`), whole output-column splits and local
  expert ranges (`:2557`–`:2567`). The native patch records five inputs and one output
  (`scripts/mirage-native-patches/0004-v41-sm90-packed-operand-tasks.patch:149`), within the descriptor limits.
  Current wiring uses its defined block (`wire.py:52`). **All four shapes are unsupported as literal packed
  M×N GEMM tiles.** Their N widths can instead be legal `ROWS` choices; B_M is absent from this API.

Thus **64×128 is the only candidate passing the unchanged eight-stage BF16 storage screen**, and has less
padding than the 128-row choices. Its per-expert column tile count is printed alongside the factor-of-two
saving a 256-wide shape would offer. That saving is not proof of lower latency: it trades away parallelism,
increases per-task register work, and needs changed staging in a tensor-core implementation. A future
low-M kernel should predicate/gather actual rows and dequantize each weight group once across them.

Current task registration is static, not U tasks constructed by a host after routing. For the packed path,
`wire.py:425`–`:430` chooses stride=min(experts,Qk) and adaptive rows, and registers the entire grid. The
`_packed_rows` divisor rule is `wire.py:320`–`:324`. The table prints those actual default grids; each
registers grid.x×grid.y tasks even if some expert slots are unused or off-card.

For a proposed 128-column policy, W13 registers `Qk * ceil(2I/128)` tasks and W2 registers
`Qk * ceil(H/128)`. These remain the same per EP rank: the packed kernel writes zeros for nonlocal experts
(`tasks/hopper/v41_packed_linear_hopper.cuh:224`–`:239`). A compact local-only task queue could reduce that
count, but requires a new scheduler/output-zeroing contract. The CPU test drives both the default and proposed
column grids through the **real** packed layer methods; it does not compile device code or establish occupancy.

For the upstream pin, this command reproduces the cited native registration constants without consulting
any worker's analysis:

```bash
export TMPDIR=/data/tmp
git -C /home/ckl/projects/mirage-mpk show 63af900000d8928a885f7af7889a3448621e18a9:src/kernel/task_register.cc | nl -ba | sed -n '3663,3674p'
```

## 4. One card: complete MoE step and whole-target accounting

The MoE tables include routed W13 **and W2**, shared W13 and W2, router gate/bias, routed and shared
activation work, MoE normalization, the shared W2 residual, and final weighted combine. Shapes come from
`builders/deepseek_v4_1.py:604`, `:618`–`:642`; normalization tasks are wired at `adapters/mirage/wire.py:341`.
Combine's column/token splitting is `adapters/mirage/wire.py:471`–`:480`;
activation task splitting is `:453`–`:456` and `:394`–`:398`. The table distinguishes the proposed policy from
the current adaptive task grids and includes all these MoE tasks, not just GEMMs.

The logical tensor-boundary byte arithmetic is:

```
A_routed = Qk * (6H + 12I + sizeof(fp32 route weight))
A_shared = k * (10H + 12I)
A_norm = 4Hk
A_router = k * (2H + 16E + 4Q) + 12(E+1)
B_grouped = U(k)*X + shared_expanded + router_weights_and_bias + 2H + A_routed+A_shared+A_router+A_norm
B_pair_loop = Qk*X + shared_expanded + router_weights_and_bias + 2H + A_routed+A_shared+A_router+A_norm
T_HBM_us = B / BW_bytes_per_us
```

A_routed counts input read, gate/up write, activation read/write, down input/output, combine input and weight.
A_shared counts the shared GEMM/activation path plus residual input, shared-combine input and combined
output, each once. A_norm counts input read and normalized-output write; its BF16 weight contributes 2H.
A_router counts gate input, logits write/read, routing matrix write and both expert-stage reads, top-k-weight
write, and mask write and both reads. It counts each logical operand boundary once, without every thread's
duplicate source request.

The **union model requires a new reuse-aware loop**. Today's packed MoE puts the token loop outside row-dot
(`tasks/hopper/v41_packed_linear_hopper.cuh:228`–`:245`), whose group function loads codes and scales on each
call (`:117`–`:120`). Consequently, Qk*X is its code/scale source-request volume before cache reuse. Neither
that source-request count nor the smaller union is a measured HBM byte counter. Input data is also reread
across output rows, with actual HBM traffic depending on caching. The times are ideal bandwidth estimates;
SIMT dequantization, compute, scheduling, barriers, spills and extra activation traffic can dominate them.

Tasks for the fixed-column policy are: routed GEMMs plus shared GEMMs at that same width, shared activation, normalization,
router GEMM/top-k, one expert-activation task per routed slot, and combine column tasks per token. The default
instead gives each shared packed projection its adaptive grid. The test derives helper-dependent counts from
the wiring rather than assuming the two policies have the same shared task count.

The whole-target table adds all non-MoE immutable target weights in the tensor inventory, with expanded FP8
scales, once per batch; token embedding rows; and Engram lookup rows under the existing design's lookup
assumption. The helper `fixed_target_weights()` prints the exact inventory sum. This is an explicit
**weight-inventory model**, not an optimized execution trace: unused/inherited projections may be avoidable,
and cache reuse may eliminate some reads. The optional saturated-KV column assumes every layer reads its
full window plus top-k, each with a compressed row record. Add that column before dividing by bandwidth if
using that scenario. Attention activations, context-dependent index scans, HC intermediates, compute, logits
storage and scheduling remain additional terms. Therefore no end-to-end latency follows from HBM alone.

The full checkpoint does not fit on one H200 under the supplied design; this single-card model is a
hypothetical bandwidth comparison or a layer-at-a-time study. It does not price host offload. Also, the full
release cannot currently register: `_register` calls the Engram support guard before native setup
(`adapters/mirage/wire.py:962`), whose missing-feature error is at `:194`–`:200`. Thus the table's forty-layer
**MoE task totals** are reproducible component counts, not a claim that a complete DSpark verification graph
exists or a whole-target task count was registered. A causal batched target path and the missing Engram
operations must exist before a whole-target runtime task/latency result can be supplied.

## 5. Across cards: routing exchange and combine

Let S=kH*sizeof(BF16). Count one layer's **sent bytes**; counting receipts again would double network traffic.
All rows use the same EP weight ownership and target computation. The combine table gives k=1,2,4,8;
whole-MoE-pass bytes and collective counts are each multiplied by L.

**Replicated routing:** the target hidden state is already on every rank after the attention collective.
Each rank runs the router, computes its own experts and shared slice, combines locally, then joins **one
logical allreduce** of S bytes per rank. No token dispatch is necessary. This uses the existing NVLS
registration (`adapters/mirage/wire.py:615`–`:631`) and implementation
(`runtime/tasks/hopper/allreduce.cuh:41`–`:58`). The grid is a collection of column subtasks/teams, not a
serial alpha payment per tile (`runtime/multigpu.py:185`–`:192`). The supplied alpha is applied once per
logical layer collective, presuming the same task scheduling as the supplied measurement.

The table includes a **ring traffic proxy**, `2(P-1)S/P` per rank, `2(P-1)S` across the node, to define an
ordinary comparable network-byte convention. The pinned path uses NVLS one-shot pull, **not a ring**;
its physical fabric bytes cannot be inferred from payload size or alpha. Do not call the ring column an NVLS
measurement.

**Owner dispatch and return:** choose a source rank holding the replicated input, dispatch remote expert/token
pairs, then return results, with two logical all-to-all phases. A pair record contains an activation vector
and token/slot metadata; the pair-only column counts dispatch and return at expected remote fraction
(P-1)/P. That column alone omits the sharded shared expert.

The shared-fused column is the comparable implementation: dispatch the same pair records, but each remote
rank combines its local routed outputs **and shared slice**, returning one vector plus token ID per token.
All remote ranks must return their shared slice even if they own no routed experts. Thus:

```
A2A_pair_only = 2 Qk (P-1)/P * (2H + 8)
A2A_shared_fused = Qk (P-1)/P * (2H + 8) + (P-1)k * (2H + 4)
D_remote = (P-1) * [1 - C(E-E/P,Q)/C(E,Q)]
A2A_dedup_shared = D_remote*k*(2H+4) + Qk*(P-1)/P*8 + (P-1)k*(2H+4)
A2A_shared_restore = A2A_shared_fused + (P-1)*S
```

Two-phase return produces the combined state only on the source. Under the existing TP attention path,
the other ranks also need that state before the next layer. The shared+restore column therefore adds a
broadcast of S to the other ranks: **three logical collectives**, with a three-alpha latency proxy. A second
A2A phase returning all owner partials to every rank can avoid that third launch, but sends more partial
vectors. The two-phase columns describe a source-only output contract, such as DP attention; they cannot
be substituted unchanged for the existing TP path. No extra broadcast is necessary for replicated routing.

The deduplicated variant sends a token vector once per remote owner and the per-pair descriptors separately.
The formulas omit collective-library headers, queue alignment and count exchange, and presume fixed counts
or a prearranged metadata protocol. A runtime needing a separate count exchange adds another synchronisation.
Without shared-fused returns, sharded shared experts need a separate reduction, so comparing just two bare
routed-expert exchanges against a complete MoE allreduce is incomplete.

A2A is unavailable in the pinned runtime: `runtime/multigpu.py:121`–`:123` is the abstract base and
`:200`–`:203` contains no concrete implementation. Conversely its tile-allreduce registration is implemented
at `:171`–`:192`.

**Winner and flip:** under the requested alpha-only comparison, replicated routing costs alpha and two
A2A phases cost at least the proxy 2alpha; there is **no flip for any requested k**. The supplied measurement
is an allreduce at the smallest payload, not an A2A measurement or a payload-bandwidth curve. The larger
payload timing columns are therefore latency-floor extrapolations, not measured per-step times. Replicated
routing is the available, lower-synchronisation choice. This conclusion does not claim a measured speed
ranking against a nonexistent A2A kernel.

For a hypothetical common effective **aggregate** network rate B_net in bytes/us, using the ring proxy and
**source-only** shared-fused return (a changed output contract), the crossover condition would be:

```
alpha + ring_node(k)/B_net > 2alpha + A2A_shared_fused(k)/B_net
k > alpha * B_net / [ring_node(1) - A2A_shared_fused(1)]
```

For the comparable shared+restore contract, its sent-byte count already exceeds the ring proxy and it
adds synchronisations, so this common-bandwidth model has no crossover either.
B_net and A2A launch latency are missing, and NVLS may have another physical traffic law. A numeric flip
length cannot be inferred honestly. Attention and head collectives, and Engram gathers, are common target
costs outside this MoE comparison; including them does not make either option's measured latency known.

## 6. Prefetch and block policy (one page)

**Persistent weight layout.** On each owner, place full expert records in increasing `(layer, expert)` order.
Within a record store W13 codes, W13 row scales, W2 codes and W2 row scales; fuse gate/up rows once during
loading, retaining packed nibbles and row scales. The generated table gives record bytes and the owner's
whole pool. All record boundaries are naturally aligned under this layout. One expert's entire verify
weight working set is then a single contiguous source range, independent of its routed row count. A DMA
from an offload tier could read that range once; an HBM consumer should stream its subtiles rather than
require the full record to remain in a small staging buffer.

This is a **proposed layout**. Current `PackedWeight.from_fused` shapes separate code and scale tensors
(`builders/packed_weight.py:58`–`:73`), and the packed kernel's weight index assumes dense expert strides
(`tasks/hopper/v41_packed_linear_hopper.cuh:241`–`:245`). Interleaving all four segments per expert changes
those expert strides. Supporting it needs expert pointer tables or explicit code/scale expert strides;
passing the proposed arena to today's kernel unchanged would index the wrong expert. Keeping today's
layout instead gives separate W13-code/scale and W2-code/scale ranges per expert, not one whole-expert read.
The reference plan records the proposed contiguous offsets, and tests do not misrepresent them as a
currently supported device allocation.

**Refill activations, keep weights stable.** At each layer and actual k, build expert counts and prefix sums,
then refill `(token, top-k-slot)` descriptors and gathered activation rows in one CSR arena, sorted by owner
and expert. Each expert has a contiguous span of its actual rows. Keep only a bounded descriptor directory
and an arena with capacity Q*k_max routed slots per rank, which covers the worst case that every pair is
local. Refill offsets/counts without reallocating or recompiling on the host. This needs a GPU histogram/scan
or device descriptor producer; the current packed interface consumes its routing matrix instead
(`runtime/persistent_kernel.py:2551`–`:2556`). Do not add a CPU round trip for each router.

Use separate contiguous arrays for input, gate/up, activation and output (SoA); each expert span starts
at its row prefix within each array. All stage row sizes are naturally aligned. The reference plan's
`row_offset` is that prefix; `offset` is cumulative accounting bytes, not a gathered-input pointer.
The record's staging accounting includes BF16 input, gate/up, activated intermediate, down output and two
integer descriptor fields. The table gives that per-pair size, bounded CSR capacity, fixed per-expert
reservation, and the exact unused capacities. An eight-row block per expert wastes `(k_max-M_e)*slot_bytes`
for every touched expert; reserving those blocks for every local expert is substantially worse. Variable
DSpark lengths should therefore **refill compact blocks**, not materialize or execute maximum-length rows.
A bounded arena still reserves unused capacity; the last table prints it explicitly. Unused capacity is not
HBM traffic. Weights do not need k copies, and accepted-token count does not justify rewriting their layout.

**Consumption and overlap.** Consume routed experts by owner, then expert, then column tile. Use the real
row count when sharing each dequantized group across token accumulators. Schedule the shared branch while
routing or first expert transfers complete, and W2 transfer behind W13/activation work. The CPU plan test
covers repeated/disjoint/random routes and one-owner skew: each pair appears exactly once, owner bytes
partition the union, every shape's tile count matches independently enumerated output coordinates, and
arena bounds hold at every supported draft length. The runtime registration test separately checks that
both actual and proposed column grids satisfy the current packed Python contract. Neither test establishes
GPU numerics, physical HBM traffic, performance, or support for the proposed new pointer layout.

## CPU validation

After the post-commit reconciliation, the following completed with **85 passed** on this checkout.
No device tests, kernel launches, compilation, rental or network installs were used.
The arithmetic/report consistency check also passed.

```bash
export TMPDIR=/data/tmp
OPENBLAS_NUM_THREADS=1 /home/ckl/projects/superinfer/.venv/bin/python -m pytest -q tests/mpk/test_dspark_tiles_worker_a.py tests/mpk/test_v41_moe_plan.py tests/mpk/test_moe_grid.py tests/mpk/test_tma_align.py
```

## Generated arithmetic

<!-- BEGIN WORKER A NUMBERS -->

### Inputs and units

| quantity | value |
|---|---|
| H / I / experts / top-k / cards / layers / maximum drafts | 5120 / 2304 / 384 / 6 / 8 / 40 / 8 |
| HBM bytes/us; alpha us | 2,700,000; 34.68 |
| gate/up bytes; down bytes; full expert bytes | 12,533,760; 6,266,880; 18,800,640 |
| shared checkpoint bytes; expanded runtime bytes | 35,424,000; 36,495,360 |
| router weight+bias bytes; staging bytes per pair | 3,933,696; 34,312 |
| target fixed non-MoE runtime-weight inventory B | 7,112,259,008 |
| 48 expert blocks, one layer; forty layers (B/card) | 902,430,720; 36,097,228,800 |
| 48-slot CSR arena; 48x8-slot fixed arena (B/card) | 1,646,976; 13,175,808 |
| inactive bytes in one eight-row block at M=1 | 240,184 |
| offline / online dynamic shared budget (B) | 208,896 / 222,208 |
| per-layer alpha; forty-layer alpha; two-alpha; three-alpha (us) | 34.68; 1387.20; 69.36; 104.04 |

### Pairs, unique experts and local load

| k | pairs | E[U] iid draws | E[U] distinct top-six | E[local pairs] | E[local U] | P(local pairs=0) |
|---|---|---|---|---|---|---|
| 1 | 6 | 5.961073 | 6.000000 | 0.75 | 0.750000 | 0.446272 |
| 2 | 12 | 11.829608 | 11.906250 | 1.50 | 1.488281 | 0.199159 |
| 3 | 18 | 17.607043 | 17.720215 | 2.25 | 2.215027 | 0.088879 |
| 4 | 24 | 23.294790 | 23.443336 | 3.00 | 2.930417 | 0.039664 |
| 5 | 30 | 28.894244 | 29.077034 | 3.75 | 3.634629 | 0.017701 |
| 6 | 36 | 34.406773 | 34.622706 | 4.50 | 4.327838 | 0.007899 |
| 7 | 42 | 39.833728 | 40.081726 | 5.25 | 5.010216 | 0.003525 |
| 8 | 48 | 45.176437 | 45.455449 | 6.00 | 5.681931 | 0.001573 |

### Expected prefetch union per EP card per layer

| k | gate/up bytes | complete expert bytes |
|---|---|---|
| 1 | 9400320.000 | 14100480.000 |
| 2 | 18653760.000 | 27980640.000 |
| 3 | 27762615.000 | 41643922.500 |
| 4 | 36729144.141 | 55093716.211 |
| 5 | 45555571.263 | 68333356.895 |
| 6 | 54244085.462 | 81366128.194 |
| 7 | 62796841.627 | 94195262.441 |
| 8 | 71215960.977 | 106823941.465 |

### Candidate shapes (k=1 through 8 all have one M tile per active expert)

| M x N | W13 tiles/expert | W2 tiles/expert | M=1 row waste % | eight-stage BF16 buffer+barrier+alignment B | offline budget fits? |
|---|---|---|---|---|---|
| 64 x 128 | 36 | 40 | 98.437500 | 196,991 | yes |
| 64 x 256 | 18 | 20 | 98.437500 | 328,063 | no |
| 128 x 128 | 36 | 40 | 99.218750 | 262,527 | no |
| 128 x 256 | 18 | 20 | 99.218750 | 393,599 | no |

### Shape work and actual default registration

| k | 128-wide E[active W13 tiles] | 256-wide E[active W13 tiles] | 128-wide static W13 tasks | 256-wide static W13 tasks | default W13 grid | default W2 grid |
|---|---|---|---|---|---|---|
| 1 | 216.000 | 108.000 | 216 | 108 | (6, 18, 1) | (6, 20, 1) |
| 2 | 428.625 | 214.312 | 432 | 216 | (12, 9, 1) | (12, 10, 1) |
| 3 | 637.928 | 318.964 | 648 | 324 | (18, 6, 1) | (18, 5, 1) |
| 4 | 843.960 | 421.980 | 864 | 432 | (24, 4, 1) | (24, 5, 1) |
| 5 | 1046.773 | 523.387 | 1080 | 540 | (30, 4, 1) | (30, 4, 1) |
| 6 | 1246.417 | 623.209 | 1296 | 648 | (36, 3, 1) | (36, 2, 1) |
| 7 | 1442.942 | 721.471 | 1512 | 756 | (42, 3, 1) | (42, 2, 1) |
| 8 | 1636.396 | 818.198 | 1728 | 864 | (48, 2, 1) | (48, 2, 1) |

### One-card MoE verification, shared expert + norm + routing + combine included

| k | logical activation+metadata B | grouped union total B | grouped us/layer | current per-pair total B | current us/layer | 128-wide policy tasks | default tasks | grouped us/40 layers |
|---|---|---|---|---|---|---|---|---|
| 1 | 470,588 | 153713724.000 | 56.931 | 153,713,724 | 56.931 | 700 | 652 | 2277.240 |
| 2 | 936,556 | 265220972.000 | 98.230 | 266,983,532 | 98.883 | 1227 | 723 | 3929.200 |
| 3 | 1,402,524 | 374993200.000 | 138.886 | 380,253,340 | 140.835 | 1754 | 764 | 5555.455 |
| 4 | 1,868,492 | 483057517.688 | 178.910 | 493,523,148 | 182.786 | 2281 | 853 | 7156.408 |
| 5 | 2,334,460 | 589440611.161 | 218.311 | 606,792,956 | 224.738 | 2808 | 948 | 8732.453 |
| 6 | 2,800,428 | 694168749.549 | 257.100 | 720,062,764 | 266.690 | 3335 | 959 | 10283.981 |
| 7 | 3,266,396 | 797267791.525 | 295.284 | 833,332,572 | 308.642 | 3862 | 1060 | 11811.375 |
| 8 | 3,732,364 | 898763191.720 | 332.875 | 946,602,380 | 350.593 | 4389 | 1113 | 13315.010 |

### Whole target: conditional HBM accounting (not device latency)

| k | 40 MoEs + fixed target weights B | HBM us | MoE policy tasks/40 layers | MoE default tasks/40 layers | saturated KV scenario extra B |
|---|---|---|---|---|---|
| 1 | 13260830880.000 | 4911.419 | 28000 | 26080 | 13516800 |
| 2 | 17721143712.000 | 6563.387 | 49080 | 28920 | 27033600 |
| 3 | 22112055744.000 | 8189.650 | 70160 | 30560 | 40550400 |
| 4 | 26434651363.500 | 9790.612 | 91240 | 34120 | 54067200 |
| 5 | 30689998014.445 | 11366.666 | 112320 | 37920 | 67584000 |
| 6 | 34879146461.970 | 12918.202 | 133400 | 38360 | 81100800 |
| 7 | 39003131053.001 | 14445.604 | 154480 | 42400 | 94617600 |
| 8 | 43062969972.798 | 15949.248 | 175560 | 44520 | 108134400 |

### Communication per MoE layer (sent bytes, not send+receive)

| k | AR payload/rank B | ring proxy/rank B | ring proxy/node B | A2A pair-only/node B | A2A shared-fused/node B | A2A dedup+shared/node B | A2A shared+restore/node B | AR us | two A2A alpha proxy us | A2A+restore alpha proxy us |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10240 | 17920 | 143360 | 107604 | 125510 | 111456.722 | 197190 | 34.68 | 69.36 | 104.04 |
| 2 | 20480 | 35840 | 286720 | 215208 | 251020 | 222913.443 | 394380 | 34.68 | 69.36 | 104.04 |
| 4 | 40960 | 71680 | 573440 | 430416 | 502040 | 445826.886 | 788760 | 34.68 | 69.36 | 104.04 |
| 8 | 81920 | 143360 | 1146880 | 860832 | 1004080 | 891653.773 | 1577520 | 34.68 | 69.36 | 104.04 |

### Variable-length activation reservation waste per EP card

| k | eight slots only for touched experts: E[waste B] | eight slots for all 48: E[waste B] | 48-slot CSR arena: E[unused B] |
|---|---|---|---|
| 1 | 180138.000 | 13150074 | 1621242 |
| 2 | 357059.250 | 13124340 | 1595508 |
| 3 | 530814.012 | 13098606 | 1569774 |
| 4 | 701451.762 | 13072872 | 1544040 |
| 5 | 869021.203 | 13047138 | 1518306 |
| 6 | 1033570.278 | 13021404 | 1492572 |
| 7 | 1195146.180 | 12995670 | 1466838 |
| 8 | 1353795.364 | 12969936 | 1441104 |

<!-- END WORKER A NUMBERS -->
