# DSpark verification tiles: worker B's independent calculation

Prepared independently on `cx-dspark-tiles`, without consulting worker A's report. The recommended policy is
replicated routing, one summed MoE result per layer, and expert-major packed weight records with a bounded
activation pool. Among the requested candidate tiles, choose **64 token rows × 128 output columns** for a
future grouped kernel. The existing kernels need a smaller active-M loop and explicit weight reuse; changing
the grid alone cannot implement that tile. No GPU execution, throughput measurement, or real-router trace is
claimed here.

Here `k` is the number of **target tokens actually verified**, exactly as the brief's `6k` stipulates. If a
caller defines draft length to exclude an anchor/bonus verification position, substitute its actual target
token count. This concerns target experts, not the smaller DSpark proposer. The release's DSpark block setting
and proposer dimensions are printed below; the requested range also includes hypothetical lengths outside
that default.

## Reproduction and source identity

All numbers in the tables come from the following CPU command. It reads the release config and the exact
native source pin, samples synthetic routes, and prints every generated table in this document. It needs only
the Python standard library and the already-present Mirage source clone; it downloads nothing.

```bash
export TMPDIR=/data/tmp; python3 the cross-check derivation (kept outside the repo, /home/ckl/agents/analysis/)
export TMPDIR=/data/tmp; python3 the cross-check derivation (kept outside the repo, /home/ckl/agents/analysis/) --check-report
export TMPDIR=/data/tmp; CUDA_VISIBLE_DEVICES='' SUPERINFER_RUN_GPU=0 /home/ckl/projects/superinfer/.venv/bin/python -m pytest -q tests/mpk/test_dspark_tiles_crosscheck_b.py tests/mpk/test_moe_grid.py
```

Set `MIRAGE_SRC` in the environment if the local clone is elsewhere. Missing native source fails acceptance;
it is never silently skipped. The config is
`tests/server/models/checkpoints/deepseek_v4_1/config.json` (dimensions at `:25`, experts at `:52`, quantization
at `:12`, DSpark fields at `:145`). The release header table `tensors.tsv` beside it independently checks the
packed sizes and the shared expert's dtype; its relevant entries are `:17` through `:31`.

For compact source citations below, **R** means `superinfer/mpk/adapters/mirage/runtime/`, **W** means
`superinfer/mpk/adapters/mirage/wire.py`, and **M** means the native Mirage tree at the printed commit,
**not its current checkout**. `NOTICE:5` and `scripts/build-mirage-native.sh:24` identify this pin.

```bash
export TMPDIR=/data/tmp; sha256sum tests/server/models/checkpoints/deepseek_v4_1/config.json
export TMPDIR=/data/tmp; git -C /home/ckl/projects/mirage-mpk show 63af900000d8928a885f7af7889a3448621e18a9:src/kernel/task_register.cc | nl -ba | sed -n '3611,3695p'
export TMPDIR=/data/tmp; git -C /home/ckl/projects/mirage-mpk show 63af900000d8928a885f7af7889a3448621e18a9:src/kernel/graph.cc | nl -ba | sed -n '687,696p'
```

<!-- generated:constants -->
| quantity | value |
| --- | --- |
| config SHA256 | 8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879 |
| Mirage pin | 63af900000d8928a885f7af7889a3448621e18a9 |
| H / I / E / top-k / shared / layers | 5120 / 2304 / 384 / 6 / 1 / 40 |
| window / index top-k / released DSpark block | 128 / 512 / 5 |
| DSpark proposer experts / top-k | 128 / 3 |
| EP ranks / owned experts / maximum k | 8 / 48 / 8 |
| HBM B/us / alpha us | 2700000 / 34.68 |
| synthetic trials / seed | 20000 / 20261026 |
| W13 codes / scales / total B | 11,796,480 / 737,280 / 12,533,760 |
| W2 codes / scales / total B | 5,898,240 / 368,640 / 6,266,880 |
| complete routed expert B | 18,800,640 |
| all target routed weights B | 288,777,830,400 |
| shared FP8 checkpoint / device B | 35,424,000 / 36,495,360 |
| BF16 gate / norm / FP32 bias B | 3,932,160 / 10,240 / 1,536 |
| activation payload B per k | 461,360 |
| fixed MoE weights B per layer | 40,439,296 |
| native token x output tile / K / stages | 16 x 64 / 64 / 8 |
| default / online dynamic SMEM B | 208,896 / 222,208 |
<!-- end:constants -->

HBM bandwidth and collective alpha are stipulated inputs, not CPU-derived measurements. Alpha comes from
`docs/reports/alpha-measured-8xh200.md`, whose measurement is NCCL; the copied runtime uses a different NVLS
path. All bytes use decimal units. Expected byte counts can be fractional; actual allocations are integral.

## 1. Pairs, unique experts, and local work

Let `E=384`, `q=6`, and `P=8`. Under the brief's independent uniform **slot** assumption,
`U_iid(k)=E[1-(1-1/E)^(qk)]`. Its full distribution is
`Pr(U=u)=(E)_u S(qk,u)/E^(qk)`; `(E)_u` is the falling factorial and `S` a Stirling number. Local pairs follow
`Binomial(qk,1/P)`, with mean `qk/P`.

Actual top-k does not select an expert twice for a token: the router masks a selected expert with negative
infinity (`R/tasks/hopper/v41_router_topk_hopper.cuh:119`). A better uniform surrogate is independent tokens,
each selecting a uniformly random distinct-q subset. Then `U(k)=E[1-(1-q/E)^k]`, an expert's row count follows
`Binomial(k,q/E)`, and a rank's pair count is a sum of `k` independent `Hypergeometric(E,E/P,q)` variables.
Local unique count has mean `U/P`; these are expectations, not balanced dispatch assignments. The probability
of no local pair is `[choose(E-E/P,q)/choose(E,q)]^k`.
The deterministic distinct-top-k bounds are `q <= U <= min(E,qk)` and `0 <= local pairs <= qk` in this range;
correlated drafts can revisit the same experts throughout, or put all pairs on one owner.

In particular, for `k=1,2,4,8`, substitute exponents `6,12,24,48` in
`384[1-(383/384)^exponent]`, or exponents `1,2,4,8` in `384[1-(63/64)^exponent]`. The corresponding local-pair
arithmetic is `6/8,12/8,24/8,48/8`. Every resulting value is printed here:

<!-- generated:occupancy -->
| k | pairs | E[U] iid slots | E[U] distinct top-k | E[local pairs] | E[local U] | P(no local pair) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 6 | 5.961073 | 6.000000 | 0.75 | 0.750000 | 0.446272 |
| 2 | 12 | 11.829608 | 11.906250 | 1.50 | 1.488281 | 0.199159 |
| 3 | 18 | 17.607043 | 17.720215 | 2.25 | 2.215027 | 0.088879 |
| 4 | 24 | 23.294790 | 23.443336 | 3.00 | 2.930417 | 0.039664 |
| 5 | 30 | 28.894244 | 29.077034 | 3.75 | 3.634629 | 0.017701 |
| 6 | 36 | 34.406773 | 34.622706 | 4.50 | 4.327838 | 0.007899 |
| 7 | 42 | 39.833728 | 40.081726 | 5.25 | 5.010216 | 0.003525 |
| 8 | 48 | 45.176437 | 45.455449 | 6.00 | 5.681931 | 0.001573 |
<!-- end:occupancy -->

There are no full release weights or observed target-router traces in this harness. The CPU sampler therefore
samples the **distinct-subset surrogate**, not real routing. It draws prefixes of the same synthetic draft for
each length. The test also derives the union distribution by exact rational overlap enumeration, independently
of the closed form. Do not interpret sampling as evidence that target-model experts are uniform.

<!-- generated:sampling -->
| k | sample mean U | mean local U | mean local pairs | mean max U across ranks | SE(mean U) |
| --- | --- | --- | --- | --- | --- |
| 1 | 6.000000 | 0.747500 | 0.747500 | 2.161600 | 0.000000 |
| 2 | 11.903700 | 1.485400 | 1.497450 | 3.373650 | 0.002171 |
| 3 | 17.711400 | 2.209800 | 2.246700 | 4.451350 | 0.003679 |
| 4 | 23.433050 | 2.917300 | 2.991200 | 5.462800 | 0.005139 |
| 5 | 29.065150 | 3.617450 | 3.738050 | 6.396900 | 0.006545 |
| 6 | 34.614350 | 4.314250 | 4.490500 | 7.304100 | 0.007891 |
| 7 | 40.077150 | 4.995850 | 5.240700 | 8.176400 | 0.009183 |
| 8 | 45.442650 | 5.666900 | 5.991600 | 9.005950 | 0.010447 |
<!-- end:sampling -->

For EP latency the slowest rank matters: compare the sampled maximum unique count with the mean local unique
count. Averaging weight bytes over ranks alone understates the critical path, especially at the shortest draft.

## 2. Prefetch: include W2, deduplicate across tokens

The brief's `2IH` values describe **W13 only**. For the full gated expert add W2's `HI` values:

```text
B13 = (2IH)/2 + (2IH)/32
B2  = (HI)/2  + (HI)/32
Be  = B13+B2
expected W13 union/rank = U(k)*B13/P
expected full union/rank = U(k)*Be/P
```

The FP4 scale rule is confirmed by `R/tasks/hopper/v41_packed_linear_hopper.cuh:13` and
`superinfer/mpk/builders/packed.py:76`. The shared expert is FP8, not FP4 (release `tensors.tsv:26`); its current
device scale operand expands the checkpoint's block scale along rows
(`superinfer/mpk/builders/packed_weight.py:79`). Both shared byte counts are printed in the constants table.

Subsequent tables use the distinct-top-k surrogate. For the literal iid-slot model, replace `U` by `U_iid` in
the same formula; the reproducer exposes both functions. Full unions cover only routed weights, not the
shared expert or router.

<!-- generated:prefetch -->
| k | W13 union B/rank | W13+W2 union B/rank | all-rank full union B | per-rank full B / HBM us |
| --- | --- | --- | --- | --- |
| 1 | 9,400,320.00 | 14,100,480.00 | 112,803,840.00 | 5.222 |
| 2 | 18,653,760.00 | 27,980,640.00 | 223,845,120.00 | 10.363 |
| 3 | 27,762,615.00 | 41,643,922.50 | 333,151,380.00 | 15.424 |
| 4 | 36,729,144.14 | 55,093,716.21 | 440,749,729.69 | 20.405 |
| 5 | 45,555,571.26 | 68,333,356.90 | 546,666,855.16 | 25.309 |
| 6 | 54,244,085.46 | 81,366,128.19 | 650,929,025.55 | 30.136 |
| 7 | 62,796,841.63 | 94,195,262.44 | 753,562,099.53 | 34.887 |
| 8 | 71,215,960.98 | 106,823,941.46 | 854,591,531.72 | 39.564 |
<!-- end:prefetch -->

Prefetch **once per selected local expert**, not once per pair. Keep shared weights resident. After each
layer's target router produces its IDs, deduplicate and intersect with that rank's ownership interval, then
issue the next W13 output-column/K chunks in expert order; prepare W2 chunks behind W13/SwiGLU. In the proposed
expert record, both projections and both scale regions share one contiguous allocation, so staging the whole
record can be one read request. A transfer still traverses cache lines and K chunks; this does not mean one
hardware load instruction or that a whole expert fits in shared memory.

Exact expert IDs for all target layers are not generally known before verification starts: later routers
depend on preceding target activations. Before the first consumer, only predicted/cached IDs can be prefetched;
misses must block that consumer. Correct scheduling starts the exact local union transfer after that layer's
router and overlaps it with its independent shared branch and other ready work. Double-buffer K chunks so
the next transfer overlaps current-chunk compute. It is free only when the available overlap window covers
the transfer **on its actual transport**, with enough capacity and spare bandwidth. The last column is an
ideal HBM read time, not a host-to-device or peer transfer time. A collective's alpha is not automatically an
overlap window; no overlap schedule is implemented or measured here.

There is **no expert-union staging/prefetch API** in this pin. `moe_w13_linear_layer` binds existing tensors
(`R/persistent_kernel.py:2033`), and `v41_moe_packed_layer` binds resident code/scale pointers
(`R/persistent_kernel.py:2548`). `prefetch_tma_descriptor` only issues `prefetch.tensormap`
(`R/tasks/hopper/tma.cuh:39`); it does not fetch expert payloads. BF16 weight chunks are copied during the
consumer (`R/tasks/hopper/moe_linear_swapAB_hopper.cuh:401`). Missing pieces are a route-dependent gather of
local expert records, asynchronous transfer with ready events, bounded cache/eviction ownership, miss handling,
and a packed grouped consumer that reuses each weight chunk across all rows assigned to that expert.

## 3. Tile shapes, resource limits, work, and registration

Tile notation here is the question's **token M × output N**. The swapAB header reverses these names:
native `MMA_M` means output columns, and native `MMA_N` means token rows
(`R/tasks/hopper/moe_linear_swapAB_hopper.cuh:157`, `:418`). Confusing these axes gives an incorrect legality
test. Source constraints are:

- Native registration fixes output MMA, token MMA, stages and expert stride in
  `M:src/kernel/task_register.cc:3664`; it exposes no tile parameter (`:3615`). The graph maps the two names
  to that registration at `M:src/kernel/graph.cc:687`.
- The TMA descriptor also fixes its output tile (`R/include/mirage/persistent_kernel/tma.cuh:1122`), and the
  consumer fixes output-atom and K-chunk sizes (`R/tasks/hopper/moe_linear_swapAB_hopper.cuh:312`). Changing
  the grid does not change the MMA or descriptor. Activation copy groups use `128/native_MMA_N` (`:318`).
- With ordinary, non-Grace configuration, dynamic SMEM budgets are set in
  `R/include/mirage/persistent_kernel/runtime_header.h:36`, `:42`, `:58`. A staged BF16 data-plus-barrier lower
  bound is `stages*64*2*(token_M+output_N)+3*stages*8`, from storage arrays and barriers at
  `R/tasks/hopper/moe_linear_swapAB_hopper.cuh:58`, `:196`, `:210`. This excludes any extra implementation
  padding. The larger candidates fail even the online budget. A fit does not prove register/occupancy feasibility.
- The BF16 descriptor is explicitly BF16 (`R/include/mirage/persistent_kernel/tma.cuh:1141`); it is not an
  MXFP4 tensor-core consumer. Packed operands use the separate SIMT path
  (`R/tasks/hopper/v41_packed_linear_hopper.cuh:20`, `:241`).

For every touched expert, distinct top-k gives `1 <= M_e <= k <= kmax`, so all candidates need a single M tile.
`ceil(M_e/tile_M)*ceil(2I/tile_N)` gives W13 work. The waste percentages count padded arithmetic positions,
not a measured percentage of idle hardware lanes. The M=kmax column is the best occupancy an individual expert
can attain; typical expert M remains near unity, as the next table demonstrates.

<!-- generated:shapes -->
| token x output | W13 tiles/touched expert (each k) | M=1 waste | M=8 waste | BF16 staged SMEM B | budget fits | selectable now |
| --- | --- | --- | --- | --- | --- | --- |
| 64 x 128 | 36 | 98.4375% | 87.5000% | 196,800 | yes | no |
| 64 x 256 | 18 | 98.4375% | 87.5000% | 327,872 | no | no |
| 128 x 128 | 36 | 99.2188% | 93.7500% | 262,336 | no | no |
| 128 x 256 | 18 | 99.2188% | 93.7500% | 393,408 | no | no |
<!-- end:shapes -->

<!-- generated:tile_work -->
| k | N128 W13 E[tile work] | N256 W13 E[tile work] | registered W13 N128 / N256 | N128 W13+W2 E[active work] | mean padding waste M64 / M128 |
| --- | --- | --- | --- | --- | --- |
| 1 | 216.000 | 108.000 | 216 / 108 | 456.000 | 98.4375% / 99.2188% |
| 2 | 428.625 | 214.312 | 432 / 216 | 904.875 | 98.4252% / 99.2126% |
| 3 | 637.928 | 318.964 | 648 / 324 | 1346.736 | 98.4128% / 99.2064% |
| 4 | 843.960 | 421.980 | 864 / 432 | 1781.694 | 98.4004% / 99.2002% |
| 5 | 1046.773 | 523.387 | 1080 / 540 | 2209.855 | 98.3879% / 99.1940% |
| 6 | 1246.417 | 623.209 | 1296 / 648 | 2631.326 | 98.3753% / 99.1877% |
| 7 | 1442.942 | 721.471 | 1512 / 756 | 3046.211 | 98.3627% / 99.1814% |
| 8 | 1636.396 | 818.198 | 1728 / 864 | 3454.614 | 98.3500% / 99.1750% |
<!-- end:tile_work -->

The registered W13 columns above describe a **proposed** k-specialized static expert-slot graph: reserve `qk`
expert slots, skip inactive ones, and register `qk*ceil(2I/N)` tasks. Actual active work is `U*ceil(2I/N)`.
Both token tile heights give the same counts here. A graph reserved for maximum k keeps the maximum-k count
at shorter lengths. A genuinely dynamic task queue could enqueue only active work, but that is additional
runtime work; an expectation is never an integer count of existing registered tasks.

The existing BF16 graph instead registers `stride13*(2I/64)` W13 tasks and `stride2*(H/64)` W2 tasks, independent
of `U` and `k`; each task loops over experts (`R/tasks/hopper/moe_linear_swapAB_hopper.cuh:363`). Its grids are
chosen by `W:411` and its tensor partitions by `R/persistent_kernel.py:2052`. These counts are printed in the
policy table below. They are not one task per expert.

For the **actual packed registrar**, `S=min(E,qk)`, `budget=max(1,128//S)`, and `rows` is the smallest divisor
of the output width at least `max(8,ceil(width/budget))`; the grid is `(S,width/rows,1)` (`W:320`, `:419`). The
following counts come from that rule, and the CPU test calls that very registrar to cross-check them:

<!-- generated:tasks -->
| k | packed W13 grid; rows/task | packed W2 grid; rows/task | packed W13+W2 tasks | all MoE tasks/layer | all MoE tasks/stack |
| --- | --- | --- | --- | --- | --- |
| 1 | (6, 18); 256 | (6, 20); 256 | 228 | 652 | 26080 |
| 2 | (12, 9); 512 | (12, 10); 512 | 228 | 723 | 28920 |
| 3 | (18, 6); 768 | (18, 5); 1024 | 198 | 764 | 30560 |
| 4 | (24, 4); 1152 | (24, 5); 1024 | 216 | 853 | 34120 |
| 5 | (30, 4); 1152 | (30, 4); 1280 | 240 | 948 | 37920 |
| 6 | (36, 3); 1536 | (36, 2); 2560 | 180 | 959 | 38360 |
| 7 | (42, 3); 1536 | (42, 2); 2560 | 210 | 1060 | 42400 |
| 8 | (48, 2); 2304 | (48, 2); 2560 | 192 | 1113 | 44520 |
<!-- end:tasks -->

The MoE totals include norm, gate, top-k, shared W13/SwiGLU/W2, routed SwiGLU, and combine, using the stage
counts in the policy table. Their sources are `W:341`, `:347`, `:394`, `:453`, `:471`, `:483`, and the aligned
column task rule at `W:288`. There is no network task on one card. These are compute-task counts, excluding
graph begin/end, scheduler/event bookkeeping and the rest of the model. At lengths beyond the decode case
they describe direct layer registration over a widened token axis: the top-level `wire_plan` still refuses
`batch != 1` (`W:938`). They do not establish an implemented causal multi-token verification graph.

**Choice:** of the four requested shapes, 64×128 is the only one below the copied BF16 staging budget; the
larger N does not reduce weight bytes, and doubling M only adds padding. It still wastes almost all M
positions in this workload and is not selectable in the pinned registration. The useful implementation is
an active-M packed consumer with output chunks of 128, keeping each dequantized weight group live across
the actual expert row list. Its full W13+W2 active work and maximum static task slots are printed here and
below. Benchmark scheduling overhead before calling it fastest; current SIMT grids register fewer tasks.

## 4. One card: complete MoE path and the limits of a whole-model estimate

The one-pass payload ledger, in bytes, is reproducible as `payload_bytes` and independently enumerated by the
CPU test. BF16 activation size is included in each expression:

```text
all routed and shared W13/SwiGLU/W2 payload = (q+shared)*k*(4H+12I)
shared W2 residual read                  = 2Hk
combine: routed + shared read, output    = 2H(q+2)k + 4qk
gate input, logits write/read, weights   = (2H+4E+4q)k
MoE norm input read and output write     = 4Hk

B_layer(k) = U(k)*Be + shared_device + gate_BF16 + norm_BF16 + bias_FP32 + payload(k)
t_layer_us = B_layer / 2,700,000
B_MoE_stack = layers*B_layer; t_MoE_stack_us = layers*t_layer_us
```

Combine reads every routed BF16 output and its FP32 routing weight, plus the shared/residual output, and
writes the result (`R/tasks/blackwell/mul_sum_add_sm100.cuh:35`). The residual is included once through shared
W2. Under EP the shared expert is tensor-sharded, with the residual added on rank zero
(`superinfer/mpk/builders/tp_shard.py:160`, `:171`); it must not be replicated and then summed repeatedly.

<!-- generated:single_card -->
| k | union+shared+router+norm+payload B/layer | HBM us/layer | MoE stack B | MoE stack us | pair weight requests + rest B/layer |
| --- | --- | --- | --- | --- | --- |
| 1 | 153,704,496.00 | 56.928 | 6,148,179,840.00 | 2277.104 | 153,704,496.00 |
| 2 | 265,207,136.00 | 98.225 | 10,608,285,440.00 | 3928.995 | 266,969,696.00 |
| 3 | 374,974,756.00 | 138.880 | 14,998,990,240.00 | 5555.182 | 380,234,896.00 |
| 4 | 483,034,465.69 | 178.902 | 19,321,378,627.50 | 7156.066 | 493,500,096.00 |
| 5 | 589,412,951.16 | 218.301 | 23,576,518,046.45 | 8732.044 | 606,765,296.00 |
| 6 | 694,136,481.55 | 257.088 | 27,765,459,261.97 | 10283.503 | 720,030,496.00 |
| 7 | 797,230,915.53 | 295.271 | 31,889,236,621.00 | 11810.828 | 833,295,696.00 |
| 8 | 898,721,707.72 | 332.860 | 35,948,868,308.80 | 13314.396 | 946,560,896.00 |
<!-- end:single_card -->

This is an **ideal one-pass data-bandwidth lower bound**, including all MoE projections, shared expert,
norm, router and combine. It excludes routing-map/mask traffic, spills, caches, instruction traffic, scheduler
overhead, arithmetic/dequantization cost and off-device weight staging. It does not divide by M padding:
padded arithmetic does not multiply the minimum distinct weight bytes.

The final column replaces union weight reads by `qk*Be`, exposing the packed routed kernel's source-level
weight requests: its batch loop calls `row_dot<...,1>` separately for each selected token
(`R/tasks/hopper/v41_packed_linear_hopper.cuh:228`, `:244`). Cache hits can make physical HBM reads smaller
than those source requests, while repeated activation loads and misses can make total traffic larger. Neither
column is a measurement of HBM transactions.

The whole **target model** also has attention/KV, compression/index, hyperconnection, embedding/head and
DSpark proposer/acceptance work. A complete verification-step latency cannot be uniquely calculated from
the provided bandwidth and alpha: cache/history length, acceptance/control flow, memory residency and device
execution are unspecified. The stack column is the quantified MoE contribution, not an end-to-end claim.
The total target routed-weight storage is printed above; the one-card calculation does not assert full-model
residency. Streaming it from host memory must be costed using that link, not HBM bandwidth.

## 5. Across cards: reduce replicated results or exchange routed tokens

Use `C=2Hk` bytes for one combined BF16 result. In option A, activations and routing are already replicated;
no routing exchange is needed. Each rank computes its local experts and shared partial, then all ranks sum
one result. This matches ownership and combine insertion in `superinfer/mpk/builders/tp_shard.py:177`, `:183`,
`:199`, and remote expert slots are zeroed by `R/tasks/hopper/v41_packed_linear_hopper.cuh:235`.

Option B assumes a token has one home rank, sends one BF16 vector per expert-token pair to owners and receives
the result. Two exchanges are required. The expected remote fraction is `(P-1)/P`; local expert work does
not traverse the fabric. These tables count vector payloads, excluding protocol/IDs/count metadata, and count
each sent byte once (adding receive totals would double network payload).

```text
A: logical allreduce buffer per rank = C
   reference ring send/rank = 2(P-1)C/P; aggregate = 2(P-1)C
B: local-inclusive dispatch+return = 2qC
   remote aggregate = 2qC(P-1)/P; mean send/rank = remote aggregate/P
```

<!-- generated:communication -->
| k | allreduce buffer B/rank | ring send B/rank [global] | A2A remote send B/rank [global] | A2A local-inclusive B/global | collectives A/B | alpha us A/B |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 10,240 | 17,920 [143,360] | 13,440 [107,520] | 122,880 | 1 / 2 | 34.68 / 69.36 |
| 2 | 20,480 | 35,840 [286,720] | 26,880 [215,040] | 245,760 | 1 / 2 | 34.68 / 69.36 |
| 4 | 40,960 | 71,680 [573,440] | 53,760 [430,080] | 491,520 | 1 / 2 | 34.68 / 69.36 |
| 8 | 81,920 | 143,360 [1,146,880] | 107,520 [860,160] | 983,040 | 1 / 2 | 34.68 / 69.36 |
<!-- end:communication -->

The per-rank A2A column is an **average across ranks**, not a balanced traffic guarantee. For this single
request, if all draft positions have the same home rank, that rank sends the whole dispatch and receives
the whole return. Its two phase payloads are:

<!-- generated:home_rank -->
| k | pairwise home sends dispatch B | home receives return B | coalesced home sends B (= return B) |
| --- | --- | --- | --- |
| 1 | 53,760 | 53,760 | 39,691.22 |
| 2 | 107,520 | 107,520 | 79,382.43 |
| 4 | 215,040 | 215,040 | 158,764.87 |
| 8 | 430,080 | 430,080 | 317,529.74 |
<!-- end:home_rank -->

Thus even owner-coalesced traffic has a home-rank bottleneck. Comparing only the mean A2A bytes per rank
with a ring's evenly distributed bytes would hide it.

The **ring** accounting is a reproducible reference for comparing byte scopes, not a claim that the copied
runtime uses a ring. It registers a tiled allreduce (`W:614`, `:628`), TaskType 302
(`R/include/mirage/persistent_kernel/runtime_header.h:221`), whose implementation selects
`NVLS_ONE_SHOT_PULL_NBI` (`R/tasks/hopper/allreduce.cuh:53`). Actual NVLS physical link bytes and bandwidth
are not determined by this source. The current allreduce is tiled over output columns (`W:627`); “one
collective” in the table means one logical sum phase over the complete result, not one tile task or a new
measured kernel launch. No routed all-to-all task is registered in the multigpu task range
(`R/include/mirage/persistent_kernel/runtime_header.h:219`); implementing option B requires one.

Even option B's bytes can be improved: send a token once per destination owner, compute that owner's weighted
partial sum, and return one vector for that owner/token. For uniform distinct top-k the expected remote owner
count is `(P-1)*[1-choose(E-E/P,q)/choose(E,q)]`. Its dispatch-plus-return bytes are twice that count times C:

<!-- generated:coalesced -->
| k | owner-coalesced A2A remote payload B/global | calls | alpha us |
| --- | --- | --- | --- |
| 1 | 79,382.43 | 2 | 69.36 |
| 2 | 158,764.87 | 2 | 69.36 |
| 4 | 317,529.74 | 2 | 69.36 |
| 8 | 635,059.47 | 2 | 69.36 |
<!-- end:coalesced -->

**At the stipulated same alpha per exchange, A wins at every requested k; there is no flip.** The constant-alpha
model gives A one alpha and B two alphas, irrespective of those small payload differences. This is an
assumption for comparison: an allreduce measurement does not measure all-to-all latency, and the largest
payload here exceeds the alpha report's measured payload range. Do not quote these as observed A2A timings.

Only under an additional **perfectly balanced-home** assumption, a bandwidth-sensitive *ring-reference*
model with per-rank send bandwidth `b` in B/µs gives
`T_A=alpha+B_A/rank/b` and `T_B=2alpha+B_B/rank/b`. The pairwise version crosses only when
`k > alpha*b/(saving_bytes_per_k)`. The saving and the maximum b that permits a flip by kmax are printed in
the policy table. This relaxation does not describe a single-home draft. Neither b nor A2A alpha was supplied,
so a hardware crossover k cannot be established.
Owner coalescing changes the byte coefficient, not the extra exchange phase.

There is also a state-layout difference: B returns to home ranks. To feed the current replicated next-layer
path, add a broadcast/allgather of the combined result. The policy table gives the extra-phase cost. A
different sharded next-layer design could avoid it, but must be evaluated as a different complete graph.

The policy table prints both MoE-stack collective floors and whole-target-graph floors: the existing target
plan also sums the attention output in each layer and has a head argmax allreduce
(`superinfer/mpk/builders/tp_shard.py:199`, `:210`). For B's idealized home-layout comparison, replace only the
MoE sum by dispatch+return; restoring replication adds another MoE exchange phase. Attention, HBM work and
launch/control costs are additional to these collective-only floors.

## 6. Prefetch/block policy (implementation proposal)

Keep immutable weights in expert-major records: `[W13 codes | W13 scales | W2 codes | W2 scales]`, with whole
rows and scale groups kept intact. Both projections' sizes and the total are printed above. Packing is
independent of k: **never replicate an expert's weight record k times**. The current runtime binds code and
scale tensors separately (`R/persistent_kernel.py:2568`); contiguous records plus transfer descriptors are
proposed additions, not the current checkpoint layout.

After each target router, sort/compact selected pairs into an active expert list plus per-expert
`(token ID, slot ID, FP32 route weight)` rows. Keep a bounded pool of expert activation slabs. Each slab has
SoA regions for BF16 input H, gate/up 2I, post-SwiGLU I, and W2 output H, followed by row metadata. The input
region is contiguous per expert and includes only its selected rows; store each result back through its
original token/slot mapping before weighted combine. Shared computation runs independently and joins the
combine once. Metadata and sparse scatter must become dependencies, so no consumer observes a half-filled
slab.

Reserve **maximum-k capacity** per active-expert slab and pass the actual row count; refill the *contents*,
without resizing/refilling the allocation during a verify step. An expert can receive every token in a
draft, even though the average M is close to unity. Maximum-k sizing handles such correlated routing safely,
with an explicit guard for lengths beyond capacity. For variable shorter drafts, issue transfers for the
actual filled prefix and execute the actual M; spare capacity is allocation waste, not mandatory transferred
bytes. Rows grow with target-token count, not accepted-token count learned afterward.

The row record uses `4H+6I+12` bytes. Activation regions are naturally aligned for these dimensions; round
the maximum-length metadata region to the next alignment boundary. The policy table prints the slab size,
alignment padding, and the pool capacity `q*kmax` slabs. That pool bounds the number of distinct experts for
one draft on one card; an EP rank can require the same capacity in the all-local worst case, so do not size
it from the fractional mean. “Global reserved-pool slack” below refers to the single-card pool, not the sum
of the separately reserved EP pools. Expected *active-slab* slack divided by P does describe one EP rank.

```text
active-slab slack(k) = U(k)*slab_bytes - qk*row_bytes
reserved-pool slack(k) = q*kmax*slab_bytes - qk*row_bytes
```

<!-- generated:blocks -->
| k | expected active-slab slack B/global | expected active-slab slack B/EP rank | reserved-pool slack B/global |
| --- | --- | --- | --- |
| 1 | 1,441,464.00 | 180,183.00 | 12,972,984 |
| 2 | 2,857,188.00 | 357,148.50 | 12,767,088 |
| 3 | 4,247,574.19 | 530,946.77 | 12,561,192 |
| 4 | 5,613,018.47 | 701,627.31 | 12,355,296 |
| 5 | 6,953,910.55 | 869,238.82 | 12,149,400 |
| 6 | 8,270,634.07 | 1,033,829.26 | 11,943,504 |
| 7 | 9,563,566.67 | 1,195,445.83 | 11,737,608 |
| 8 | 10,833,080.06 | 1,354,135.01 | 11,531,712 |
<!-- end:blocks -->

For the adversarial repeated-expert pattern, active-slab slack at the shortest and maximum lengths is printed
below and checked by an explicit CPU plan. For independent tokens, many experts have only one row, so the
maximum-k reserve wastes more space; the table quantifies that cost. This bounded activation reserve avoids
a critical-path allocation/refill decision and is small relative to the routed weight union. Weight-cache
capacity is a separate budget and must not be inferred from activation-slab bytes. Pipelining another layer
needs another pool or an explicit lifetime barrier; the table sizes one live layer only.

Use static maximum-k task slots with inactive-slot guards for a first persistent implementation; the policy
table gives the routed task-slot bound. Maintain dependencies for prefetched record readiness, filled row
count, W13→SwiGLU→W2, and final combine. Implement a cache-aware active-M packed consumer before expecting
the union-bandwidth bound. Reusing the existing per-token row-dot loop does not create that reuse.

<!-- generated:policy_constants -->
| quantity | value |
| --- | --- |
| BF16 W13 / W2 fixed-stride grid tasks | 360 / 320 |
| proposed 128-column tiles, W13 / W2 / sum | 36 / 40 / 76 |
| max-k static proposed W13 / W2 / sum task slots | 1728 / 1920 / 3648 |
| tasks: norm / gate / top-k / shared W13 / shared act / shared W2 / combine | k / 48 / 1 / 128 / 48 / 128 / 64k |
| row B / expert slab B / per-slab padding B | 34,316 / 274,560 / 32 |
| slabs in fixed pool / pool B | 48 / 13,178,880 |
| six identical experts: k=1 / k=8 active-slab slack B | 1,441,464 / 192 |
| A / B MoE-stack collective floor us | 1387.20 / 2774.40 |
| target graph A / B collective calls; alpha us | 81 / 121; 2809.08 / 4196.28 |
| A2A + restoring replication, calls / us per layer | 3 / 104.04 |
| balanced-home ring-versus-A2A saving B/rank per k | 4,480 |
| balanced-home bandwidth permitting crossover by kmax, B/us | 1033.449 |
<!-- end:policy_constants -->

The CPU acceptance checks release-header byte sums, exact union-distribution arithmetic, local pair counts,
explicit route/slot coverage, maximum-length guards, unique weight intervals, output-tile counts, all slab
waste values, the real packed registrar's grids, pinned native constants, communication byte scopes, and every
generated report table. It validates the arithmetic and proposed plan; GPU legality, cache behavior,
prefetch overlap and performance remain unmeasured.

Acceptance on this worktree: the reproduction check matched every generated table, the combined CPU command
above passed **52 tests**, and Ruff passed for the reproducer and its test file.

Post-commit comparison: [the cross-check supplement](dspark-tiles-crosscheck-b.md) corrects the routed-only
A2A table's scope by including every rank's shared partial, reconciles alignment and task-count boundaries,
and refines the variable-length arena policy. The independent calculations were committed before that
comparison; the supplement also supplies a conditional whole-target weight-inventory scenario.
