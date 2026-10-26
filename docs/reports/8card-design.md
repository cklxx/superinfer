# 8-card design for DeepSeek-V4.1 on MPK: attention TP=8, MoE EP=8, replicated routing

Brief: `docs/brief-8card-parallel.md` (main `29567b2`). Owner: LEAD3. Design only: no code, no rental.
Sources:
- **Config:** `tests/server/models/checkpoints/deepseek_v4_1/config.json` (`text_config`).
- **Tensors:** `tests/server/models/checkpoints/deepseek_v4_1/tensors.tsv` (branch `wcheck` `12be847`). It is the
  release's 1613 tensors (vision tower excluded), read from the index and all 48 shard headers.
- **Mirage tree:** pinned at `superinfer/mpk/adapters/mirage/runtime/` (lead3 `32851e4`).
- **Byte figures:** the script that produced them is `lab/runs/8card/mem.py` (not committed with this report).

## The three answers (kailun)

1. **Is one stream per card (单流, 8 independent replicas) viable? No.**
   - The weights are 509.32 GB as released (FP8/FP4), against one card's 0.85 × 141 = 119.85 GB budget.
   - 509.32 / 119.85 = 4.25, so one replica needs at least 5 cards even packed.
   - Widened to BF16 the weights are 1525.52 GB, which needs 13 cards.
   - So DP over single cards is ruled out. Correction to the brief: the release is 48 shards and 510.29 GB on
     disk, not "475 GB bf16 (90 shards)".
2. **TP+EP, and how to split it (怎么分配): attention TP=8, MoE EP=8. Routing is replicated, so there is no
   all-to-all.**
   - **Attention, TP=8:**
     - each card owns 8 of the 64 query heads;
     - each card owns exactly one of the 8 `o_groups`, so `wo_a` needs no communication;
     - each card owns 1024 of `wo_b`'s 8192 input columns, followed by one allreduce of 5120 bf16.
   - **Shared KV path, replicated:** V4.1 has one KV head (`num_key_value_heads` 1, `head_dim` 512), so the
     KV path cannot be split by head. Every card keeps the full KV path and the full KV cache:
     - `wkv`, the compressor and the whole indexer;
     - the full KV cache, which is 6.50 MB for in 2048 / out 256.
   - **Experts, EP=8:** each card holds 48 contiguous routed experts (384 / 8). The shared expert is split by
     TP=8, 288 of its 2304 columns per card.
   - **Routing, replicated:** after the attention allreduce every card already holds the token's hidden state.
     So every card runs the router itself, computes only the selected experts it owns, and joins one allreduce
     of 5120 bf16 that sums the routed and shared partials.
3. **Is attn TP + MoE EP right for V4.1, rather than attention EP (that is, DP)? Yes, for batch-1 latency.**
   - DP attention plus EP all-to-all is DeepSeek's throughput layout. At batch 1 it leaves 7 of 8 cards idle
     in attention.
   - It needs 93,120 B per token per layer of all-to-all, against 20,480 B of allreduce payload for TP+EP.
   - Mirage has no all-to-all implementation: `multigpu.py:121` is an abstract class, and `:200-203` is empty.
   - Switch to DP-attn + EP all-to-all only when the batch reaches at least 8 and a Mirage all-to-all exists.

## Memory per card (weights from the shard headers; division applied)

GB = 10^9 B. Rule: `/ 8` means sharded over the 8 cards; "replicated" means every card holds all of it.

| group | stored (release) GB | BF16-widened GB | per card: rule | per card stored GB | per card BF16 GB |
|---|---:|---:|---|---:|---:|
| embedding | 1.32 | 1.32 | replicated | 1.32 | 1.32 |
| lm head | 1.32 | 1.32 | replicated (no vocab-parallel argmax: Mirage has no allgather, `multigpu.py:248`) | 1.32 | 1.32 |
| attention per head: `wq_b`, `wo_a`, `wo_b`, `attn_sink` | 4.70 | 9.40 | / 8 | 0.59 | 1.17 |
| attention shared KV path: `wq_a`, `wkv`, compressor, indexer, norms | 0.45 | 0.86 | replicated (one KV head) | 0.45 | 0.86 |
| hyper-connections `hc_*` (F32) | 0.16 | 0.16 | replicated | 0.16 | 0.16 |
| router `gate.*` | 0.16 | 0.16 | replicated | 0.16 | 0.16 |
| shared expert | 1.42 | 2.83 | / 8 (288 of 2304 columns, 9 FP8 blocks of 32) | 0.18 | 0.35 |
| routed experts (40 × 384 × 18,800,640 B) | 288.78 | 1087.16 | / 8 (48 experts) | 36.10 | 135.90 |
| Engram tables (layers 1, 14; FP8, 384M rows × 256) | 202.76 | 393.23 | / 8 by row | 25.34 | 49.15 |
| Engram projections | 0.32 | 0.63 | replicated | 0.32 | 0.63 |
| MTP (3 speculative layers) | 7.93 | 28.46 | / 8 (as the main layers) | 0.99 | 3.56 |
| **weights total** | **509.32** | **1525.52** | | **66.93** | **194.58** |

| per-sequence state, in 2048 / out 256 = 2304 positions | bytes | per card |
|---|---:|---|
| window cache: 40 layers × 128 rows × 528 B (512 E4M3 + 16 UE8M0) | 2,703,360 | replicated |
| compressed KV: (3 sources at ratio 2 × 1152 + 1 at ratio 1 × 2304) × 528 B | 3,041,280 | replicated |
| index-K cache: the same 5760 rows × (128 + 4) B | 760,320 | replicated |
| **KV total** | **6,504,960 (6.50 MB)** | ×8 across the node = 52.0 MB |

What the table decides:
- **Packed weights:** 66.93 GB per card. That fits 119.85 GB, with 52.92 GB left for KV, activations and
  NVSHMEM buffers.
- **BF16 weights:** 194.58 GB per card does not fit. So the SM90 packed-operand path is required before any
  8-card run. Today the Mirage adapter refuses packed weights by name (`adapters/mirage/bind.py:144`).
- **The plan-only figure:** lead3's `packed_measure` gives 38.27 GB per shard. The difference to 66.93 GB is
  Engram (25.66 GB), MTP (0.99 GB), the replicated head and embedding, and TP versus PP placement.

## Communication per decode token (batch 1)

| collective | where | count per token | payload | bytes sent per card (ring 2(N−1)/N) | Mirage today |
|---|---|---:|---:|---:|---|
| allreduce, sum | after `wo_b` (attention output) | 40 | 5120 × 2 = 10,240 B | 17,920 | `allreduce_layer` `persistent_kernel.py:2650`; NVSHMEM tile allreduce, NVLS one-shot pull (`tasks/hopper/allreduce.cuh:57`, TaskType 302 `runtime_header.h:218`); picked when VMM + multicast + P2P are present (`multigpu.py:225-229`), else allgather+reduce (`:231`) |
| allreduce, sum | after the routed + shared expert partials | 40 | 10,240 B | 17,920 | same task |
| Engram row gather by hash | layers 1, 14 | 2 | 24 rows × (256 + 8) B = 6,336 B (the fused projection's input width is 6144 = 24 × 256) | ≤ 6,336 | **none**: needs a new NVSHMEM get task (DeepInfer uses DeepEP `EngramBuffer`, `engram.py:14`, `:221`) |
| **total** | | **80 allreduces + 2 gathers** | | **1,433,600 B + 12,672 B** | |

Two other placements, for comparison:
- **All-to-all EP (rejected for batch 1):** dispatch 6 × (5120 + 160) = 31,680 B and combine 6 × 5120 × 2 =
  61,440 B per layer. That is 3,724,800 B per token over 40 layers, and Mirage has no task for it.
- **Pipeline shards (lead3's `launch-n` today, rejected for 8 cards):** each cut carries the 4 × 5120 bf16
  residual, 40,960 B. Each cut also carries whole compressed caches (`docs/launch-n-summary.md` item 3). At
  batch 1 only 1 of 8 stages works at a time, so PP adds no per-token speed.

Latency budget:
- **Bandwidth:** 1.43 MB per card at NVLink 4's 450 GB/s per direction is 3.2 µs per token. So bandwidth does
  not decide anything.
- **Allreduce latency decides it:** 80 × t_AR. At an assumed 3–10 µs per small NVLS allreduce, that is
  0.24–0.80 ms per token.
- **Not measured:** that range is not measured on this tree. G8's per-kernel table measures it, and it is the
  only number here that needs the 8 cards.

## Failure modes

- **A token routes to no expert on a card:** P(none of the 6 selected among a card's 48) = C(336,6) / C(384,6)
  = 0.446, for each card, layer and token.
  - That card must still enter the MoE allreduce, contributing its shared-expert slice. Otherwise all 8 ranks
    deadlock.
  - Mirage's MoE tasks must signal their events even with zero routed rows. This is unproven, test 4 below.
- **Uneven load:** with replicated routing the bytes moved are always even (one 10,240 B allreduce). Only the
  compute is uneven.
  - The largest per-card count of local experts is: 1 with p 0.079, 2 with 0.699, 3 with 0.200, 4 with 0.021,
    5 with 0.001. Its expected value is 2.17, against a mean of 0.75. (Uniform routing, 200,000 samples.)
  - So each MoE layer waits on a card computing about 2.2 experts, 2.9× the mean.
  - The `noaux_tc` bias balances load over many tokens, not within one token.
- **Batch is limited to 1 today**, for two reasons:
  - `max_batch_size: int = 1` (`superinfer/engine/mpk.py:37`).
  - The five front-end SIMT tasks and `v41_inverse_rope` read the position from request 0's paged-KV metadata
    only (`docs/glue6-fe-summary.md:26`). Raising the engine limit without changing those tasks would rotate
    every request at request 0's position.
- **One rank faults:** NVSHMEM needs all 8 ranks at initialisation, and every token has 80 synchronisation
  points. A rank that dies hangs the other 7 inside the persistent kernel. The CPU ranks raise naming the rank
  (`tests/mpk/test_ranks.py`); the device path has no watchdog.
- **No multicast:** without VMM + multicast the selection falls back to allgather+reduce (`multigpu.py:231`).
  That reads 8 × 10,240 B per allreduce instead of one pull.
- **Not specific to 8 cards, but they invalidate any token check:**
  - the RoPE tables are wrong since `e96c28b` (max |cos| error 0.605 on window layers, 2.0 on compressed);
  - hyper-connections, Engram and candidate blocks are unmodelled (`deepseek_v4_1.py` `_UNMODELED_SPARSE`).

## Which hard limit changes first (brief item 5)

1. **Per-rank sharding in the builder comes first.**
   - `world_size` and `mpi_rank` (`wire.py:729`, `persistent_kernel.py:672-673` defaults) have nothing to
     carry until the plan contains a TP/EP shard and its allreduce ops.
   - Sharding is pure arithmetic and can be checked fully on the CPU.
2. **`world_size` / `mpi_rank` and the NVSHMEM build come second.**
   - `use_nvshmem = world_size > 1` (`persistent_kernel.py:522`) switches on `-DUSE_NVSHMEM -ccbin=mpic++`
     (`:352-365`).
   - This needs the plan from step 1 and an NVSHMEM install on the node.
3. **`max_batch_size` comes last.**
   - It is a throughput limit, not a correctness or latency limit.
   - It cannot move until the batch-1 glue tasks above take a per-request position.

## Ordered task list

"1 H200" means a single card can verify the task. "8 H200" means it needs the collective.

| # | task | acceptance test | verifies on |
|---|---|---|---|
| 1 | Builder: `shard_tp_ep(plan, rank, 8)` emits each rank's ops: 8 heads, 1 `o_group`, a `wo_b` slice, 48 experts, a 288-column shared-expert slice, and `allreduce` ops at the 2 boundaries per layer | CPU: the shards' weights partition the plan's TP/EP weights exactly (sum of bytes = table above, 66.93 GB per rank packed); each rank has 80 allreduce ops | CPU |
| 2 | CPU adapter runs 8 in-process TP/EP ranks with an in-process sum for the allreduce | logits bit-identical to world 1 on the tiny checkpoint and on an all-sparse synthetic; P(zero local experts) is exercised (a seeded token routed off rank 3) | CPU |
| 3 | SM90 packed operand path: FP8 block-32 linear, FP4 row-32 MoE (`moe_w13_fp8_layer` exists, `persistent_kernel.py:2078`; FP4 does not) | device output equals deepinfer `dequantize_checkpoint_weight` then BF16 GEMM, per op; `adapters/mirage/bind.py:144` no longer refuses | 1 H200 |
| 4 | MoE tasks with zero local routed rows still complete and signal | 1-card run of a shard whose routing selects no local expert: the kernel finishes, output = shared-expert slice | 1 H200 |
| 5 | Wire `world_size`/`mpi_rank` from the shard (replacing `wire.py:729`), build with NVSHMEM | `--compile-only` with `USE_NVSHMEM` for rank 0 of 8; registered allreduce tasks = 80 | 1 H200 (compile), CPU (registration count) |
| 6 | Engram row gather by hash (new NVSHMEM get task), or Engram left refused by name | gather of 24 rows per token per engram layer equals a host gather on the same hashes | 8 H200 (2 H200 for a smaller check) |
| 7 | 8-rank launch, decode only | 8 ranks reach `/health`; rank 0's first 32 ids equal the CPU 8-rank ids from task 2 on the same synthetic checkpoint | 8 H200 |
| 8 | Measure t_AR and per-token latency | G8 table: 80 allreduces per token with their µs; per-token ms against the 0.24–0.80 ms budget | 8 H200 |
| 9 | Per-request positions in the glue tasks, then `max_batch_size > 1` | batch 2 equals two batch-1 runs id for id | 1 H200 |

Tasks 1, 2 and 5's registration count can be done today without a card. Tasks 3 and 4 need one H200. Tasks 6–8
need the 8 cards. Before the 8-card rental (task 7), two more conditions should hold: the RoPE fix (GLUE6
task B), and task 2's CPU ids as the reference. Otherwise its token check fails for a known reason.

VERDICT: 8×H200 = attention TP=8 (8 heads and 1 o_group per card) + MoE EP=8 (48 experts per card, replicated
routing, no all-to-all), 66.93 GB packed per card against 119.85 GB, 80 allreduces of 10,240 B per token on
Mirage's existing NVSHMEM tile allreduce. Single-stream per card is impossible (509.32 GB needs at least 5
cards); BF16 is impossible (194.58 GB per card); the first change is builder sharding (task 1, CPU).
