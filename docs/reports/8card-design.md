# 8-card design for DeepSeek-V4.1 on MPK: the fastest single stream, derived

Brief: `docs/brief-8card-parallel.md`, revised (main `8b69b87`). Objective (kailun): 单流跑得最快, i.e. batch 1, one
request, one token per step. TP and EP are outputs of this derivation, not inputs. Design only: no code, no rental.
This version replaces the earlier one (`debee8a`), which started from attention TP=8 + MoE EP=8 as a premise.

Sources and conventions:
- **Config:** `config.json` (`tests/server/models/checkpoints/deepseek_v4_1/config.json`).
- **Tensors:** the release's tensor table, `tensors.tsv`: 1613 tensors from the index and all 48 shard headers,
  branch `wcheck` `12be847`.
- **Mirage tree:** pinned at `superinfer/mpk/adapters/mirage/runtime/` (lead3 `debee8a`).
- **Scripts:** `scripts/8card/mem.py` (over `tensors.tsv` and `config.json`) and `scripts/8card/lat.py`; both
  reproduce every number below. GB = 10^9 B.

## 0. The checkpoint size, and what blocks loading it

- **Size:** the pinned revision's headers sum to **509.32 GB** as stored (FP8 E4M3 with 32×32 UE8M0 blocks; FP4
  E2M1 experts with row-32 UE8M0 scales). The index total is 510,286,023,000 B over 48 shards, which includes
  the vision tower. The brief's 475 GB over 90 shards is a different revision or count; §2 shows the
  recommendation holds under both figures.
- **Loading blocks first:**
  - The default builder path is BF16-only. `weights.map_parameters` raises `DtypeMismatchError`
    (`superinfer/mpk/builders/weights.py:290`, `:319`).
  - lead3 can keep the weights packed on CPU (`map_parameters(packed_weights=True)`, packed-w). But the Mirage
    adapter refuses a packed weight by name (`superinfer/mpk/adapters/mirage/bind.py:144`).
  - Mirage's own FP8 tasks use a different scale layout: float32 scales per 128 columns (`linear_fp8_layer`
    `persistent_kernel.py:2187`; `moe_w13_fp8_layer` `:2078`, "the scale factor is fixed to 128"). V4.1 uses
    UE8M0 per 32×32. No FP4 task exists.
  - Widening to BF16 gives 1525.52 GB, which §2 rules out on 8 cards. So task 1 is the packed operand path,
    before any parallelism.

## 1. The objective function

At batch 1, every decode step is bound by HBM traffic plus synchronisation; FLOPs are a few per byte read. On
`N` cards, with attention tensor-parallel over `t` cards and routed experts spread over `e` cards, one token
costs:

```
T(N,t,e) = B(N,t,e) / (η · BW)  +  n_AR(N,t) · α  +  n_G · α_G

B = Σ_layers [ A_head/t + A_kv + R + H + KV + E_max(e)·X + S/e ]  +  P_engram  +  V/N
```

| term | meaning | value (per layer unless noted) | source |
|---|---|---:|---|
| `A_head` | per-head attention weights: `wq_b`, `wo_a`, `wo_b`, `attn_sink` | 117.5 MB | tensors.tsv |
| `A_kv` | the shared KV path: `wq_a`, `wkv`, compressor, indexer, norms. With one KV head (`num_key_value_heads` 1) it cannot be split by head | 11.25 MB | tensors.tsv |
| `R`, `H` | router `gate.*`; hyper-connection `hc_*` (F32) | 3.9 MB, 3.9 MB | tensors.tsv |
| `KV` | KV rows read: window 128 + top-k 512, × 528 B. Every TP card reads all of them | 0.34 MB | config |
| `X` | one routed expert, packed (`w1`, `w2`, `w3` + scales) | 18.80 MB | tensors.tsv |
| `E_max(e)` | expected largest number of a token's 6 experts that land on one card. The step waits for that card | 6.00 / 3.93 / 3.23 / 2.81 / 2.56 / 2.40 / 2.27 / 2.17 for e = 1…8 | simulated, 10^5 tokens, uniform routing |
| `S` | shared expert, split across the `e` cards | 35.5 MB | tensors.tsv |
| `P_engram` | Engram fused projection (layers 1, 14), replicated; read once per token | 0.32 GB per token | tensors.tsv |
| `V` | lm head, vocab-parallel over `N` (argmax: see the AR count) | 1.32 GB per token | tensors.tsv |
| `n_AR` | 40 · [t>1] after `wo_b` + 40 · [N>1] after the MoE combine + 1 · [N>1] for the head argmax | 0, 41 or 81 | design |
| `n_G` | Engram row gathers by hash, 24 rows × 264 B, on layers 1 and 14 | 2 if N>1 | config, tensors.tsv |
| `BW`, `η` | H200 HBM 4.8 TB/s; η is the fraction the persistent kernel achieves | η assumed 0.6 | **to measure** |
| `α`, `α_G` | latency of one 10,240 B allreduce over N cards, and of one gather | 3–10 µs assumed | **to measure** |

Head argmax without an allgather (Mirage has none: `multigpu.py:248`): each card writes its local (max, index) in
its own slot of an N × 8 B buffer, zeros elsewhere, and one allreduce sum is the gather. That is one extra AR of
64 B.

## 2. The search space

Memory per card:

```
M = 4.70/t + 0.45 + 0.32 + 1.32 (embed) + 1.32/N (head) + 1.42/N (shared) + ⌈384/N⌉ · 40 · X + 202.76/N (Engram) + 0.32  GB
```

The budget is `0.85 × 141 = 119.85 GB` (`HBM_FRACTION`, `adapters/mirage/bind.py:17`, `:48-49`), with 2 GB reserved for
KV, activations and NVSHMEM buffers.

Constraints on the search space:
- **`t`:** `t` must divide both the 64 heads and the 8 `o_groups`, so `t ∈ {1,2,4,8}`, with `t ≤ N`.
- **`e`:** `e = N`. Spreading experts over fewer cards only raises both `M` and `E_max`, so every `e < N` cell is
  dominated.
- **`t` not dividing `N`:** when `t` does not divide `N`, the cards outside a TP group join the attention
  allreduce with zeros, so they still receive the hidden state for routing.

T is given at η = 0.6, for α = 3 µs and α = 10 µs.

| N | t | e | M per card GB | fits 119.85? | B per token GB | n_AR + n_G | T ms (α 3 µs) | T ms (α 10 µs) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 1 | 1 | 501.39 | **no** (+381.5) | 13.056 | 0 | (4.533) | (4.533) |
| 2 | 1 | 2 | 254.25 | **no** (+136.4) | 10.129 | 43 | (3.646) | (3.947) |
| 2 | 2 | 2 | 251.90 | **no** (+134.1) | 7.779 | 83 | (2.950) | (3.531) |
| 3 | 1 | 3 | 171.87 | **no** (+54.0) | 9.145 | 43 | (3.304) | (3.605) |
| 3 | 2 | 3 | 169.52 | **no** (+51.7) | 6.795 | 83 | (2.609) | (3.190) |
| 4 | 1 | 4 | 130.68 | **no** (+12.8) | 8.598 | 43 | (3.115) | (3.416) |
| 4 | 2 | 4 | 128.33 | **no** (+10.5) | 6.248 | 83 | (2.419) | (3.000) |
| 4 | 4 | 4 | 127.15 | **no** (+9.3) | 5.073 | 83 | (2.011) | (2.592) |
| 5 | 1 | 5 | 106.12 | yes | 8.280 | 43 | 3.004 | 3.305 |
| 5 | 2 | 5 | 103.77 | yes | 5.930 | 83 | 2.308 | 2.889 |
| 5 | 4 | 5 | 102.59 | yes | 4.755 | 83 | 1.900 | 2.481 |
| 6 | 1 | 6 | 89.49 | yes | 8.062 | 43 | 2.928 | 3.229 |
| 6 | 2 | 6 | 87.14 | yes | 5.712 | 83 | 2.232 | 2.813 |
| 6 | 4 | 6 | 85.96 | yes | 4.537 | 83 | 1.824 | 2.405 |
| 7 | 1 | 7 | 77.83 | yes | 7.902 | 43 | 2.873 | 3.174 |
| 7 | 2 | 7 | 75.48 | yes | 5.552 | 83 | 2.177 | 2.758 |
| 7 | 4 | 7 | 74.30 | yes | 4.377 | 83 | 1.769 | 2.350 |
| 8 | 1 | 8 | 68.89 | yes | 7.774 | 43 | 2.828 | 3.129 |
| 8 | 2 | 8 | 66.54 | yes | 5.424 | 83 | 2.132 | 2.713 |
| 8 | 4 | 8 | 65.37 | yes | 4.249 | 83 | 1.724 | 2.305 |
| **8** | **8** | **8** | **64.78** | yes | **3.662** | 83 | **1.520** | **2.101** |

What the table rules out:
- **One card (单卡) is infeasible.** One card would be the fastest arrangement if the model fitted, but it
  needs 501.39 GB against 119.85 GB.
- **N = 4 is infeasible:** at least +9.3 GB over budget. N = 5 is the smallest card count that fits.
- **Under the brief's 475 GB:** 34 GB less in total, about 8.5 GB per card at N = 4. With a 143 GB card (budget
  121.55 GB), cell (4,4,4) then fits with about 1 GB to spare. Even then it is 2.011 ms, 0.49 ms slower than
  (8,8,8).
- **BF16 weights are ruled out on 8 cards:** 194.6 GB per card at (8,8,8).

The table excludes MTP: 3 speculative layers, 7.93 GB packed, 0.99 GB per card at N = 8. They fit in every
feasible cell, and are a separate lever (multi-token prediction), outside this objective's batch-1 step.

## 3. Recommendation and its margin

**N = 8, attention TP = 8, routed experts over EP = 8, with replicated routing.** That means:
- each card gets 8 heads and one `o_group`;
- each card gets 48 experts and 288 shared-expert columns;
- the KV path is replicated;
- there are 80 allreduces of 10,240 B per token, plus one 64 B argmax allreduce and 2 Engram gathers;
- there is no all-to-all.

TP8/EP8 is the table's minimiser, not a premise. The margins:

| runner-up | ΔT | why | depends on α? |
|---|---:|---|---|
| (8, 4, 8) | −0.204 ms (−11.8% at α 3 µs; −8.9% at 10 µs) | 0.587 GB less attention read per token | no: the same 83 syncs |
| (5, 4, 5), the fewest feasible cards | −0.380 ms (−20.0% / −15.3%) | E_max 2.56 → 2.17 and the shared/head/Engram splits | no: the same syncs |
| (8, 1, 8), no attention TP | −1.308 ms at α 3 µs | 4.112 GB less read | yes. TP=1 wins only if α > 35.7 µs per allreduce (1.428 ms over 40 fewer allreduces) |

What else falls out:
- **All-to-all EP loses.** With DP attention and EP all-to-all, at batch 1 seven cards idle in attention. The
  tokens move 93,120 B per layer (dispatch 31,680 + combine 61,440) instead of 20,480 B of allreduce. And Mirage
  has no all-to-all: `multigpu.py:121` is abstract, `:200-203` is empty.
- **Pipeline sharding loses.** That is lead3's `launch-n`, with its 8 stages. It runs one stage at a time, so a
  token reads the same 13.06 GB as one card, about 4.5 ms. Each cut also moves 40,960 B of residual plus the
  compressed caches (`docs/launch-n-summary.md` item 3). It does not minimise T.
- **The allreduce exists.** It is `allreduce_layer` (`persistent_kernel.py:2650`): an NVSHMEM tile sum-reduce,
  NVLS one-shot pull (`tasks/hopper/allreduce.cuh:57`, TaskType 302 `runtime_header.h:218`). Mirage picks it when
  VMM, multicast and P2P are present (`multigpu.py:225-229`), else allgather+reduce (`:231`). NVSHMEM builds
  when `world_size > 1` (`persistent_kernel.py:522`, `:352-365`).

## 4. KV cache under each split

- **Size:** for in 2048 / out 256, one sequence's caches are 6,504,960 B:
  - window 40 × 128 × 528 = 2,703,360;
  - compressed (3 × 1152 + 2304) × 528 = 3,041,280;
  - index-K 5760 × 132 = 760,320.
- **It cannot be split by head.** There is one KV head, so every card in a TP group keeps the full caches and
  reads the same rows. That is 0.34 MB per layer, 13.5 MB per token per card, 0.37% of B at (8,8,8). The index
  scan adds 2.4 MB at 2304 positions and 69 MB at 64k positions (8 index layers × 65,536 × 132 B), still under 2%
  of B.
- **Replication costs:** 7 × 6.50 MB = 45.5 MB of extra HBM across the node, plus redundant `wkv`, compressor and
  indexer GEMMs: `A_kv`, 11.25 MB per layer read on every card. That is 0.450 GB per token, 12% of B at (8,8,8).
- **It forces nothing.** It does mean `A_kv` is the largest term TP cannot shrink: 11.25 MB against 14.7 MB of
  `A_head/8` per layer.

## 5. Measured versus derived

Derived on paper:
- every byte count;
- feasibility;
- the ranking among cells with equal sync counts, because α cancels.

Two numbers must be measured:
- **η** (achieved HBM bandwidth of the packed FP8/FP4 tasks inside the persistent kernel). It scales every T,
  and it decides the absolute ms.
- **α** (one 10,240 B NVLS allreduce over 8 H200). The recommendation only flips to TP = 1 if α > 35.7 µs.

The smallest rental that settles both, in order:
1. **1 × H200, about 30 min** (about $1.75 at the $3.4967/h in `docs/cost-ledger.md` row 1a). Run rank 0 of the
   8-way plan (all 40 layers at its 1/8: one TP slice, 48 experts, 64.78 GB) with the collectives stubbed. Per-op µs against bytes
   gives η. This alone fixes the absolute T, because the ranking does not depend on η.
2. **8 × H200, about 15 min** (about $7). Measure α and the end-to-end per-token ms. This only confirms; the
   decision flips only above α = 35.7 µs.

## 6. Ordered tasks

"CPU" means it can be checked without a card; "1×H200" means one card verifies it; "8×H200" means it needs the
collective.

| # | task | acceptance test | verifies on |
|---|---|---|---|
| 1 | **Packed operand path, so the real checkpoint loads.** SM90 FP8 linear with 32×32 UE8M0 scales, and an FP4 row-32 MoE. Mirage's FP8 tasks take 128-column float32 scales (`persistent_kernel.py:2187`, `:2078`), and FP4 has none. Interim: requantise FP8 to 128-block f32 at load (lossy where 32-blocks of one 128-block differ in exponent). Requantising the experts to FP8 instead of FP4 gives 560.57 GB and still fits (8,8,8) at about 98.8 GB per card, but adds 1.54 GB per token (+0.53 ms) | per op, the device output equals deepinfer `dequantize_checkpoint_weight` then a BF16 GEMM (atol at BF16 ulp); `adapters/mirage/bind.py:144` no longer refuses; `weights.py:290`/`:319` accept the release dtypes | 1×H200 |
| 2 | RoPE tables per layer kind (base theta on window layers, `compress_rope_theta` + YaRN on compressed), one implementation (the `e96c28b` regression) | `wcheck`'s `test_wired_weights.py` RoPE oracle passes on every RoPE op | CPU |
| 3 | Builder TP/EP shard: rank r of (8,8,8) gets 8 heads, `o_group` r, a `wo_b` slice, experts [48r, 48r+48), 288 shared columns, 1/8 head and Engram rows, plus 81 allreduce ops and 2 gathers | per rank, M = 64.78 GB ± 0.1; the shards' bytes partition the plan's split tensors exactly; replicated tensors appear on all 8 | CPU |
| 4 | CPU adapter runs 8 in-process ranks with an in-process sum for the allreduce, and the slotted argmax | logits bit-identical to world 1 on tiny and all-sparse synthetics; a seeded token with zero local experts on rank 3 completes | CPU |
| 5 | MoE tasks with zero local routed rows still complete and signal (P = 0.446 per card, layer and token) | 1-card run of a shard routed off-card: the kernel finishes, output = shared slice | 1×H200 |
| 6 | Wire `world_size`/`mpi_rank` from the shard (replacing `wire.py:729`), and build with NVSHMEM | `--compile-only` for rank 0 of 8 with `USE_NVSHMEM`; 81 registered allreduce tasks | CPU (count), 1×H200 (compile) |
| 7 | Measure η on rank 0 of 8 | per-op µs against bytes; predicted T recomputed with the measured η | 1×H200, about 30 min |
| 8 | Engram row gather by hash (NVSHMEM get), or Engram kept refused by name | gathered rows equal a host gather on the same hashes | 8×H200 |
| 9 | 8-rank decode: measure α and the per-token ms | `/health` on 8 ranks; rank 0's first 32 ids equal task 4's CPU ids on the same synthetic; per-token ms within ±20% of T(8,8,8) at the measured η and α | 8×H200, about 15 min |
| 10 | Retire pipeline shards for the device path (launch-n stays a CPU tool) | `--mpk-ranks` maps to (8,8,8) and not to pipeline stages | CPU |

Order:
- **Task 1 comes first:** without it no real-model number exists.
- **Tasks 2–4 and 6's count run on CPU now.**
- **Tasks 5 and 7 need one card.**
- **Tasks 8–9 need eight.**
- **Before task 9's rental:** tasks 2 and 4 must be in, so its token check has a reference that is not known to
  be wrong.

VERDICT: fastest single stream = N 8, TP 8, EP 8 with replicated routing: 64.78 GB per card, about 3.66 GB read per
token, 1.52 ms at η 0.6 and α 3 µs. It is 0.204 ms (11.8%) faster than TP 4 on 8 cards, and 0.380 ms faster than the
smallest feasible (N 5, TP 4). N ≤ 4 is ruled out by bytes (127.15 GB or more per card against 119.85). TP 1 wins only
if an allreduce costs more than 35.7 µs. Task 1, the FP8/FP4 packed operand path, blocks the real model and comes
first.
