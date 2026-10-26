# 8-card design for DeepSeek-V4.1 on MPK: the fastest single stream, derived

Brief: `docs/brief-8card-parallel.md`, revised (main `8b69b87`). Objective (kailun): 单流跑得最快, i.e. batch 1, one
request, one token per step. TP and EP are outputs of this derivation, not inputs. Design only: no code, no rental.
This version replaces the earlier one (`debee8a`), which started from attention TP=8 + MoE EP=8 as a premise.

**Revision 2026-10-26, measured α.** One 10,240 B allreduce over 8 × H200 costs **α = 34.68 µs** (NCCL, NV18,
NVLS available; flat from 2.5 to 40 KB; `docs/reports/alpha-measured-8xh200.md`, main `7f83b59`). The 3–10 µs
assumed below was 3.5–11.6× too low. At batch 1 the objective is now **collectives per token × α**, with the
bytes second: one collective costs as much time as reading 99.9 MB per card at η 0.6. The re-derivation is §1
(objective), §2.1 (every feasible cell at the measured α), §3.1 (re-ranking by collectives per token) and §7
(strict ownership: analysis-only). The sections in between are kept as derived, with the old α.

Sources and conventions:
- **Config:** `config.json` (`tests/server/models/checkpoints/deepseek_v4_1/config.json`).
- **Tensors:** the text-only release table, `tensors.tsv`: 1,613 folded rows from the index and all 48 shard
  headers, branch `wcheck` `12be847`. It excludes 266 vision/image tensors; complete checkpoint ownership uses
  `release-tensors.tsv` (1,879 folded rows). See [the independent audit](ownership-audit.md).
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

At batch 1, every decode step is bound by HBM traffic plus synchronisation; FLOPs are a few per byte read.
**At the measured α the synchronisation term dominates.** In the 81-collective (8,8,8) cut it is 81 × 34.68 µs =
2.809 ms, against 1.272 ms of HBM time (3.662 GB at η 0.6): 69% of the token. So an option is scored first by
`n_coll`, the collectives per token, and then by `B`. A collective is worth 99.9 MB of reads per card
(34.68 µs × 0.6 × 4.8 TB/s): removing one pays for itself unless it adds more than that. On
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
| `α`, `α_G` | latency of one 10,240 B allreduce over N cards, and of one gather | **34.68 µs measured** (NCCL, 8 × H200); 3–10 µs was assumed. `α_G` is taken equal to α (flat from 2.5 to 40 KB). Mirage's own NVSHMEM `allreduce_layer` is unmeasured | `alpha-measured-8xh200.md` |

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

### 2.1 Every feasible cell at the measured α

The same B and `n_AR + n_G`, with T recomputed at α 34.68 µs and η 0.6 (`lab/runs/own/alpha.py`, not committed),
sorted by T:

| N | t | e | B per token GB | n_AR + n_G | HBM ms | collectives ms | T ms (α 34.68 µs) | T at α 3 µs (above) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **8** | **8** | **8** | 3.662 | 83 | 1.272 | 2.878 | **4.150** | 1.520 |
| 8 | 1 | 8 | 7.774 | 43 | 2.699 | 1.491 | 4.191 | 2.828 |
| 7 | 1 | 7 | 7.902 | 43 | 2.744 | 1.491 | 4.235 | 2.873 |
| 6 | 1 | 6 | 8.062 | 43 | 2.799 | 1.491 | 4.291 | 2.928 |
| 8 | 4 | 8 | 4.249 | 83 | 1.475 | 2.878 | 4.354 | 1.724 |
| 5 | 1 | 5 | 8.280 | 43 | 2.875 | 1.491 | 4.366 | 3.004 |
| 7 | 4 | 7 | 4.377 | 83 | 1.520 | 2.878 | 4.398 | 1.769 |
| 6 | 4 | 6 | 4.537 | 83 | 1.575 | 2.878 | 4.454 | 1.824 |
| 5 | 4 | 5 | 4.755 | 83 | 1.651 | 2.878 | 4.529 | 1.900 |
| 8 | 2 | 8 | 5.424 | 83 | 1.883 | 2.878 | 4.762 | 2.132 |
| 7 | 2 | 7 | 5.552 | 83 | 1.928 | 2.878 | 4.806 | 2.177 |
| 6 | 2 | 6 | 5.712 | 83 | 1.983 | 2.878 | 4.862 | 2.232 |
| 5 | 2 | 5 | 5.930 | 83 | 2.059 | 2.878 | 4.937 | 2.308 |

What changes:
- **The spread collapses.** It was 1.520 to 3.004 ms (2.0×), and is now 4.150 to 4.937 ms (19%). Every cell
  pays at least 1.491 ms of collectives.
- **(8,8,8) and (8,1,8) are within 0.041 ms (1.0%).** The old threshold, TP 1 wins above α 35.7 µs, is 1.0 µs
  above the measured α. At the measured α the same tie in η: (8,1,8) wins if η > 0.618 (4.112 GB against 40
  collectives). η is unmeasured (task 7), so the measurement does not separate the two.
- **TP 2 is now the worst choice on every N:** it pays the full 83 collectives for the smallest byte saving.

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

### 3.1 Re-ranked by collectives per token, at the measured α

Every open option, ordered by collectives per token (`n_coll`). T = B / (0.6 × 4.8 TB/s) + n_coll × 34.68 µs:

| # | option | collectives per token | B per token GB | T ms | status |
|---:|---|---:|---:|---:|---|
| 1 | DSpark on (8,8,8): 83 per verify step + 11 drafter, over 3.29 tokens per step at p 0.75 | **28.6** | 3.66 + drafter, per step | **1.88** (2.21×; break-even p 0.235) | design only, `docs/reports/dspark-plan.md` |
| 2 | pipeline, 8 stages (`launch-n`) | 7 point-to-point hops | 13.056 | 4.776 (if a hop costs α) | retired for the device path (task 10) |
| 3 | (8,1,8): attention TP 1, EP 8 | 43 (40 combine + argmax + 2 Engram) | 7.774 | 4.191 | open; 68.89 GB per card |
| 4 | (8,8,8) replicated routing, the plan as it stands | 81 | 3.662 | **4.081** | the serving cut |
| 4′ | (8,8,8) with the 2 Engram gathers | 83 | 3.662 | 4.150 | the serving cut, once Engram is wired |
| 5 | (8,4,8) | 83 | 4.249 | 4.354 | dominated by row 4′ |
| 6 | strict ownership, the plan as it stands (§7) | 170 | 2.715 | **6.838** | analysis-only |
| 6′ | strict ownership with hyper-connections and Engram | 254 (252 + the 2 Engram gathers) | 2.715 | 9.751 | analysis-only |

The DSpark row assumes the drafter costs 11 collectives per step: 3 layers × 2 allreduces, plus one argmax for each
of the 5 sampled positions. A drafter replicated on every card (7.93 GB more per card, 72.7 GB in total) needs none:
2.35× at p 0.75, break-even p 0.143. At the old α, the break-even was p 0.470. Collectives make speculation
cheaper, because 83 collectives are paid once per verify step instead of once per token. The p ≈ 0.75 is the
dspark-plan's reading of the published acceptance; it is not measured on this model.

What the ranking says:
- **For a single stream on 8 cards the lever is fewer collectives per token, not fewer bytes.** Between the two
  layouts that serve today, (8,1,8) halves the collectives, and (8,8,8) reads 4.112 GB less. They tie to 1.0% (§2.1).
  Speculation divides every collective by the tokens accepted per step, and is the only option here below 4 ms.
- **The ranking among rows 3 to 6′ rests on NCCL's α.** Mirage serves through `allreduce_layer`, an NVSHMEM NVLS
  one-shot pull inside the persistent kernel, with no kernel launch per collective. Its α is unmeasured. Below
  35.7 µs (8,8,8) beats (8,1,8). Strict ownership needs it below 3.69 µs (170 vs 81), or 1.92 µs like-for-like
  (254 vs 83).
- **Recommendation, unchanged in shape and re-scored:** serve (8,8,8) replicated at 81 collectives, 4.081 ms per
  token predicted at η 0.6. Re-decide between it and (8,1,8) when task 7 gives η and task 9 gives Mirage's α. Then
  take DSpark as the next lever.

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
- **α** (one 10,240 B NVLS allreduce over 8 H200). **Measured with NCCL: 34.68 µs**
  (`docs/reports/alpha-measured-8xh200.md`). That is 1.0 µs below the TP = 1 threshold of 35.7 µs. Mirage's
  NVSHMEM `allreduce_layer` is still unmeasured, and task 9 measures it.

The smallest rental that settles both, in order:
1. **1 × H200, about 30 min** (about $1.75 at the $3.4967/h in `docs/cost-ledger.md` row 1a). Run rank 0 of the
   8-way plan (all 40 layers at its 1/8: one TP slice, 48 experts, 64.78 GB) with the collectives stubbed. Per-op µs against bytes
   gives η. This alone fixes the absolute T, because the ranking does not depend on η.
2. **8 × H200, about 15 min** (about $7). Measure α and the end-to-end per-token ms. NCCL's α is done
   (34.68 µs, $14.30). What remains is Mirage's own α inside the persistent kernel, and the per-token ms.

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
Strict ownership (§7) would change the cut: 63.664 GB per card with `mtp.*` owned, 2.715 GB read per token, and 170
collectives instead of 81. It is faster than the replicated cut only if one collective costs under 3.69 µs.

REVISED VERDICT (measured α 34.68 µs, NCCL): the objective at batch 1 is collectives per token × α.
- The (8,8,8) replicated cut stays the serving layout: 81 collectives, **4.081 ms per token** predicted at η 0.6
  (4.150 ms with the 2 Engram gathers). The 1.52 ms above is unreachable at this α: the collectives alone are
  2.809 ms.
- The strict-ownership layout needs 170 collectives, **6.838 ms per token** (9.751 ms like-for-like at 254). It is
  analysis-only (§7).
- (8,1,8), at 43 collectives and 4.191 ms, ties with (8,8,8) to 1.0%. η and Mirage's α decide between them.
- DSpark, at 28.6 collectives per token and about 1.88 ms at p 0.75, is the largest lever left.

## 7. Strict ownership: one owner per parameter element (analysis-only)

**Status: analysis-only, not a serving layout.** The measured reason: owning every element adds 89 collectives per
token (81 → 170, §7.4). One collective measured 34.68 µs on 8 × H200 (`docs/reports/alpha-measured-8xh200.md`),
so the 0.947 GB a card no longer reads (0.329 ms) is outweighed by 3.087 ms of collectives. The predicted token
goes from 4.081 to 6.838 ms (+68%). Strict ownership would only break even at α < 3.69 µs, 9.4× below the
measurement. The ownership map, `builders/ownership.py` and `tests/mpk/test_ownership.py` stay as a test artifact.
They prove that a strict cut exists and what it costs. The tensors the serving cut keeps replicated, and the
collective each one avoids, are listed in §7.7.

Requirement (kailun): parameters are absolutely independent. Every element of every checkpoint tensor has exactly
one owner rank, and nothing is copied silently. The (8,8,8) cut of sections 1–6 does not meet it.
`superinfer/mpk/builders/tp_shard.py` replicates the KV path, every norm, the router, the hyper-connection mixers,
the Engram projections, the embedding and the final norm on all 8 ranks (`split_axis` returns None for them,
`tp_shard.py:257-265`), and it gives `mtp.*` to no rank at all.

### 7.1 The numbers missing today

From `tests/server/models/checkpoints/deepseek_v4_1/tensors.tsv`, pinned by
`tests/mpk/test_ownership.py::test_todays_cut_holds_2_404_gb_of_replicas_per_rank_and_no_mtp`:

| | bytes |
|---|---:|
| rank 0 holds today | 64,776,101,632 (64.776 GB) |
| of which every other rank also holds | 2,403,743,168 (2.404 GB, 3.7%) |
| the 8 ranks hold in total | 518.209 GB |
| the main stack, each byte once | 501,382,611,408 (501.383 GB) |
| duplicate copies across the 8 ranks | 16.826 GB (7 × 2.404) |
| `mtp.*`, owned by no rank | 7,932,874,632 (7.933 GB); today's cut covers 98.4% of the checkpoint |
| whole checkpoint, each byte once | 509,315,486,040 (509.315 GB) |

The 2.404 GB, by tensor kind and summed over the layers:

| tensor kind | GB |
|---|---:|
| `embed` | 1.324 |
| `engram.wkv` | 0.315 |
| `attn.wq_a` | 0.262 |
| `ffn.gate` | 0.157 |
| `attn.wkv` | 0.105 |
| `hc_{attn,ffn}_fn` | 0.157 together |
| `indexer.wq_b` | 0.042 |
| `compressor.{wkv,wgate}` | 0.037 |
| norms, biases, small mixers | 0.004 |

### 7.2 The ownership map

**Artifact:** `docs/reports/artifacts/v41-ownership-w8.tsv`, corrected to 1,879 rows, one per
`release-tensors.tsv` row. The original 1,613-row map omitted 266 vision/image tensors (970,536,960 bytes).
`{e}` rows stand for their experts. Each row gives the name, dtype, shape, count, axis, bytes and `rank:lo-hi`
per owner. It is written by `python -m superinfer.mpk.builders.ownership --tensors … --config … --out …`, using
the complete release table. See [ownership-audit.md](ownership-audit.md) for the exact command and recount.

**Rules** (`superinfer/mpk/builders/ownership.py`):
- **Kept from sections 1–6:** heads, o_groups, shared-expert columns, the lm_head and Engram table rows, and each
  routed expert whole on one rank. The `mtp.*` experts follow the same rule, 128 of them, 16 per rank.
- **Every formerly replicated tensor:** contiguous row ranges `[r n/8, (r+1) n/8)`.
  - FP8 codes are cut on whole 32-row scale blocks, and their scales on the matching block rows. The Engram tables'
    per-row scales are cut on the same rows as the codes.
  - The router rows and both biases land on the rank that holds those experts.
  - A tensor with fewer rows than ranks leaves ranks out: `hc_*_scale` [3] goes to ranks 2, 5 and 7,
    `engram.{q,k}_weight` [4, 5120] to ranks 1, 3, 5 and 7, and `confidence_head` to rank 7.
- **Rows, never columns.** An owner computes whole dot products, and the ranks' results are only gathered, which
  is exact. A column cut would leave partial sums whose cross-rank addition order changes the fp32 rounding, which
  breaks the world-8 bit-identity that `tests/mpk/test_cpu_group.py` asserts.

**Test** (`tests/mpk/test_ownership.py`):
- (a) Owners cover 100% of the checkpoint bytes, tensor by tensor: 510,286,023,000 of 510,286,023,000.
  The earlier 509,315,486,040-byte assertion only covered the text table and missed the vision/image tensors.
- (b) No element has two owners. Along each cut axis the ranges tile [0, n) once, and each routed expert's w1, w2,
  w3 and scales have one owner: 48 per rank in the main stack, 16 in `mtp.*`.
- (c) The deliberately replicated tensors, `ownership.REPLICATED`, are listed by name with bytes and reason. The
  list is **empty**: no element needs replication. Named tensors can span ranks through disjoint slices;
  1,620 concrete names in the full map appear on multiple ranks.
- Codes and scales are cut on the same blocks, and the committed TSV equals what the code produces.

**No tensor is left unowned.** Each one has a row cut that tiles 8 ranks:
- FP8: `wq_a` 1280 = 8 × 5 blocks, `wkv` 512 = 8 × 2, `indexer.wq_b` 4096 = 8 × 16, `engram.wkv` 25600 = 8 × 100,
  `main_proj` 5120 = 8 × 20;
- BF16: 384 router rows = 8 × 48, 129,280 embedding rows = 8 × 16,160;
- the tensors with fewer rows than ranks, listed above.

The cost of owning everything is the communication below, not memory.

### 7.3 New per-card bytes

This performance model uses the text-only table. The complete release map additionally owns 121,317,120 bytes
of vision/image tensors per rank, bringing full storage to about 63.786 GB per rank; it does not establish a
vision serving implementation. Exact full-release counts are in [ownership-audit.md](ownership-audit.md).

| per card | today (replicated) | strict ownership |
|---|---:|---:|
| stored, main stack | 64.776 GB | 62.673 GB (501.383 / 8) |
| stored, with `mtp.*` | 64.776 GB (mtp held by none) | 63.664 GB (every rank 63.664 GB, within 52 KB) |
| HBM read per token | 3.66 GB | 2.715 GB |

The replicated tensors other than the embedding are read in full by every card every token: 1,079,915,968 B. That
matches §1's A_kv + R + H per layer × 40 + P_engram = 1.082 GB. Under strict ownership each card reads 1/8 of
them, saving 0.945 GB per card per token. The embedding is one row per token either way.

### 7.4 What each rank must now fetch, and which collective carries it

A rank computes only with what it owns. Where a full vector is needed, the owners contribute their pieces to a
**slotted sum allreduce**: each rank writes its owned elements and +0 everywhere else, and the sum hands every rank
the whole vector exactly. It is the same mechanism as the slotted argmax (`argmax_pack` / `argmax_unpack`, patch
0006). bf16 values ride as themselves; fp32 values ride as 4 byte lanes.

**(i) Parameters fetched per token, appended to the existing 80 allreduces.** These are the norm weights. Every
rank normalises the whole stream (rmsnorm's mean is over all 5120), so it needs the whole weight vector. Each
weight rides the allreduce that completes just before its use, at no extra collective:

| allreduce | carries, besides the 10,240 B stream | payload | added per token |
|---|---|---:|---:|
| AR1 of layer L (after `o_proj`) | `ffn_norm` of layer L, 5120 bf16 | 10,240 → 20,480 B | 40 × 10,240 |
| AR2 of layer L (after `moe_combine`) | layer L+1's `attn_norm` 5120, `q_norm` 1280 and `kv_norm` 512 bf16; `compressor.norm` 512 on layers 2, 8, 14, 20; `indexer.k_norm` 128 on the same 4 | 10,240 → 24,064 B (25,344 on 4 layers) | 39 × 13,824 + 4 × 1,024 + 4 × 256 |
| AR2 of layer 39 | the final `norm` 5120 bf16 | 10,240 → 20,480 B | 10,240 |
| **total on the existing 80** | | | **964,096 B per token** |

Layer 0's `attn_norm`, `q_norm` and `kv_norm` (13,824 B) ride the embedding fetch G_E below.

**(ii) Activations that now come from an owner, each needing a new collective.** These cannot ride AR1 or AR2,
because each depends on the result of the allreduce before it:

| new collective | per | what the owners computed | payload | count per token |
|---|---|---|---:|---:|
| G_E | token | the embedding row of the input token, from its vocab-row owner | 10,240 B (+ 13,824 B of layer-0 norms) | 1 |
| G_A | layer | `q_a` 1280 and `kv` 512 rows of `wq_a`/`wkv`; compressor `wkv`/`wgate` outputs (512 each) on 4 and 3 layers; `indexer.weights_proj` 32 on 8 | 3,584 B (+1,024 per compressor output, +64) | 40 |
| G_I | index layer | `indexer.wq_b` rows: the 4096-wide index query from the gathered `q_a`; `indexer.wk` 128 on 4 | 8,192 B (+256) | 8 |
| G_R | layer | the router: each rank scores its own 48 experts, with bias, and sends its top-6 (selection key, weight, id: 12 lanes). The global top-6 is exactly the top-6 of the union, because scoring is per expert (`sqrtsoftplus`) and `norm_topk_prob` normalises over the selected 6 only (`config.json:55-58`) | 1,152 B | 40 |
| G_H | sub-layer | hyper-connection mixes: each `hc_*_fn` row owner's 3 of 24 fp32 mixes | 192 B | 80, once the plan models hyper-connections |
| G_X | Engram layer | the Engram projection's 25,600 output rows, and the `q_weight`/`k_weight` rows | 51,328 B | 2, once the plan models Engram |

Collectives per token: 81 → 170 for what the plan models today (+1 G_E, +40 G_A, +8 G_I, +40 G_R), and → 252 once
hyper-connections and Engram are in the plan. §1's byte count already includes their weights. With the 2 Engram
row gathers that both cuts pay, the like-for-like count is 254 against the replicated cut's 83.

A slotted gather of 4 to 51 KB costs latency, not bandwidth. The bytes are about 1 MB per token per rank, which is
about 1 µs at 900 GB/s NVLink.

### 7.5 What it does to T(8,8,8)

`T = B / (η BW) + n_coll · α`, with η 0.6 and BW 4.8 TB/s, as in §1:

| α | today: 3.66 GB, 81 collectives | strict: 2.715 GB, 170 collectives | today with Engram, 83 | strict like-for-like, 254 |
|---:|---:|---:|---:|---:|
| 1 µs | 1.353 ms | 1.113 ms | 1.355 ms | 1.197 ms |
| 3 µs | 1.515 ms | 1.453 ms | 1.521 ms | 1.705 ms |
| 10 µs | 2.082 ms | 2.643 ms | 2.102 ms | 3.483 ms |
| **34.68 µs, measured** | **4.081 ms** | **6.838 ms (+68%)** | 4.150 ms | 9.751 ms (+135%) |

**Strict ownership is faster only if one collective costs less than 3.69 µs** (170 against 81), or 1.92 µs
like-for-like (254 against 83). The measured α is 9.4× and 18× those thresholds. The earlier version of this
table counted 252 against 81; it left out the 2 Engram gathers on the replicated side. The scripts are
`lab/runs/own/design.py` and `alpha.py`, not committed.

### 7.6 What changes in the tasks

The ownership rules are already in code: `builders/ownership.py`. Its test (a)–(c) and the artifact are committed,
as a test artifact. The runtime runs the replicated cut of sections 1–6. Tasks 11–13 are **not scheduled**: they
would build the analysis-only layout. They are kept for the case where Mirage's `allreduce_layer` measures below
3.69 µs:

| # | task | acceptance test | verifies on |
|---|---|---|---|
| 11 | `tp_shard` cuts by `ownership.owners`, and rank plans gain G_E, G_A, G_I and G_R as slotted sum allreduces; the norm weights ride AR1 and AR2 | per rank, the stored bytes equal the map's (63.664 GB with `mtp.*`); `check_tp_shards` finds no element on two ranks | CPU |
| 12 | `CPUGroupRuntime` runs the strict cut | logits bit-identical to world 1 on the tiny and packed synthetics, as task 4 asserts today | CPU |
| 13 | register the 89 new collectives (`wire --register-only --world 8`) | rank 0 to 7 register 984 + 89 ops, 170 tile allreduces | CPU (count) |

Strict ownership costs `89 · α − 0.329 ms` per token (170 against 81). At the measured 34.68 µs that is 2.758 ms,
and that is the price of the requirement.

### 7.7 What must stay replicated for the plan to stay at 81 collectives

Each tensor the serving cut keeps whole on all 8 ranks. Owning it would add the collective named, or for the
norms, add bytes to an existing allreduce. `ownership.SERVING_REPLICAS` is this table: a tensor belongs to its first
matching pattern, and `tests/mpk/test_ownership.py::test_the_serving_replicas_are_listed_by_the_collective_each_avoids`
pins the bytes per row.

| tensors (every layer unless noted) | bytes per rank | owning them would add | per token |
|---|---:|---|---:|
| `embed.weight`, and layer 0's `attn_norm`, `attn.q_norm`, `attn.kv_norm` (nothing earlier can carry them) | 1,323,841,024 | G_E | 1 collective |
| `attn.wq_a` (+ `.scale`), `attn.wkv` (+ `.scale`), `attn.compressor.wkv` (4 layers), `attn.compressor.wgate` (3), `attn.indexer.weights_proj` (8) | 406,681,600 | G_A | 40 |
| `attn.indexer.wq_b` (+ `.scale`, 8 layers), `attn.indexer.wk` (4) | 42,508,288 | G_I | 8 |
| `ffn.gate.weight`, `ffn.gate.bias`, `ffn.gate.bias_vl` | 157,409,280 | G_R | 40 |
| `hc_attn_{fn,base,scale}`, `hc_ffn_{fn,base,scale}` | 157,295,040 | G_H, once the plan models hyper-connections | 80 |
| `engram.wkv` (+ `.scale`), `engram.q_weight`, `engram.k_weight` (layers 1, 14) | 315,043,840 | G_X, once the plan models Engram | 2 |
| the other norms: `attn_norm` and `q_norm`/`kv_norm` on layers 1–39, every `ffn_norm`, `compressor.norm`, `indexer.k_norm`, the final `norm` | 964,096 | no collective; +964,096 B per token on AR1/AR2 | +15.6 µs (measured payload curve: 34.77 µs at 20,480 B, 34.98 µs at 24,064 B) |
| **total** | **2,403,743,168** | | |

The first four rows must stay replicated for the plan to stay at 81 collectives. Rows 5 and 6 keep it at 83, once
hyper-connections and Engram are in the plan. The norms are the only tensors that can be owned without a new
collective. They are kept whole because they are 0.96 MB per rank, and owning them costs 15.6 µs per token.
`mtp.*` (7.93 GB) is still held by no rank in the serving cut. Placing it is part of DSpark (§3.1).
