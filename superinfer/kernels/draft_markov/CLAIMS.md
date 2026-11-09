# Draft Markov loop claim records (verification-protocol.md)

One record per lever. Each is frozen before its H200 run. A later change creates a new record and keeps the old one.

## 1. TP-sharded Markov head with a fused Gumbel-argmax per position

**Block** (optimization-rules.md §2; `/data/tmp/si-briefs/vllm/draft-headroom.md` row 9, PROTOTYPE-ONLY): the DSpark Markov loop in draft graph174, 5 sequential positions.

- **Current:** 239.3 µs/step wall, 73.9 of it idle (MEASURED, run 24 node trace, device 0 median; devices 1–3 within 3 µs).
- Each position runs 7 kernels plus 1 memset and 1 memcpy around a replicated 66.2 MB bf16 GEMV (`markov_w2`, 129280 × 256) at 3.60 TB/s.

**Question.** At batch 1 on 4×H200 TP4, does running each position on the rank's vocabulary quarter, with one cross-rank argmax exchange, save at least 170 µs per step (2%) while drawing bitwise the same tokens as stock?
The per-rank work is:

- the 16.55 MB `markov_w2` shard GEMV;
- the bias add onto the local base-logit shard and the store into the logits cache;
- Gumbel noise keyed by the global vocabulary id;
- a local argmax.

**Design.**

- The base logits stay as a vocabulary shard: the draft head's AllGather moves after the loop, carrying base + bias instead of base.
- Per position:
    - one fused kernel: embedding row of the previous token, shard GEMV with fp32 accumulation and bf16 rounding, bf16 add, cache store, Gumbel, local argmax with lowest-index ties;
    - an exchange of (max, index) packed as fp32 through the existing one-shot all-reduce (indices < 2^24 are exact);
    - selection of the global winner (lowest index on ties, as stock: `tl.max` ties left, then `argmax` over blocks).
- Stock keeps the head replicated to avoid a per-position all-reduce and full-vocabulary gather (`qwen3_dspark.py:56–58`). This design exchanges 8 floats per rank instead.
- Opt-in flag; the stock path is unchanged.

**MODEL `[L, U]`: saving in µs per step, node-trace scale** (graph-trace ≈ × 0.96).

| term per position | U side | L side | source |
| --- | ---: | ---: | --- |
| shard GEMV, 16.55 MB | 4.1 on the first position (4.04 TB/s), 0 on positions 2–5 (shard stays in the 50 MB L2) | 8.3 (2.0 TB/s, every position) | #470 head 4.04 TB/s; run 24 small humming GEMVs 0.9–2.2 TB/s |
| local argmax reduce | 0 (in kernel) | 2.0 | assumption |
| exchange | 2.6 | 5.6 | FlashInfer one-shot 2.6–3.1 (peer-protocol run); draft one-shot AR 3.6–5.6 (run 24) |
| token write / next index | 0 | 1.5 | run 24 scatter 1.5–1.8 |
| launch gaps | 1.0 | 4.5 | run 24 in-loop gaps |
| post-loop logits AllGather vs today's base AllGather | 0 | +3.6 per step (gather reshape kept) | run 24 elementwise 3.6 |

- U = 239.3 − (4.1 + 5 × 3.6) = **217** µs/step.
- L = 239.3 − 5 × 21.9 − 3.6 = **126** µs/step.
- Minimum worthwhile gain: 170 µs/step (2% of the 8196 µs step). The interval straddles it, with a central estimate of about 165.

**§3 principle metrics, before (MEASURED run 24 or stock) → predicted.**

| principle | metric | before | predicted |
| --- | --- | --- | --- |
| 3.1 bytes | DRAM bytes per rank per position (`dram__bytes_read.sum`) | 66.2 MB (MODEL; GEMV 18.4 µs at 3.60 TB/s) | 16.55 MB on the first position, L2 after that |
| 3.2 L2 | shard re-read from L2 on positions 2–5 (`lts__t_sector_hit_rate.pct`) | replicated 66 MB > L2, misses every position | ≥ 90% hits on positions 2–5 |
| 3.3 banks | shared-memory bank conflicts in the fused kernel | n/a | 0 in the inner loop |
| 3.4 residency | no spin waits: the exchange is the existing one-shot kernel | n/a | n/a |
| 3.5 issue | Triton spills; kernel registers | n/a | 0 spills |
| 3.6 launch / sync | graph nodes per position; memsets / memcpys per loop; loop idle | 9 nodes; 5 / 5; 73.9 µs | ≤ 3 nodes; 0 / 0; ≤ 15 µs |

**Links and stop rules.**

| Link | Observable | Gate |
| --- | --- | --- |
| local (4070) | sharded loop vs stock `_sample_sequential` math on the same seeds | tokens and logits cache bitwise equal at temperatures 0 / 0.7 / 1.0, including forced cross-shard ties; the global-key mutant must differ |
| harness (1×H200, one rank's slice + measured exchange) | loop µs/step, cold L2 per step, paired blocks | the CI meets [0.8L, 1.2U] = [101, 260], half-width ≤ 85, mean ≥ 170, or stop |
| serving marks → step → e2e | loop wall in graph174; step; tok/s | per verification-protocol.md, with the gsm8k gate; AL unchanged |

**Side effects.** AL is unchanged if tokens are bitwise equal. Each position adds one collective on all ranks, in the same order on every rank. The draft logits cache is complete only after the post-loop AllGather; the rejection sampler reads it on the next step.

**Local stage result (4070, MEASURED, after the freeze above).** Logs: `/data/tmp/si-gemm-draft/markov-local/`.

- **Bitwise arm: PASS.** In this arm the shard GEMV goes through cuBLAS `F.linear` on the `markov_w2` rows. `check_markov_shard.py`: 200 five-position loops at 1 and 4 requests, temperatures 0 / 0.7 / 1.0 / mixed, plus forced equal maxima on every shard boundary. Tokens and the logits cache are bitwise equal to stock.
- **Mutant: FAIL, rc 1, as required.** It keys the Gumbel noise by the local id (`--mutant`).
- **The fused arm (GEMV inside the kernel) is not bitwise.**
    - The fp32 summation order moves bf16 roundings: 3766 of 258.6M cached logits differ.
    - Tokens differed in 0 of 4000 draws (random weights; teacher-forced).
    - It changes q's low bits, so it would need its own accuracy gate.
- **cuBLAS shard vs full GEMV:** bitwise at tp 4 for 1, 2, 4, 5 and 8 rows. At tp 8 with 1 row, 22 elements differ, so it depends on the heuristic. The H200 run rechecks it.
- **Design change:** the bitwise arm runs 7 graph nodes per position (embedding, GEMV, sampler, local pick, exchange, global pick, token write) against ≤ 3 predicted; the fused arm runs 5. `[L, U]` is unchanged.
- **ncu (4070):**
    - fused shard kernel: 68 registers, 0 spills, 2–4 shared-memory bank conflicts per launch, 16.64 MB DRAM read per position (default cache control flushes every kernel);
    - pick kernels: 16 registers, 0 conflicts.
- **4070 times are not H200 times:** stock 680, bitwise arm 200, fused arm 79 µs per loop. The 48 MB L2 there holds the shard.
- The local stage cannot show the bound is under 170 µs. The H200 slice harness decides.

## 2. The bitwise arm of record 1 (cuBLAS shard GEMV), frozen before any H200 data

**Why a second record.** Record 1's MODEL assumed at most 3 graph nodes per position. The local stage showed that only the arm whose shard GEMV goes through cuBLAS is bitwise equal to stock, and its first build took 7 nodes per position.

- The rebuilt arm takes 4: the cuBLAS shard GEMV; `shard_position` with that bias, whose last block per row reduces the blocks and writes the exchange slot; the exchange; and `global_pick`, which writes the token, `prev`, and the next position's `markov_w1` row.
- The loop also takes one embedding gather up front.
- The fused arm (GEMV inside `shard_position`) now takes 3 nodes per position (2 launches + exchange). Record 1's `[L, U]` holds for it, but it is not bitwise, so it is reported only.

**The harness gate measures this record's arm:** `shard-cublas` in `time_markov_shard.py`. Rebuilt at the commit after 133318c96, it is bitwise PASS on the 4070 (200 loops) and the mutant fails with rc 1.

**MODEL `[L, U]`: saving in µs per step, node-trace scale.**

| term | U side | L side |
| --- | ---: | ---: |
| cuBLAS shard GEMV, 16.55 MB | 4.1 on position 1, 0 on positions 2–5 (L2) | 8.3 every position (2.0 TB/s) |
| `shard_position` with bias (reads 2 × 65 KB, writes 65 KB, samples, reduces) | 2.0 | 3.5 |
| exchange | 2.6 | 5.6 |
| `global_pick` | 1.5 | 2.1 |
| gaps, 4 nodes | 2.0 | 6.0 |
| per loop: embedding gather; post-loop gather reshape kept | 1.1; 0 | 2.5; 3.6 |

- U = 239.3 − (4.1 + 5 × 8.1 + 1.1) = **194** µs/step.
- L = 239.3 − (5 × 25.5 + 2.5 + 3.6) = **106** µs/step.
- Central estimate about 150, under the 170 minimum worthwhile gain. U still reaches it.
- **4070 caution (not H200):** with the GEMV in cuBLAS the arm runs about 24 µs per position slower than with it in-kernel (189 vs 71 µs per loop). If cuBLAS on H200 also picks a slow kernel for 1 × 256 × 32320, the result lands at or below L.
- **Gate (harness):** 95% CI half-width ≤ 85, mean ≥ 170, CI meets [0.8L, 1.2U] = [85, 233]; H200 check PASS; mutant rejected. Otherwise stop.

## Result: run 25, 1×H200 slice harness (MEASURED, 2026-11-01): CLOSED

Source: `/data/tmp/run25/pull/out/out/markov/` (block `si-gemm-markov-block-conc.sh` 1d392817, pack `markov.tgz` 28612bc2). The block ran on GPU 0 concurrently with another job on GPU 1.

| Check | Result |
| --- | --- |
| Bitwise arm on H200 (`check_markov_shard.py`, 200 loops) | PASS: tokens and logits cache equal to stock |
| Mutant (local noise keys) | FAIL rc 1, as required |
| Fused arm | not bitwise (cache differs in 1–2 elements per column; tokens equal); info only |
| Loop µs, rows 1, cold L2, median of 10 blocks × 20 | stock 173.78, shard-cublas 55.72, shard-fused 60.97 |
| Record 2 saving (shard-cublas), minus 5 × 3.9 µs exchange MODEL | +98.64 µs, 95% CI [+98.44, +98.83], half-width 0.19 |
| Record 1 saving (fused, info) | +93.41 µs, CI [+93.20, +93.62] |
| Rows 4 (info) | shard-cublas +120.20 µs net |

**Verdict: STOP.**

- Record 2's CI meets [85, 233], so the MODEL held, landing near L.
- The mean of 98.6 µs is below the 170 µs bar.
- Even with every serving idle µs removed, it stays below the bar (MODEL). Serving's loop is 239.3 µs (node trace); the sharded loop measured 55.7 µs plus the 19.5 µs exchange. So 239.3 − 75.2 = 164.1 µs < 170.
- Principle metrics: ncu was not on the node, so §3 before/after metrics were not recorded.

## Device re-check on the pinned stack (MEASURED, 2026-11-07): the 11-01 PASS had gone stale

Run `markov-device-2026-11-07`: Vast 1×RTX 4090 (driver 595.91.07, contract 59577616), runtime venv
from `superinfer/align/runtime_venv.sh` (pinned wheel 51d2a8559, torch 2.14.0+cu130, triton 3.8.0).
The pinned wheel's `gumbel.py` and `triton_utils/` are byte-identical to this tree's. Evidence:
`~/superinfer-logs/markov-device-2026-11-07/evidence.tgz` (sha256 aec4be46…).

- **The kernel as of 11-01 FAILS the bitwise check at temperature > 0.** On the first 0.7 trial,
  the logits cache was equal through column 2, but the token at column 2 differed. The vllm#64893
  import (846f41eee, 11-03) made stock mix the cache column into the seed
  (`spec_step_seed(seed, col)` in `gumbel_block_argmax`). `_shard_position_kernel` drew with the raw
  seed, so the noise matched only at column 0. The run 25 PASS predates that import.
- **With `spec_step_seed` applied: PASS.** 240 loops (`--tp 4`) and 1200 loops (`--trials 100`):
  tokens and cache are bitwise equal to stock at temperatures 0 / 0.7 / 1.0 / mixed, including the
  forced cross-shard ties and the new tail case.
- **Mutants on the fixed kernel all FAIL, as required:**

  | Mutant | Fails at |
  | --- | --- |
  | local noise keys (`--mutant`) | loop 21 |
  | `_global_pick_kernel` tie flipped (highest rank wins) | loop 13 |
  | block-reduce tie flipped | loop 17 |
  | raw seed (the 11-01 kernel) | loop 21 |

  The two tie mutants fail on *natural* bf16 ties in the untied temperature-0 case, before the
  forced-tie cases are reached.
- **Uneven split (`--tp 3`, ceil split).** Tokens are equal over all 240 loops, including the tail
  case (run with a diagnostic tokens-only comparison). The floor split fails at loop 201, the first
  tail loop. The cache is *not* bitwise at tp 3: cuBLAS `F.linear` on a 43,094-row shard moves 1–4
  bf16 bias elements per column against the full GEMV. That is the same heuristic dependence seen at
  tp 8 with 1 row, and it is info only (tp 3 is not a served config).

## Fixed-kernel re-time on 1×H200 (MEASURED, 2026-11-09)

Run `markov-retime-20261109-064845`: Vast instance 59850295, NVIDIA H200 (143,771 MiB, driver
595.91.07), image `nvidia/cuda:12.8.1-base-ubuntu24.04` + `runtime_venv.sh`, kernel at commit
a104c0886 (the 11-07 `spec_step_seed` fix). Command: `scripts/markov-retime-h200.sh`. Evidence:
`superinfer/reports/data/markov-retime-2026-11-09/` (full tarball sha256 in
`evidence.tgz.sha256`).

| Check | Result |
| --- | --- |
| Bitwise (`check_markov_shard.py --tp 4`, 240 loops) | PASS |
| Mutant (`--mutant`) | FAIL at loop 21, as required |
| Loop µs, rows 1, cold L2, median of 10 blocks × 20 | stock 177.07, shard-cublas 54.93, shard-fused 57.74 |
| Saving, shard-cublas, minus 5 × 3.9 µs exchange MODEL | +102.57 µs, 95% CI [+102.29, +102.86] |
| Saving, shard-fused (info) | +99.72 µs, CI [+99.43, +100.01] |

- The seed fix did not slow the kernel: run 25 measured +98.64 µs on the pre-fix kernel.
- Rows-1 per-call cost is 54.93 + 19.5 = 74.43 µs, consistent with the Step 2 rows-1 figure of
  74.18 µs (PR #525). Read as "saving ≥ 90 µs at rows 1", the kernel clears the bar; read as #525's
  rule (per-call cost ≤ 90 µs at rows 1 *and* rows 8), rows 8 at 90.83 µs misses it by 0.83 µs,
  inside the exchange MODEL range. This record adds no rows-8 data.
- **The serving chain cannot run on H200.** `sharded_markov.py` rejects capability < (10, 0), and
  `SUPERINFER_DSPARK_SHARDED_MARKOV=1` on SM90 falls back to the fused sampler without raising
  (`flags.py` checks only the group size). A serving A/B on 4×H200 would compare fused against
  fused. It needs SM100 (B200/B300) or a Hopper port of the serving chain.
