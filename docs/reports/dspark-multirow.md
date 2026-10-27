# DSpark multi-row passes on SM90: design

The DSpark step module (`builders/dspark_step.py`, PR #88) takes two kinds of inputs with no producer:
- the target pass's k + 1 argmax ids and its three features;
- the draft block pass's per-row hidden state and logits.

Both producers are passes over several rows: R = k + 1 = 6 rows through the 40 target layers (verify), and
R = k = 5 rows through the 3 draft layers. The V4.1 decoder plan is built for one row
(`wire._register`: `max_num_batched_tokens=1`). This note goes through every op kind of that plan and says:
- where one row is assumed;
- what R rows need;
- whether that is a rows parameter on the existing task or a new TaskType;
- the patch;
- the verdict line that proves it.

Numbering: TaskTypes 191–197 are reserved here (si-preflight owns 185–189 for the hc tasks, si-engram 190). Native
patches are named below by content (P-rings, P-attn, P-moe, P-index). Each gets the next free file number on main
when it lands, generated against every patch already there.

Facts the table rests on (read from the tasks, main `bd062cd`):
- **Stores and preps already loop over the step's tokens.** These five tasks read `num_tokens` and `kv_len` from
  request 0's paged-KV metadata (`v41_step`, `v41_kv_common_hopper.cuh:63`) and place token t at
  `pos = kv_len - num_tokens + t`: `v41_swa_kv_store`, `v41_kv_compress`, `v41_index_k_store`, `v41_index_q_prep`
  and `v41_inverse_rope`. They are multi-row already once the buffers hold R rows.
- **Upstream tasks size their batch from the output tensor's dim 0.** These are the linears (`batch <= 16`), the
  MoE linears, `silu_mul`, the argmax pair, `moe_mul_sum_add` and `embedding`. `rmsnorm_hopper` runs one row per
  task over `grid.x = max_num_batched_tokens` (`wire._rmsnorm`); its `batch == 1` is per task, and the assert is
  commented out (`task_register.cc`).
- **The single-query tasks assert one row.** `v41_kv_gather` builds one window for one query.
  `v41_sparse_mla_split` and `v41_sparse_mla_merge` assert `q` dim 0 == 1. `v41_index_logits` asserts `q` dim 0 == 1.
  `v41_index_topk` takes `NUM_VALID` as a compile-time constant (`wire._index_topk`: a plan-time count).
- **The packed MoE task reads each expert's weights once per token.** `v41_moe_packed_hopper_impl`
  (`v41_packed_linear_hopper.cuh:193`) loops `b < BATCH` outside the weight rows and calls
  `v41_packed_row_dot<..., 1>`. R tokens that share an expert read its weights R times. The dense packed linear
  instead keeps `acc[BATCH]` and reads each weight row once.
- **The hc ops have SM90 tasks on main** (si-preflight's patch 0011, TaskType 185–189, PR #104), on a trunk of
  `(R, hc_mult · hidden)` = `(R, 4·5120)`. si-preflight's device plans carry them. They are si-preflight's, not
  work in this design.
- **Known device deviation: the C2 projection is BF16 on SM90.** DeepInfer writes `compressor.wgate|wkv` in fp32
  (`attn.py make_projection`, `use_fp32_output=not is_c1`), and the CPU reference follows it. On the device,
  `kv_compress_proj` runs on `linear_swapAB_hopper` (the compressor weights are BF16 in the release), whose epilogue
  rounds to bf16 in shared memory and stores through a bf16 `TMA_OUT`. `v41_kv_compress` then reads a bf16 `[Gate | A]`;
  only its state ring is fp32. The fix is its own patch at landing order: an fp32 output on the swapAB epilogue and a
  projection type on `v41_kv_compress`. The packed linear task has no fp32 output either, and does not run this op.

## Per op kind

R: rows of the pass. "rows param" means the same TaskType with R in the shapes or as a registration parameter.
Proof commands are under "Verdict lines" below.

| op (plan count) | task | one row assumed where | R rows | kind | patch |
|---|---|---|---|---|---|
| embedding (1) | `embedding` | `input_source=1` reads `input_tokens` [1, 1] (`wire._embedding`) | `input_source=0`: `runtime_config.tokens + step` for BATCH = R rows, the verify batch `mtp_prepare_verify` wrote at step + 1.. | rows param (exists) | none: wire only |
| hc_expand / hc_pre_apply / hc_prenorm / hc_split_mixes / hc_sinkhorn / hc_post (1/81/80/80/80/80) | si-preflight's 185–189 | trunk `(1, 4, 5120)` | trunk `(R, 4, 5120)`, mixes `(R, 24)`; the Sinkhorn is per row | rows param (requirement on 0011) | 0011 (si-preflight) |
| attn_norm, q_a_norm, ffn_norm, final_norm (40/40/40/1) | `rmsnorm_hopper` | `grid.x = max_num_batched_tokens` = 1 | grid.x = R, one row per task | rows param (exists) | none |
| q_a_kv_proj, q_b_proj, wv_group, o_proj, shared_w13, shared_w2, index_q_proj (40 each; 8) | `v41_linear_packed_sm90` | none: `BATCH` template, `acc[BATCH]`, each weight row read once | BATCH = R ≤ 16 | rows param (exists) | none |
| router_gate, index_weights_proj, kv_compress_proj, lm_head (40/8/4/1) | `linear_swapAB_hopper` (BF16) | none: `batch <= 16` | batch R | rows param (exists) | none |
| shared_act, experts_act (40/40) | `silu_mul` | none | batch R | exists | none |
| swa_kv_store (40) | `v41_swa_kv_store_sm90` | ring slot `pos % WINDOW`, WINDOW = 128 | loops R tokens already. **Ring of WINDOW + R_MAX = 136 slots** so rejected rows never overwrite a live record (rollback below) | ring dims | **P-rings**, no task change: the builder's ring is 136 slots at R > 1 (c65c681); the store's and the gather's `WINDOW` are its dim 1; `window_rows` stays 128 |
| kv_gather (40) | `v41_kv_gather_sm90` | one window `[kv_len - n, kv_len)` for one query | row t: window ending at `p_t = kv_len - R + t` (causal inside the block), top-k from row t's indexer; output `(R, W + TOPK, D)` | grid (1, R): one task per row; the row is `task_metadata.merge_task_offset` = bid.y (runtime.cc) | **P-attn**: patch 0014 |
| attend_split (40) | `v41_sparse_mla_split_sm90` | asserts `q` dim 0 == 1 | `q (R, 64, 512)`, rows `(R, W + TOPK, 512)`; grid (splits, R): the task's dim-0 share is 1 row | grid.y over dim 0 | **P-attn**: patch 0014 |
| attend_merge (40) | `v41_sparse_mla_merge_sm90` | asserts partial dim 0 == 1 | partial `(R, S, 64, 512)`, grid (head groups, R) | grid.y over dim 0 | **P-attn**: patch 0014 |
| attn_inverse_rope (40) | `v41_inverse_rope_sm90` | none: loops `num_tokens` | R rows | exists | none |
| router_topk (40) | `v41_router_topk_sm90` | none: `num_rows` from the input | `routing_indices (E, R)`; the active list is the union of experts | exists | none |
| experts_w13, experts_w2 (40/40) | `v41_moe_packed_sm90` | weights read once per (expert, token) | swap the loops: per expert, each weight row once, `acc[BATCH]` over the expert's routed tokens | rows param (body change) | **P-moe** |
| moe_combine (40) | `moe_mul_sum_add_sm100` | none | batch R | exists | none |
| kv_compress (4) | `v41_kv_compress_sm90` | C2 state ring `pos % RATIO` (`kv_state (1, RATIO, 2·HD)`) | loops R tokens; a block completing mid-pass is handled in order. **State ring of RATIO + R_MAX slots** (rollback below) | template value | **P-rings**: patch 0012, `STATE_SLOTS` = the builder's `kv_state` slots, slot `pos % STATE_SLOTS`, block members at `(c·RATIO + j) % STATE_SLOTS` |
| index_k_store (4) | `v41_index_k_store_sm90` | none: loops, stores when `(pos + 1) % RATIO == 0` | R rows; a rejected completion is rewritten before any row can read it (below) | exists | none |
| index_q_prep (8) | `v41_index_q_prep_sm90` | none: loops | q `(R, 32, 128)`, w `(R, 32)` | exists | none |
| index_logits (8) | `v41_index_logits_sm90` | asserts `q` dim 0 == 1 | grid (pages, R) | grid.y over dim 0 of q, weights and the logits; the row is `merge_task_offset` = bid.y, a row past `num_tokens` returns | **P-index**: patch 0024 |
| index_topk (8) | `v41_index_topk_sm90` | `NUM_VALID` compile-time (plan-time count) | row t: `NUM_VALID_t = (p_t + 1) / RATIO` at run time, so no row sees a compressed row a later row completes | rows param, runtime valid count from the metadata and `ROW` | **P-index**: patch 0017 |
| argmax_partial, argmax_reduce (1/1) | `argmax_partial_sm100`, `argmax_reduce` | output to `output_tokens` [1, 1] | batch R; the R ids go to a plan tensor, the step's `dspark_target_ids` (k + 1) | rows param (exists) | none: wire |
| (runtime) | `PersistentKernel` | `max_num_batched_tokens=1`, `qo_indptr` of one token | `max_num_batched_tokens = R_MAX`; `num_new_tokens` = k + 1 from `mtp_prepare_verify` drives `qo_indptr` | runtime config | none expected; verified by the first R-row register (below) |

New TaskTypes: none are needed. Every change is a rows parameter or a template value on an existing task. Rows
parameters go on `v41_kv_gather`, `v41_sparse_mla_split`, `v41_sparse_mla_merge`, `v41_index_logits`,
`v41_index_topk` and `v41_moe_packed`; template values on `v41_swa_kv_store` and `v41_kv_compress`. 191–197
stay reserved for anything the slices turn up (for example a separate rollback task, should the ring sizing below be
ruled out).

**A row past the pass's `num_tokens` does no work.** Chunked prefill (si-world4, O3) runs decode through the same
R-row kernel with `num_tokens` = 1. So the gather, split and merge of a row t >= `num_tokens` (`qo_indptr`) return at
once (patch 0014), and so must every R-row task: P-index, P-moe's active-expert union, and the hc tasks.

## State, explicitly

**KV / SWA store of R new rows and the causal mask.** The store loops the R tokens at `kv_len - R + t` before any
gather of that layer (layer order), so row t's window `(p_t - 127 .. p_t]` already holds rows 0..t of the block. The
mask is the gather's per-row window end: row t never reads rows t + 1.. . The draft block is the exception.
`dspark_executor.block` attends bidirectionally inside the block (`block_start = start - 128`,
`block_end = start + k`). So in the draft pass every row gathers the same `128 + k` rows; it is one gather shared
by the k rows, not R windows.

On the device (patch 0026) the draft pass runs the same tasks with two additions:
- **Position base.** An op with `attrs["position_from"]` reads that int32 `(1,)` tensor as its position base. This
  applies to `swa_kv_store`, `kv_gather`, `attend_split` and `attn_inverse_rope`; `builders/dspark_draft.py`
  names `dspark_new_position`. With it, `v41_step` gives `num_tokens = R` (the plan's rows) and
  `kv_len = position_base + R`. Every `p_t = kv_len - num_tokens + t` formula then places row t at
  `position_base + t`, whatever the verify pass left in the paged metadata. The step writes it: the golden token's
  position.
- **Block gather.** `kv_gather.attrs["block"]` makes every row see the last `min(sliding_window + R, kv_len)`
  positions, oldest first. `attrs["sliding_window"]` is the model's window (the draft builder sets it). The gather's rows may be padded past
  `sliding_window + R` to equal split shares, and the padded tail is invalid. The causal gather also caps at
  `sliding_window`, not the padded width.
- **Accepted count.** `swa_kv_store` takes an optional `dspark_accepted` `(1,)` and stores rows `t < count` only.
  This is the draft-window store of a verify pass's accepted rows.
- **Block buffer (patch 0038).** The draft pass's `swa_kv_store` writes `swa_block (1, k, record)`, slot
  `pos % k`, and the block gather reads positions `>= kv_len - num_tokens` from it and the window from the draft
  layer's ring `dspark_swa_l<layer>` (written only by the heads' first shift). Without it the block store and the
  first-shift store both write the ring; the annotated graph binds a read to the most recent writer and adds no
  write-after-write edge, so the order of the two writes was unconstrained. The ring then needs the window only.
  `ATTN-DEVICE-CHECK`'s block cases fill the block's ring slots with stale records, so a gather that reads the block
  from the ring fails (about 100x the bound).

The merge needs no base: in the step, the verify pass's `num_tokens` (k + 1) covers the draft's k rows.
`ATTN-DEVICE-CHECK` checks the block cases against the CPU's block gather (`_kv_gather` with `attrs["block"]`). The metadata is 57 positions
off in those cases, so only the base can place the rows.

**CSA/HCA compressor completing mid-block.** The release config has C2 (ratio 2: layers 2–19) and C1 (ratio 1:
layers 20–39). Only the 4 KV source layers carry the compressor; the others read through `kv_source_layer_ids`. With
R = 6 a C2 layer completes 3 compressed rows inside the block. `v41_kv_compress` processes the tokens in order:
- token t writes `[score | latent]` into the state ring;
- a completing token (`pos % RATIO == RATIO - 1`) pools its block and writes the compressed record and `kv_c`;
- `index_k_store` writes that row's index K.

Causality comes from `index_topk`'s per-row `NUM_VALID_t`: row t can select compressed row c only if
`c < (p_t + 1) / RATIO`. The same argument holds for any ratio, provided the state ring holds RATIO + R_MAX slots.

**The indexer's top-k for each row.** `index_q_prep` already writes R query rows. `index_logits` scores every index-K
page for each row (grid (pages, R)). `index_topk` selects per row with that row's valid count. `kv_gather` row t
reads row t's top-k.

**MoE with R tokens.** `router_topk` already builds `routing_indices (E, R)` and the ascending active list, which is
the union of the R tokens' experts: at most `min(384, 6R)` = 36 at R = 6. The bytes are the point. Each expert is
18.80 MB per layer at W4A8 (`build_v41_graph`, `param_bytes / 40 / 384`). A batched pass reads each active expert once
after P-moe; the current packed body reads it once per token.

**Rollback: what "commit-only stores" means here.** A verify pass writes all R rows' state; only rows 0..a (golden +
accepted, `mtp_verify_strict`'s count) are kept. Rejected positions are always the highest ones, and the next pass
rewrites them from position P + 1 (P = last committed) before any later row reads them.
- **SWA ring.** With 128 slots, a rejected row at P + j overwrites the record of P + j − 128. That position is still
  inside the next row's window (P + 1 − 127 ≤ P + j − 128 for j ≥ 2), so the window is corrupted. With
  WINDOW + R_MAX slots (R_MAX = 8, the bench's largest k + 1 rounded up), P + j's slot belongs to P + j − 136, which
  is outside every future window. So rejected rows cost nothing: no copy, no restore. This is the "commit-only"
  property: a rejected row's store is never visible to a committed row. P-rings changes the ring size; the store and
  `v41_kv_gather` already index `% WINDOW` with WINDOW the ring's dim 1.
- **Compressor state ring.** With RATIO slots, a rejected token can overwrite the state of a committed token whose
  block is still open. Example: P even, P + 2 rejected → slot 0 holds P + 2, and the next pass recomputes P + 1 with
  P's state gone. With RATIO + R_MAX slots, every open block's committed members survive. P-rings.
- **Compressed records and index K.** A rejected completion writes compressed row c and its index K. Row c is
  rewritten by the next pass's token at c's completing position, which runs the store before any attention in its
  layer. Until then `NUM_VALID_t` hides it from every row whose position precedes that completion. No restore needed.
- **Draft KV.** The draft block's rows are not stored in the draft window: `DSparkCPU.propose` frees the draft each
  step, and its window holds only main_proj-projected committed target features (the heads' first shift). On SM90 the
  block rows' KV lives in a per-step block buffer the gather reads, never in the draft ring.

The CPU reference is the check. `adapters/cpu/runtime.py truncate` already rolls back logical KV visibility. The R-row
CPU pass must equal R single-row passes after rejections, bit for bit (see the verdict lines).

## The alternative: R sequential single-row passes

The verify runs as R = k + 1 single-row decode steps through today's plan, and the draft as k single-row passes. It
is correct with no task change at all: today's ring sizes are wrong for it too, because a rejected row still
overwrites (rollback above), so P-rings is needed either way. But it gives no speedup.

Estimate, not a measurement. Roofline at 4.8 TB/s per H200 and the measured 34.68 µs allreduce
(`docs/reports/alpha-measured-8xh200.md`), at 8 cards with bytes split evenly. The plan's own bytes: 9.76 GB dense
(including the 1.32 GB embed table, of which a step reads R rows) plus 18.80 MB per active expert per layer.

| per step, 8 cards | target bytes / rank | target collectives | draft collectives | estimate |
|---|---|---|---|---|
| plain decode, 1 token | (9.76 + 40·6·0.0188) / 8 = 1.78 GB → 0.37 ms | 81 → 2.81 ms | — | **3.18 ms / token** |
| batched verify, R = 6 (after P-moe), k = 5 | (9.76 + 40·36·0.0188) / 8 = 4.60 GB → 0.96 ms (36 = disjoint worst case) | 81 → 2.81 ms | 7 → 0.24 ms | **~4.0 ms / step** for a + 1 tokens |
| sequential, 6 + 5 passes | 6 × 1.78 GB → 2.23 ms | 486 → 16.85 ms | 35 → 1.21 ms | **~20.3 ms / step** for a + 1 ≤ 6 tokens |

Sequential at full acceptance makes 6 tokens in about 20.3 ms, i.e. 3.4 ms per token, slower than plain decode
(3.18 ms). Batched makes a + 1 tokens in about 4.0 ms: break-even at a + 1 = 1.3, and 4.7× at full acceptance. The
draft's own compute is left out of both. The 3 draft layers are under 10% of the target's bytes; the draft's
collectives are counted. The collectives dominate: sequential pays 81 allreduces per row.

## Slices for two workers, no shared file

The interface between the slices is the R-row shape table above: the op shapes the plan emits and the registrars
consume. It is frozen by this note; any change goes through the coordinator.

| slice | owner | files | delivers |
|---|---|---|---|
| A: SM90 tasks and wiring | si-green | `scripts/mirage-native-patches/` (four new files), `runtime/tasks/hopper/v41_{swa_kv_store,kv_gather,sparse_mla,index,packed_linear,kv_compress}_hopper.cuh`, `runtime/include/.../runtime_header.h`, `runtime/persistent_kernel.py`, `adapters/mirage/wire.py` | P-rings, P-attn, P-moe, P-index, the registrars at R rows, `wire --register-only/--compile-to --rows R` |
| B: CPU reference and plan | second worker | `builders/deepseek_v4_1.py` (a `rows` parameter: shapes `(R, ...)`, ring and state sizes), `adapters/cpu/runtime.py` (an R-row pass with the masks above), `adapters/mirage/dspark_executor.py` (CPU step on the R-row pass), `scripts/execute-dspark.sh` | the R-row plan, the CPU equivalence check and its verdict line |

Order:
1. B lands the `rows` parameter in the builder first, shapes only. Until then A registers against a local plan.
2. A rebases onto B's builder commit.
3. Neither slice edits the other's files.

What slice B covers on the CPU, and what it does not:
- `build_v41_graph(rows=R)` emits the table's shapes; R = 1 is the decode plan op for op.
- `CPURuntime.verify` / `CPUGroupRuntime.verify` run R rows through every op once; the DSpark executor's verify and
  draft block each run as one pass (world-8 collectives per step on the synthetic fixture: 6 + 7, from
  7 x (draft + accepted + 1) one row at a time; the draft pass, builders/dspark_draft.py, ends at its logits, with no
  argmax allreduce).
- Bit for bit against R single-row passes: logits, the stored SWA KV records, routed experts. On the CPU the SWA
  window is pages by position, not a ring, so the 136-slot ring itself is a device property (slice A, P-rings).
- Since the CSA/HCA CPU reference, also on compressed layers: the C2 compressor state, the compressed records and
  index K of every committed position, on a five-layer fixture (`dspark_executor.COMPRESSED`: L0 window-only, L1-L2
  C2, L3-L4 C1, index_topk 8 below the compressed count reached). The state is keyed by position on the CPU, so the
  ring of RATIO + R_MAX slots is a device property, like the SWA ring.

The hc tasks stay with si-preflight, with the R-row requirement above. `builders/dspark_step.py` (si-green) picks up
the producers after both slices land.

## Verdict lines

- **A, per patch**: `wire --register-only <release config> --packed --drop-engram --rows 6` →
  `REGISTER-ONLY PASS: N of N ops registered` at R = 6. The same with `--compile-to DIR` →
  `COMPILE-ONLY PASS: the N-op plan, sm_90` (nvcc sm_90a). R = 1 stays 901 of 901, which shows the change keeps one
  row. P-moe adds `--world 8 --rank 0 --rows 6` → `984 of 984`.
- **B**: `scripts/execute-dspark.sh --synthetic DIR --rows-check` → `DSPARK-ROWS: PASS cpu, R-row pass equals R
  single-row passes bit for bit (logits, SWA KV, routed experts, compressor state, compressed rows, index K) at
  R = 2, 5, 6, with rejections at every position; layouts 1, 8; 284 rows over 198 committed positions; 3555
  compressed-store entries`. The existing `DSPARK-EXECUTOR: PASS` and
  `DSPARK-BENCH: PASS` lines stay unchanged. `scripts/gate.sh` runs it at layout 1 (`dspark-rows`).
- **Both**: `GATE_JOBS=3 nice -n 10 bash scripts/gate.sh` → `GATE: PASS`, and
  `execute-dspark.sh --device --dry-run` drops the multi-row item from `SM90 missing`.

Not covered: the k sweep stays 1/2/4/8 until the user rules; no device numerics are claimed.
