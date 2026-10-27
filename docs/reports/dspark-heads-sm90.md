# DSpark heads on SM90: design note

Scope: the three DSpark heads of the release checkpoint, which have no MPK task (`launch-readiness.md` §3, stage
`dspark`; `dspark_executor.device_missing()`). This note covers the head math, the shapes and dtypes, which existing
hopper task runs each part, and where the heads sit in the speculative step graph. It does not cover the speculative
verify tasks on the hopper header (si-preflight's `task_header.cuh` include) or the draft block pass. No device ran
anything for this note.

## The math, from the CPU executor

`superinfer/mpk/adapters/mirage/dspark_executor.py:210-255` (`DSparkCPU.propose`) is the reference. For draft block
size k, at step start `start` with golden token `g`:

1. **main_proj + main_norm (first shift)**, for each committed position p (the CPU recomputes the last
   `sliding_window` = 128 positions each step):
   `f = [x_37(p) | x_38(p) | x_39(p)]`, where `x_L` is the residual stream entering layer L's `attn_norm`
   (`cpu/runtime.py:292`). Then `y = bf16(main_proj · f)` and `z = bf16(rmsnorm(y, eps) · main_norm)`. Per draft layer,
   `kv = bf16(Wkv_layer · z)` goes into that layer's window KV (`swa_kv_store` with q_a zeroed).
2. The draft block pass runs over k rows `[g, noise, ..., noise]` (`dspark_noise_token_id` 128799) through the 3 draft
   layers. Each row gives `hidden` (the last draft layer's output, before `mtp_norm`) and `logits` (`mtp_head`,
   sharing `lm_head`).
3. **markov_head (last shift)**: row i is sequential in the previous token. `prev_0 = g`, then
   `e_i = markov.embed[prev_i]` (256 values), `L_i = logits_i + markov.head · e_i` (fp32), `prev_{i+1} = argmax L_i`.
   Draft token i is `prev_{i+1}`.
4. **confidence_head**: `c_i = sigmoid([hidden_i | e_i] · conf.proj[0])` over 5120 + 256 = 5376 values, in fp32.

## Shapes and dtypes (release headers)

From `tests/server/models/checkpoints/deepseek_v4_1/tensors.tsv` (folded from the 48 range-fetched shard headers,
revision `1bae0e10`). `config.json`: hidden 5120, vocab 129280, `dspark_markov_rank` 256,
`dspark_target_layer_ids` [37, 38, 39], `dspark_block_size` 5, `num_nextn_predict_layers` 3, `rms_norm_eps` 1e-20.

| tensor | dtype | shape | bytes | head |
|---|---|---|---|---|
| `mtp.0.main_proj.weight` | F8_E4M3 | 5120 × 15360 | 78,643,200 | main_proj |
| `mtp.0.main_proj.scale` | F8_E8M0 | 160 × 480 (one per 32 × 32 block) | 76,800 | main_proj |
| `mtp.0.main_norm.weight` | BF16 | 5120 | 10,240 | main_proj |
| `mtp.2.markov_head.embed.weight` | BF16 | 129280 × 256 | 66,191,360 | markov |
| `mtp.2.markov_head.head.weight` | BF16 | 129280 × 256 | 66,191,360 | markov |
| `mtp.2.confidence_head.proj.weight` | BF16 | 1 × 5376 | 10,752 | confidence |

`main_proj`/`main_norm` exist only on `mtp.0` (first shift). The Markov and confidence heads exist only on `mtp.2`
(last shift, `num_nextn_predict_layers - 1`). The heads hold 211.1 MB in all, replicated per rank.

## Which task runs each part

| part | rows per call | task | verdict |
|---|---|---|---|
| feature capture `x_37, x_38, x_39` → `f` [rows, 15360] | target-pass rows (≤ k + 1) | none: `x` is the residual stream, overwritten at every layer, and no hopper task copies a row into a column slice | **new task**, small: `v41_dspark_feature_copy_sm90`, one row slice copy per layer. The alternative (three K-split packed linears with residual chaining) rounds the sum to bf16 three times and stops matching the CPU's single bf16 rounding |
| `main_proj` · f | committed rows | `v41_linear_packed_sm90` (`v41_packed_linear_hopper.cuh:148`), fmt fp8 | **existing, glue only**. `main_proj` is fp8_block32 like the attention projections (`packed.release_format`, `packed.py:176`); `w.packed()` already gives per-row scales; K = 15360 = 480 scale groups, `X_STRIDE` is a template parameter; 128 tasks of 40 rows |
| `rmsnorm(·) · main_norm` | committed rows | `rmsnorm_hopper` (`_rmsnorm`), as `final_norm` | **existing** |
| `Wkv_layer · z` → draft window KV | committed rows | the draft layers' own `q_a_kv_proj` + `swa_kv_store` path, `q_a` zeroed | **existing** (the draft plan's ops; out of scope here) |
| `e_i = markov.embed[prev_i]` | 1 per chain step | `embedding` (`embedding_hopper.cuh`), `input_source = 1` reads int64 ids from a tensor (`task_register.cc:81-85`); width 256, output dense | **existing, glue only** |
| `L_i = logits_i + markov.head · e_i` | 1 | `linear_swapAB_with_residual_hopper` (`_linear_residual`): N = 129280 → 505 tasks of 256 (`_linear_tasks`), K = 256 (4 × 64 TMA tiles), batch 1 | **existing**, but the residual add and the output are bf16 where the CPU adds in fp32 (below) |
| `prev_{i+1} = argmax L_i` | 1 | `argmax_partial_sm100` + `argmax_reduce`, with the output a plan int64 tensor instead of the runtime's `output_tokens` | **existing, glue**: a `w.output(op, "draft_token", integer=True)` output instead of `w.output_tokens` |
| `c_i = sigmoid([hidden_i \| e_i] · w)` | k | none: a 1-column linear fails `_linear_tasks` (16-byte slices) and there is no sigmoid task | **new task**, small: `v41_dspark_confidence_sm90`. One warp per row: fp32 dot over the two pointers (5120 + 256), sigmoid, fp32 out. It reads `hidden` and `e` in place, so no concat buffer is needed |

So of the three heads, `main_proj` runs on existing tasks once its input is captured, and the Markov head on
existing tasks chained k times. The confidence head needs one new task, and the feature capture needs another.

## Numerics against the CPU reference

- main_proj: the packed task accumulates in fp32 per row and rounds once to bf16 (`y = T(sum)`), like
  `torch.nn.functional.linear` on bf16. The summation order differs, so values may differ by 1 bf16 ulp. Not
  bit-exact; it needs a measured tolerance, as `test_packed_device.py` uses for the attention projections.
- Markov: the CPU adds the head product to fp32 logits and takes the argmax in fp32. The swapAB residual task rounds
  the product to bf16, adds in bf16 and stores bf16. Near-ties can flip the draft token. Strict verification keeps
  the served output exact, so a flip only changes acceptance. If the measured flip rate matters, an fp32-output
  variant of the residual task is the fix; it is not planned here.
- Confidence: fp32 throughout on both sides, so it differs only by summation order.

## The step graph

One DSpark step (k ≤ `dspark_block_size` = 5) in persistent-kernel order. Rows of one pass share each collective.

1. **Target pass** over k + 1 rows (golden + the k drafts of the previous step): the existing V4.1 plan, plus
   `dspark_feature_copy` after layers 36, 37 and 38's last op (`x` entering layers 37, 38, 39) into `f`
   [k + 1, 15360].
2. **Verify/commit**: `mtp_prepare_verify`, `mtp_verify_strict`, `mtp_accept_commit` (blocked on si-preflight's
   hopper header include). They give the accepted count a and the new golden token.
3. **First shift** over the a + 1 newly committed rows only: `dspark_main_proj` (packed linear over `f`),
   `dspark_main_norm` (rmsnorm), then each draft layer's `Wkv` slice + `swa_kv_store` at those positions. The device
   keeps the draft window KV incrementally: rejected rows never enter `f`'s committed slice. The CPU instead
   recomputes 128 positions per step. Prefill runs the same ops over the prompt's last 128 positions, so the packed
   task's `BATCH` must cover that row count, or the prefill is cut into chunks of ≤ 16 rows.
4. **Draft block pass** over k rows `[golden, noise × (k-1)]` through the 3 draft layers (the plan's `mtp` stage,
   which today still models DeepSeek-V3's `enorm`/`hnorm`/`eh_proj`, `deepseek_v4_1.py:709-727`, and must be
   replaced by the DSpark block). It keeps `hidden` [k, 5120] and `logits` [k, 129280].
5. **Last shift**, unrolled i = 0..k-1: `dspark_markov_embed` (row i of the ids tensor; row 0 is the golden token),
   `dspark_markov_head` (linear + residual into logits row i), `dspark_markov_argmax` (partial + reduce, writing id
   row i + 1). Row i + 1's embedding depends on row i's argmax, so these are 3k dependent task groups: 15 at k = 5.
6. `dspark_confidence` over the k rows, then `mtp_token_scatter` / `mtp_float_scatter` write the draft ids and
   confidences into the step log.

Under the (8, 8, 8) cut the heads are replicated: every rank holds all 211.1 MB and runs them on its full `hidden`
(after the allreduce) and its full logits (after the argmax slots). The Markov head's 505-task linear is a full-vocab
gemv on every rank. A vocab-sharded variant, reusing `argmax_pack`/`argmax_unpack`, would cut its 66 MB per rank to 8 MB.
It is not planned.

### On the device: one kernel, four plans (builders/dspark_graph.py)

`build_dspark_graph(config, k=K, ...)` gives the step as four plans registered in order into one offline kernel of
K + 1 batched tokens with `Eagle3Config` (so `-DMPK_SPEC_DECODE`); `wire --register-only CONFIG --packed --drop-engram
--dspark-graph K [--compile-to DIR]` registers it (world 1).

| part | plan | what it adds |
|---|---|---|
| target | `build_v41_graph(rows=K + 1)` + `mark_features` | the verify pass; its argmax ids are `dspark_target_ids` |
| front | `dspark_step` up to the last shift | `dspark_accept` (patch 0040, below), the first shift over the K + 1 rows, the draft-window store of the accepted ones into `dspark_swa_l<layer>` |
| draft | `build_dspark_draft_plan(k=K)` | the block pass at `dspark_new_position`, its block KV in `swa_block` (patch 0038) |
| back | `dspark_step`'s last shift | per row the Markov chain over views of the draft's hidden and logits rows, confidence, the scatters, `dspark_handoff` |

Each part keeps its own wiring (the draft's `draft_config` and `offset_index` weights are not the target's) over
one tensor namespace. A `dspark_output` is also bound under that name (the features' `x` is overwritten by later
layers); `dspark_hidden_<r>` / `dspark_logits_<r>` are row views of the draft's hidden and logits. Register-only
refuses the graph if any cross-part input falls back to a zeroed module buffer: only `dspark_block_tokens`,
`dspark_prev_drafts` and `dspark_accept_hist` are host-fed.

**Accept and rollback.** `dspark_accept` (TaskType 192, patch 0040): strict verify of the previous drafts against
the K + 1 ids -> accepted `a` (accepted drafts + 1), golden `ids[a - 1]`, the block's position `step + a`; in a
prefill pass `a` is the pass's rows, since the graph runs every pass. `dspark_handoff` is upstream `eagle3_commit`:
`tokens[step + 1 .. step + a] = ids[0 .. a - 1]`, the K drafts at `step + a + 1 ..`, `new_token_nums = a` (MPK_SPEC_DECODE's
prepare_next_batch advances step by it and feeds `tokens[step .. step + K]`), the drafts into `dspark_prev_drafts`.
`mtp_prepare_verify` does not fit this runtime: it puts the golden token at `step + 1` and `new_token_nums = K + 1`.
Rollback costs nothing: rejected rows' KV sits past the next `kv_len`, and the SWA and compressor-state rings are
sized `+ R_MAX` (P-rings) so their writes never reach a committed row.

**Rows.** The draft pass runs K rows in a kernel whose step has K + 1 (qo_indptr). Its tasks bound rows by their
own shape, `rows_bounded`'s `min(rows, qo)` or the position base; `silu_mul_hopper` loops qo's tokens, so wire
refuses it in a narrower plan (the release's packed `shared_w13` fuses it away), and one-row-a-task rmsnorms take
the plan's rows for their grid.

## Step (2): what gets implemented, and the proof

Builder (`superinfer/mpk/builders/`): a `dspark_heads` op group with plan ops `dspark_feature_copy` (×3),
`dspark_main_proj` (`linear_layer`, packed), `dspark_main_norm` (`rmsnorm_layer`), and per row i
`dspark_markov_embed` (`embed_layer`), `dspark_markov_head` (`linear_with_residual_layer`), `dspark_markov_argmax`
(partial + reduce), plus `dspark_confidence`. Weights come from the release names above.

Wire: registrars for the two new glue kinds, and the int64 argmax output. Patch `0009-v41-dspark-heads.patch` registers
`v41_dspark_feature_copy_sm90` and `v41_dspark_confidence_sm90` in `task_register.cc`, with the bodies in
`tasks/hopper/v41_dspark_hopper.cuh`. That header goes into `tasks/hopper/task_header.cuh` only after si-preflight's
include commit lands, rebased on main. `dspark_executor.device_missing()` then reads the registered head kinds instead
of grepping `persistent_kernel.py` for `dspark_<head>`.

Proof, CPU only:
- `python -m superinfer.mpk.adapters.mirage.wire --register-only <release config> --packed` → `REGISTER-ONLY PASS`
  with the head ops counted;
- `python -m superinfer.mpk.adapters.mirage.wire --compile-only DIR --glue --target-cc 90` →
  `COMPILE-ONLY PASS`, with the two new kinds in `COMPILE-ONLY glue tasks:`;
- `bash /data/tmp/si-briefs/bb-gate.sh` → `BB-GATE: PASS`.

No device numerics are claimed until a card runs the heads against `DSparkCPU`.
