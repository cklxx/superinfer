# DeepSeek-V4.1-Flash checkpoint → MPK plan parameters

`superinfer/mpk/builders/weights.py` connects the released checkpoint to the weights a V4.1 `GraphPlan` owns.
The interface is the lead's `docs/mpk-v41-run.md` §10 I-2. This page records the facts the code relies on.

## The checkpoint

| fact | value | source |
|---|---|---|
| repo, revision | `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e1088993b9b82de08f59de5be5a34e42170` | `docs/boot-plan.md` P3 |
| shards | **48**, `model-00001-of-00048.safetensors` … `model-00048-of-00048.safetensors` | `model.safetensors.index.json` at that revision |
| tensors | 96,085 (vision tower and aligner included) | same index, `weight_map` |
| bytes on disk | **510,286,023,000** (510.29 GB) of tensor payload | same index, `metadata.total_size` |
| plan parameter bytes, BF16 | 1,102,929,899,520 (1102.93 GB) without MTP; 1,131,399,686,400 with `include_mtp` | `build_v41_graph(fixture config, seq_len=2048, max_new=256, weights="bf16").param_bytes` (measured before task 1; 1,103,081,994,240 since) |
| plan parameter bytes, W4A8 (the default for this config since G2) | 298,377,902,080 (298.38 GB, 277.89 GiB) without MTP, within 0.01% of the device bytes of the release map | `build_v41_graph(fixture config, seq_len=2048, max_new=256).param_bytes`; `tests/mpk/test_dtype_policy.py` |

The index was fetched on 2026-10-25 from `https://hf-mirror.com/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/1bae0e10…/model.safetensors.index.json`.
It was 7,470,294 bytes, sha256 `74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8`.
The dtypes below come from the headers of shards 00002, 00003 and 00044, read with HTTP range requests (first 8 bytes, then the header).
No tensor payload was downloaded.

The two byte counts differ because the checkpoint is quantized. `config.json` declares `dtype: bfloat16` together
with `quantization_config {quant_method: fp8, weight_block_size: [32, 32], scale_fmt: ue8m0, expert_dtype: fp4}`.
The plan counts every weight dequantized to BF16, which is the only dtype the owned SM90 linear and MoE tasks take.
The 1102.93 GB figure is that dequantized size. On disk the checkpoint is 510.29 GB.

| tensors | dtype on disk | example (layer 0) |
|---|---|---|
| attention projections `wq_a wq_b wkv wo_a wo_b`, shared experts `w1 w2 w3`, `mtp.0.main_proj` | `F8_E4M3` with a `.scale` sibling in `F8_E8M0`, 32×32 blocks | `attn.wq_a.weight [1280, 5120]`, `attn.wq_a.scale [40, 160]` |
| routed experts `ffn.experts.{e}.w1/w2/w3` | `I8`, i.e. two FP4 E2M1 values per byte, with a `.scale` sibling in `F8_E8M0`, one per 32 values of a row | `w1.weight [2304, 2560]` (5120 packed), `w1.scale [2304, 160]` |
| norms, `ffn.gate.weight`, `embed.weight`, `head.weight` | `BF16` | `ffn.gate.weight [384, 5120]` |
| `ffn.gate.bias`, `gate.bias_vl`, `attn.attn_sink`, `hc_*` | `F32` | `ffn.gate.bias [384]` |

## Tensor-name scheme

These are the names as released, with no `model.` prefix (a `model.` prefix is accepted too).
DeepInfer loads the same names in `deepinfer/hugging_face/names.py`.
The brief's names (`kv_a_proj_with_mqa`, `q_b_proj`, `o_proj`) are DeepSeek-V3 HF names, and V4.1 does not use them.
`map_parameters` accepts them only as aliases, when the V4.1 name is absent.

`{p}` is `layers.{L}` for a main layer, and `mtp.{k}` for plan layer `num_hidden_layers + k`. Several checkpoint
tensors can feed one plan weight. They concatenate along dim 0 in the listed order, and `ParameterMap.entries` keeps that
order. Nothing is reshaped at map time.

| plan op | plan weight key | V4.1 tensors | V3 alias |
|---|---|---|---|
| `embedding` | `embed_tokens` | `embed.weight` | `embed_tokens.weight` |
| `attn_norm` | `attn_norm.weight` | `{p}.attn_norm.weight` | `{p}.input_layernorm.weight` |
| `q_a_kv_proj` | `Wq.A\|Wkv.A` | `{p}.attn.wq_a.weight`, `{p}.attn.wkv.weight` | `self_attn.q_a_proj`, `self_attn.kv_a_proj_with_mqa` |
| `q_a_norm` | `Wq.norm.weight` | `{p}.attn.q_norm.weight` (q_lora_rank wide) | `self_attn.q_a_layernorm` |
| `q_b_proj` | `Wq.B` | `{p}.attn.wq_b.weight` | `self_attn.q_b_proj` |
| `attention` (dense only) | `kv_norm.weight` | `{p}.attn.kv_norm.weight` | `self_attn.kv_a_layernorm` |
| `attention` (dense only) | `q_norm.weight` | none: listed in `unmapped_ops` | — |
| `swa_kv_store` (sparse) | `kv_norm.weight` | `{p}.attn.kv_norm.weight` | — |
| `kv_compress_proj` (KV source, ratio 2) | `compressor.wgate\|compressor.wkv` | `{p}.attn.compressor.wgate.weight`, `{p}.attn.compressor.wkv.weight` | — |
| `kv_compress_proj` (KV source, ratio 1) | `compressor.wkv` | `{p}.attn.compressor.wkv.weight` (no gate: `mla_attn.py:86-94`) | — |
| `kv_compress` (KV source) | `compressor.norm.weight` | `{p}.attn.compressor.norm.weight` | — |
| `index_k_proj` (KV source) | `indexer.wk` | `{p}.attn.indexer.wk.weight` | — |
| `index_k_store` (KV source) | `indexer.k_norm.weight` | `{p}.attn.indexer.k_norm.weight` | — |
| `index_q_proj` (index source) | `indexer.wq_b` | `{p}.attn.indexer.wq_b.weight` | — |
| `index_weights_proj` (index source) | `indexer.weights_proj` | `{p}.attn.indexer.weights_proj.weight` | — |
| `wv_group` | `Wv.group` | `{p}.attn.wo_a.weight` (`o_groups × o_lora_rank` rows) | — |
| `o_proj` | `out_proj` | `{p}.attn.wo_b.weight` | `self_attn.o_proj` |
| `ffn_norm` | `ffn_norm.weight` | `{p}.ffn_norm.weight` | `post_attention_layernorm` |
| `router_gate` | `gate.weight` | `{p}.ffn.gate.weight` | `mlp.gate.weight` |
| `router_topk` | `gate.bias` | `{p}.ffn.gate.bias` | `mlp.gate.e_score_correction_bias` |
| `shared_w13` | `shared_experts.w13` | `{p}.ffn.shared_experts.w1.weight`, `….w3.weight` | `mlp.shared_experts.gate_proj`, `up_proj` |
| `shared_w2` | `shared_experts.w2` | `{p}.ffn.shared_experts.w2.weight` | `mlp.shared_experts.down_proj` |
| `experts_w13` | `experts.w13` | for e in 0…n−1: `{p}.ffn.experts.{e}.w1.weight`, `….w3.weight` | `mlp.experts.{e}.gate_proj`, `up_proj` |
| `experts_w2` | `experts.w2` | for e in 0…n−1: `{p}.ffn.experts.{e}.w2.weight` | `mlp.experts.{e}.down_proj` |
| `mlp_w13`, `mlp_w2` (dense layers; V4.1 has none) | `mlp.w13`, `mlp.w2` | `{p}.ffn.w1/w3.weight`, `{p}.ffn.w2.weight` | `mlp.gate_proj/up_proj`, `down_proj` |
| `final_norm` | `norm.weight` | `norm.weight` | — |
| `lm_head` | `lm_head` | `head.weight` | `lm_head.weight` |
| `mtp_norm` | `mtp_norm.weight` | `mtp.{k}.norm.weight` | `shared_head.norm.weight` |
| `mtp_enorm`, `mtp_hnorm`, `mtp_eh_proj` | `enorm.weight`, `hnorm.weight`, `eh_proj` | none. V4.1's MTP is DSpark: `mtp.0.main_norm`, `main_proj [5120, 15360]` | — |

For `experts_w13` and `experts_w2`, n is the leading dimension of the plan weight: `n_routed_experts`, or
`dspark_n_routed_experts` (128) for MTP layers.

## What `map_parameters` returns on the real checkpoint

This was checked by running the rules on the real index's 96,085 names, with header dtypes assigned by the table above:

- Default plan (40 layers, sparse attention, no MTP): every plan weight resolves. 46,603 tensors map, and
  `unmapped_ops == []`. `unused_tensors` holds the `.scale` tensors, `hc_*`, `attn_sink`, `kv_norm` (the sparse path
  owns no norm), `gate.bias_vl`, the compressor, indexer and Engram weights, all of `mtp.*` and the vision tower.
  (Measured before GLUE6. The sparse plan has since bound `attn_sink` (attend_merge), `kv_norm` (swa_kv_store), and
  the compressor and indexer weights of the KV and index source layers; not re-run on the real index.)
- With `include_mtp=True`, 11 ops stay in `unmapped_ops`. They are `mtp_enorm`, `mtp_hnorm` and `mtp_eh_proj` for each
  of the 3 MTP layers, plus `mtp_norm` for `mtp.0` and `mtp.1`. Only `mtp.2` carries `norm.weight`, next to the DSpark
  `markov_head` and `confidence_head`.
- Since 8card-design task 1 (branch w4a8), the plain `map_parameters(index, plan)` keeps the release's FP8/FP4
  tensors packed: `packed_weights` defaults to `weights.releases_packed(config)`, which recognises this
  `quantization_config`. On the release header table (`weights.release_index()`), the default plan maps 46,408 tensors packed
  (the indexer's `wq_b` is F8_E4M3 too), with 0 unmapped ops and 277.68 GiB resident. `packed_weights=False` still raises
  `DtypeMismatchError` (`... 46408 mapped tensors are stored narrower than the plan (quantization_config fp8, experts
  fp4); packed_weights=False widens nothing, so it refuses them`). F32 storage (`gate.bias`) is accepted as wider
  than the plan.

## Packed loading (branch packed-w)

The MPK loader calls `map_parameters(index, plan, packed_weights=True)`. Those 46,400 tensors then stay in their
stored format, each with its `.scale` sibling (`superinfer/mpk/builders/packed.py`):

- `fp8_block32`: E4M3 codes plus one F8_E8M0 scale per 32×32 block.
- `fp4_row32`: E2M1 pairs, low nibble first, plus one F8_E8M0 scale per 32 values of a row.

A value is `code × 2^(scale − 127)`, exact in BF16. The CPU adapter dequantises 256-row operand tiles inside each GEMM
(`packed_weight.PackedWeight.rows`), only the selected routed experts; the widened matrix never exists. A tensor that
cannot stay packed is refused by name (`PackedRefusalError`): no scale sibling, a code dtype other than F8_E4M3/I8, a
scale grid of the wrong shape or dtype, columns not a multiple of 32, mixed formats in one fused weight, a block that
would straddle two fused tensors, a NaN scale byte (255) or E4M3 code (0x7F/0xFF), or an op that does not read the
weight as a GEMM operand. The Mirage adapter refuses packed weights by name: its SM90 tasks read BF16 operands.

Per rank, each pipeline shard (`builders/shard.py`, `--mpk-pipeline-ranks`, CPU only) maps only its own ops, so other shards' tensors
are streamed past. For the default plan at release width (header-only synthetic, 40 layers, 384 experts; compressor
and indexer weights counted at BF16), `python -m superinfer.mpk.builders.packed_measure --release-bytes --ranks 8`:

| | all weights | largest of 8 pipeline shards |
|---|---|---|
| BF16 (widened) | 1103.05 GB | 138.88 GB |
| packed | 298.19 GB | 38.27 GB |

## Synthetic checkpoint (no-GPU path)

```sh
.venv/bin/python -m superinfer.mpk.builders.weights --synthetic DIR [--layers 2 --experts 8 --seed 0] [--tiny]
                                                                     [--quant packed|widened]
```

`--quant packed` stores the matrices the release stores narrow in the release layout (codes plus `.scale`);
`--quant widened` stores the same draws as their exact BF16 values, the baseline a load-time widening would hold.

The command writes the files below. They are generated at run time and never committed.

- `config.json`: the fixture `tests/server/models/checkpoints/deepseek_v4_1/config.json` with `num_hidden_layers` and
  `n_routed_experts` reduced. `compress_ratios` is cut to the first `layers` entries plus the 3 MTP entries. Every
  other field is unchanged, including layer-id lists such as `index_source_layer_ids`, whose ids can exceed the
  reduced layer count.
- `layers + 2` shards (embed, one per layer, then norm and head) with `model.safetensors.index.json`, using the
  released names.
- `tokenizer.json` and `tokenizer_config.json`. This is a byte-level BPE over the full 129,280-id vocab, with BOS/EOS/PAD at
  the config's ids 0/1/2, so `load_hf_tokenizer` loads it and every id a runtime emits decodes.

The weights are **BF16** (F32 where the release is F32), so the plan maps cleanly: `unmapped_ops == []` and no
dtype mismatch. The release is FP8/FP4, so this is the one deliberate difference. Hidden size and vocab are real,
which makes `embed.weight` and `head.weight` 1.3 GB each. Every tensor over 1 MiB is therefore written as zeros in a file
hole. The default checkpoint has 4.44 GB of payload but takes about 4 MB on disk and about 2 s to write. Smaller tensors are
seeded random (normal × 0.02). Reading a hole costs memory once a consumer copies it.

Because embed and head are zeros there, a real forward returns id 0 for every prompt. `--tiny` writes the checkpoint
the CPU adapter runs: the widths in `weights.TINY_WIDTHS` (hidden 256, vocab 32,768, which covers the lab load's
prompt ids 1000..30000), every tensor seeded random (about 40 MB; norm weights near 1, matrices at std
1/sqrt(fan_in), so attention really moves the residual stream), every main layer dense (a compressed layout:
compress_ratios and the source ids through `widths`), and `tokenizer_compatibility: native`.

## Download (on the node)

Use the domestic mirror first. `huggingface.co` direct times out from this network (`docs/archive/conventions-downloads.md`).

```sh
export M=/data/models/DeepSeek-V4.1-Flash-1017
df -h "$(dirname $M)"                      # needs > 510.29 GB free
HF_ENDPOINT=https://hf-mirror.com hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 --local-dir $M
# fallback only if the mirror fails:
# hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 --local-dir $M
sha256sum $M/config.json                   # 8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879
.venv/bin/python -c "from superinfer.mpk.builders.weights import open_checkpoint as o; i=o('$M'); print(len(i.shards), i.total_bytes)"
# expect: 48 510286023000
```

The last line is a **device-node step**. It is not run here, because the checkpoint is not on this machine. It reads only
the 48 headers.
