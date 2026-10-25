# V4.1 on MPK — run sheet

Commands and contracts for running the DeepSeek-V4.1 decode graph on Mirage. Every step runs on CPU unless it is
marked H200.

## Attention (V41INDEX): `third_party/mirage_mpk/builders/v41_attention.py`

The SM90 attention role currently resolves to `torch_sparse_attention`, because `flashinfer_mla_sparse` is not
detected (`deepinfer/platform.py:239`). Mirage has no V4.1 attention. This module adds the sparse decode path as four
Mirage tasks, a numpy reference for each stage, and a numpy run of the same tile schedule that must equal the
reference.

### `attention_impl` contract (for the V41BUILD builder)

The builder takes `attention_impl=sparse_mla_decode`. The callable has two faces:

```python
# build time: no device calls; ops for GraphPlan
sparse_mla_decode.plan(shape, *, layer, batch, context_len, page_size) -> list[dict]
#   dict keys: op, kernel, grid, shapes, dtype, read_bytes (+ index_k_layer on index_logits)

# run time
sparse_mla_decode(
    shape: V41AttentionShape,          # V41AttentionShape.from_config(cfg)
    layer: int,
    q,                                 # [B, num_attention_heads, head_dim] BF16 latent query, RoPE applied
    kv_cache,                          # [pages, page_size, 1, head_dim + head_dim/32] uint8 FP8/UE8M0-32 records
    page_table,                        # [B, max_pages] int32, shared by index-K and latent KV
    lengths,                           # [B] valid compressed tokens
    *,
    index_q=None,                      # [B, index_n_heads, index_head_dim] uint8 E4M3
    index_weights=None,                # [B, index_n_heads] fp32, index-Q scales folded in
    index_k=None,                      # (codes [pages, page_size, index_head_dim] uint8, scale [pages, page_size] fp32)
    window_cache=None, window_indices=None, window_lengths=None,   # sliding-window rows
    attn_sink=None,                    # [num_attention_heads] fp32
    executor="cpu",                    # "cpu" | "reference" | "device"
) -> out                               # [B, num_attention_heads, head_dim] BF16
```

Layers with `compress_ratios[layer] > 0` run the indexer, then attend over the top-`index_topk` slots plus the window.
Layers with ratio 0 attend over the window only. All widths come from `tests/server/models/checkpoints/deepseek_v4_1/config.json`.

Tasks per decode step, for a sparse layer (`--layer 2`, context 8192, page 64: compressed 4096, 640 rows attended):

| op | task | grid |
|---|---|---|
| index_logits | `v41_sm90_index_logits_fp8` | (B, compressed pages) — logits and local top-k for one KV page |
| index_topk | `v41_sm90_index_topk_merge` | (B,) — merges the per-page lists |
| attend_split | `v41_sm90_sparse_mla_split` | (B, ceil(rows / 64)) — fp32 partial max, sum and output per 64 rows |
| attend_merge | `v41_sm90_sparse_mla_merge` | (B,) — LSE merge, sink, BF16 cast |

```sh
.venv/bin/python -m third_party.mirage_mpk.builders.v41_attention \
  --config tests/server/models/checkpoints/deepseek_v4_1/config.json --layer 2 --context-len 8192 --page-size 64
```

### CPU acceptance

```sh
.venv/bin/python -m pytest -q tests/mpk/test_v41_attention_ref.py     # 12 passed
.venv/bin/python -m pytest -q tests/mpk/test_v41_attention_equiv.py   # 25 passed, 1 xfailed (the gpu test below)
```

Measured on this box: FP8 index top-512 overlap against BF16 Q/K at 8K context is 0.955–0.979 per request (Gaussian
Q/K, 32 requests over 4 seeds; threshold 0.95). The tiled indexer is bit-equal to the reference. Attention against
dense fp32 over the same FP8 KV: reference 4.5e-7, tiled 9.7e-4 (one BF16 rounding of the output; threshold 1e-2).

### H200

```sh
.venv/bin/python -m pytest -q -m gpu tests/mpk/test_v41_attention_equiv.py
```

Today this is a strict xfail: `executor="device"` raises `NotImplementedError` naming the four tasks, because no
SM90 task header for them exists in Mirage (V4.1 sparse decode upstream is an SM100 header only). When the tasks land,
`_device_tasks()` returns them, the xfail turns into an XPASS failure, and the marker is removed.

### Open

- The four SM90 task headers are not written. Their numerics are fixed by the numpy tiles (`index_topk`,
  `_attend_tiles`): fp32 index dot products, BF16 logits, top-k ties broken by the lower logical position,
  64-row split-KV with fp32 partials.
- Candidate-block restriction (`candidate_source_layer_id`, `candidate_topk_blocks`) is not modelled; the indexer
  scores every valid token.
- Selecting this path in production needs the capability and role option in `docs/CHANGE-REQUESTS.md` (V41INDEX).

# MPK — DeepSeek-V4.1-Flash decode on one H200: plan, contract, GPU steps

Builder: `third_party/mirage_mpk/builders/deepseek_v4_1.py` (worker V41BUILD). It builds a `GraphPlan`
(plain dataclass) for one decode step, batch 1, `target_cc = 90`, from `config.json` alone. No torch,
no Mirage import, no CUDA call.

## 1. CPU commands (this box)

```sh
.venv/bin/python -m third_party.mirage_mpk.builders.deepseek_v4_1 \
  --config tests/server/models/checkpoints/deepseek_v4_1/config.json --seq-len 2048 --max-new 256 --print-plan
.venv/bin/python -m pytest -q tests/mpk/test_v41_builder.py
.venv/bin/python -m pytest -q tests/mpk/test_v41_kernel_names.py
```

`--json` prints the whole plan, `--include-mtp` adds the `num_nextn_predict_layers` draft layers.
`test_v41_kernel_names.py` reads the vendored Mirage tree from `third_party/mirage_mpk/` when it is
present. Until the `mpk-vendor` branch is merged it reads the same files through
`git show $MPK_VENDOR_REF:third_party/mirage_mpk/...` (default `mpk-vendor`).

## 2. What the plan says today (seq 2048, max_new 256, bf16)

- 725 ops: embedding, then 40 decoder layers of 18 ops each, then norm, lm_head and argmax.
- 11 vendored SM90 tasks resolve: `embedding`, `rmsnorm_hopper`, `linear_swapAB_hopper`,
  `linear_swapAB_with_residual_hopper`, `paged_attention_hopper`, `silu_mul`, `moe_silu_mul`,
  `moe_w13_linear_sm90`, `moe_w2_linear_sm90`, `argmax_partial_sm100`, `argmax_reduce`.
- **3 op kinds have no SM90 task (120 ops, `kernel = None`):**
  - `router_topk`: no SM90 task. The only routing tasks are `moe_topk_sigmoid_sm100` and
    `moe_topk_softmax_sm100`, and neither computes V4.1's `sqrtsoftplus` + `noaux_tc` scoring.
  - `moe_combine`: `moe_mul_sum_add_sm100` only.
  - `attn_inverse_rope`: V4.1 applies conjugate RoPE to the attention output before Wv; Mirage has no task for it.
- **Resolved but blocked (120 ops):**
  - `paged_attention_hopper` rejects attention sinks and sliding window on Hopper (upstream
    `task_register.cc:1320`).
  - `silu_mul` does not apply `swiglu_limit`.
- **Not modelled** (config keys present, listed in `GraphPlan.unmodeled`): `hc_mult` hyper-connections,
  Engram layers, `compress_ratios`, `sliding_window`, `kv_source_layer_ids` KV sharing, the DSA indexer
  (V41INDEX), and FP8/FP4 checkpoint storage.
- **Memory: does not fit one H200.**
  - BF16 weights are 1102.93 GB. The vendored SM90 linear and MoE tasks are BF16-only.
  - Routed experts alone are 543.6 G parameters, which is 271.8 GB even at FP4.
  - KV cache is 0.19 GB.
  - H200 HBM is 141 GB.

One H200 cannot emit V4.1 tokens through this graph until both of these change: the three missing tasks exist,
and the weights fit, either through fewer layers/experts for a smoke run or through an EP split across GPUs.
The plan reports both numbers instead of hiding them.

## 3. `attention_impl` contract (for V41INDEX)

```python
from third_party.mirage_mpk.builders.deepseek_v4_1 import AttentionSpec, PlanOp

def sparse_mla_decode(spec: AttentionSpec) -> list[PlanOp]: ...
```

- The builder calls it once per layer, after `q_b_proj` and before `attn_inverse_rope`.
- `spec` carries:
  - `layer`, `batch`
  - `context` (`seq_len + max_new`)
  - `num_heads`, `num_kv_heads`, `head_dim`, `qk_rope_head_dim`, `dtype`
  - the shapes `q` `[batch, heads*head_dim]`, `kv` `[batch, kv_heads*head_dim]` (K = V) and
    `attn_out` `[batch, heads*head_dim]`
  - `kv_cache` `[context, kv_heads, head_dim]`
  - `cfg`, the text config, for `index_*` and `compress_ratios`
- It returns the ops that turn `q` + `kv` into `attn_out`, in order:
  - Give each op its `kernel` and `task` (a `MirageTask`), or `kernel=None` with the reason in `blockers`.
  - Put weights in `weights` and caches in `buffers`.
  - The builder sets `layer`, `index` and the byte counts.
- Resolution: an explicit `attention_impl=` argument wins. Otherwise, if
  `third_party/mirage_mpk/builders/v41_attention.py` exists, the builder uses its `sparse_mla_decode`.
  An import error inside that module is raised, not hidden. Otherwise the builder falls back to `dense_attention`.

## 4. GPU-only steps (H200, not run here)

1. Set up the vendored runtime on the box as `docs/reports/mpk-vendor.md` (branch `mpk-vendor`) describes:
   - `MIRAGE_ROOT=$W/third_party/mirage_mpk`
   - `deps/cutlass` and `deps/json` linked
   - the native core built
2. The plan has no missing task on the device. Marked `@pytest.mark.gpu`; it fails today, and the message
   names the three missing ops.

   ```sh
   .venv/bin/python -m pytest -q -m gpu tests/mpk/test_v41_kernel_names.py
   ```

3. Run the graph and emit tokens: **no command yet.** It needs step 2 green. It also needs a driver that
   turns the `GraphPlan` into `PersistentKernel` layer calls (`embed_layer`, `rmsnorm_layer`, ...: each op's
   `task.layer_method`), and a checkpoint that fits in 141 GB.
