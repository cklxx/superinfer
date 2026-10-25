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
