"""The `rope_cast` role as registered: interleaved inverse RoPE + 128-column FP8 cast of the attention output.

`_wv_and_o_proj` (deepinfer/model_executor/models/v4_modules/attn.py) on SM90, at V4.1's 64 heads x 512 with
RoPE on the last 64 columns, interleaved (`rope_interleaved`, deepinfer/hugging_face/config.py). Impls:

- `torch`: the chain as torch ops (`norm_rope_cast_ref`), also the reference;
- `tilelang`: what the fallback option `rotary+per_token_cast` runs (tile-kernels `apply_rotary`, then
  `per_token_cast`), when tilelang and tile_kernels import;
- `triton`: the in-tree kernel the role shipped before (`norm_rope_cast_triton`);
- `vllm`: the shipped entry `norm_rope_cast`, vLLM's `fused_inv_rope_fp8_quant` (vllm-project/vllm@6f51433).

FP8 outputs are compared dequantized. `--shapes` prints the measured shape list as JSON and exits without torch,
for the KX-microbench harness (`lab/microbench.py --role rope_cast`) to consume.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROTARY = 64
HEAD_DIM = 512
GROUP = 128
MAX_POSITION = 65536
SHAPES = [{"tokens": t, "heads": 64, "head_dim": HEAD_DIM, "rotary_dim": ROTARY, "group": GROUP}
          for t in (1, 8, 32, 128, 512)]

if __name__ == "__main__" and "--shapes" in sys.argv:
    print(json.dumps({"role": "rope_cast", "family": "deepseek_v4_1", "shapes": SHAPES}))
    sys.exit(0)

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _runner import FP8_STEP, TILELANG, Op, deepinfer_ops, dequant, main, scaled_max_error  # noqa: E402

from superinfer.kernels.fused.reference import norm_rope_cast_ref  # noqa: E402
from superinfer.kernels.fused.rope_cast import norm_rope_cast, norm_rope_cast_triton  # noqa: E402

KW = dict(offset=HEAD_DIM - ROTARY, neox=False, conjugate=True, group=GROUP)


def make(s, dev):
    inv_freq = 1.0 / (10000 ** (torch.arange(0, ROTARY, 2, device=dev).float() / ROTARY))
    freqs = torch.outer(torch.arange(MAX_POSITION, device=dev).float(), inv_freq)
    return {"x": torch.randn(s["tokens"], s["heads"], s["head_dim"], device=dev).bfloat16(),
            "positions": torch.randint(0, MAX_POSITION, (s["tokens"],), device=dev, dtype=torch.int64),
            "cache": torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()}


def chain_torch(x, positions, cache):
    return norm_rope_cast_ref(x, positions, cache, **KW)


def chain_tilelang(x, positions, cache):
    ops = deepinfer_ops()
    # in place, as `_wv_and_o_proj` rotates the context
    ops.apply_rotary(x[..., -ROTARY:], cache, None, positions=positions, interleaved=True, conjugate=True)
    return ops.per_token_cast(x.view(x.shape[0], -1), "e4m3", num_per_channels=GROUP, round_sf=True,
                              use_tma_aligned_col_major_sf=True, use_packed_ue8m0=False)


def chain_triton(x, positions, cache):
    return norm_rope_cast_triton(x, positions, cache, **KW)


def chain_vllm(x, positions, cache):
    return norm_rope_cast(x, positions, cache, **KW)


def error(out, ref, inputs):
    return scaled_max_error(dequant(*out, GROUP), dequant(*ref, GROUP))


def _bytes(s):
    n = s["tokens"] * s["heads"] * s["head_dim"]
    return n * 2 + n + n // GROUP * 4 + s["tokens"] * ROTARY * 4


OP = Op(
    name="rope_cast",
    shapes=SHAPES,
    make=make,
    reference=chain_torch,
    impls={"torch": chain_torch, **({"tilelang": chain_tilelang} if TILELANG else {}), "triton": chain_triton,
           "vllm": chain_vllm},
    tol=FP8_STEP,
    bytes=_bytes,
    error=error,
    cuda_only=frozenset({"tilelang", "triton", "vllm"}),
)

if __name__ == "__main__":
    sys.exit(main(OP))
