# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which DeepSeek V4.1 FlashMLA layers take which superinfer attention path.

Runs ``DeepseekV4FlashMLAAttention.__init__`` (its parent's constructor
stubbed) for each of the 40 backbone layers of a V4.1 ``config.json``, with
the roles ``attention.py`` gives them: a compressor on ``kv_source_layer_ids``,
an indexer on ``index_source_layer_ids`` (a ``SparseAttnIndexer`` with an FP8
cache, candidate blocks on the candidate source and the layers after it).
Prints use_back_half / use_layer_kernel / use_indexer_kernel per layer for the
flags in the environment (SUPERINFER_ATTN_BACK_HALF / _LAYER / _INDEXER), so
two trees can be diffed:

    SUPERINFER_ATTN_LAYER=1 python superinfer/kernels/attn_layer/check_layer_flags.py \\
        --config config.json
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.append(str(Path(__file__).resolve().parents[3]))


def layer_roles(cfg: dict):
    kv, ix = cfg["kv_source_layer_ids"], cfg["index_source_layer_ids"]
    cand = cfg.get("candidate_source_layer_id", -1)
    for layer in range(cfg["num_hidden_layers"]):
        yield (
            layer,
            int(cfg["compress_ratios"][layer]),
            layer in kv,
            layer in ix,
            layer == cand,
            0 <= cand < layer,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    cfg = json.loads(ap.parse_args().config.read_text())
    cfg = cfg.get("text_config", cfg)

    import importlib.util

    from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
    from vllm.models.deepseek_v41 import attention

    # This tree's flashmla.py, whichever vLLM is installed.
    name = "vllm.models.deepseek_v41.nvidia.flashmla"
    src = Path(__file__).resolve().parents[3] / (name.replace(".", "/") + ".py")
    spec = importlib.util.spec_from_file_location(name, src)
    flashmla = importlib.util.module_from_spec(spec)
    sys.modules[name] = flashmla
    spec.loader.exec_module(flashmla)

    dev = torch.device("cuda")
    topk = torch.empty(8, cfg["index_topk"], dtype=torch.int32, device=dev)
    blocks = torch.empty(8, cfg["candidate_topk_blocks"], dtype=torch.int32, device=dev)
    roles = {}

    def fake_init(self, *args, **kwargs):
        torch.nn.Module.__init__(self)
        _, ratio, kv_src, ix_src, cand_src, uses_cand = roles[kwargs["layer"]]
        self.compress_ratio = ratio
        self.compressor = object() if kv_src else None
        self.topk_indices_buffer = topk if ratio else None
        self.indexer = None
        if ix_src:
            op = SparseAttnIndexer.__new__(SparseAttnIndexer)
            torch.nn.Module.__init__(op)
            op.__dict__.update(
                candidate_blocks=blocks if cand_src or uses_cand else None,
                candidate_write=cand_src,
                candidate_block_size=cfg["candidate_block_size"],
                use_fp4_cache=False,
                head_dim=cfg["index_head_dim"],
                topk_tokens=cfg["index_topk"],
                dcp_world_size=1,
                use_pcp=False,
                topk_indices_buffer=topk,
            )
            self.indexer = SimpleNamespace(
                indexer_op=op,
                indexer_weights_dtype=torch.float32,
                n_head=cfg["index_n_heads"],
            )
        self._o_proj_block_size = 128

    attention.DeepseekV4Attention.__init__ = fake_init
    flashmla.compute_fp8_einsum_recipe = lambda *a: (None, None)
    flashmla.register_dsv41_o_proj_warmup = lambda *a: None
    cls = flashmla.DeepseekV4FlashMLAAttention
    for r in layer_roles(cfg):
        roles[r[0]] = r
        a = cls(layer=r[0])
        print(
            f"layer {r[0]:2d} ratio {r[1]} compressor {int(r[2])} indexer {int(r[3])}:"
            f" back_half {int(a.use_back_half)}"
            f" layer_kernel {int(a.use_layer_kernel)}"
            f" indexer_kernel {int(getattr(a, 'use_indexer_kernel', False))}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
