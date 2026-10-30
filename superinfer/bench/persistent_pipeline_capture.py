# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded real TP4 trajectories for a rank-local two-layer replay.

This runs eager: it captures state, not FULL-graph latency or a speedup.
Only selected experts are exported; replay must reject unseen expert IDs.
Artifacts contain CPU tensors and primitive containers (load weights_only=True).
"""

import argparse
import hashlib
import inspect
import json
import os
import sys
from pathlib import Path

import regex as re


def cpu_tree(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True).contiguous()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (tuple, list)):
        return [cpu_tree(v) for v in value]
    if isinstance(value, dict):
        return {str(k): cpu_tree(v) for k, v in value.items()}
    raise TypeError(f"unsupported capture object: {type(value)}")


def tensor_bytes(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(v) for v in value)
    return 0


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class PipelineCapture:
    def pipeline_capture_install(self, cfg):
        import torch

        from superinfer.kernels.attn_layer import back_half as bh
        from superinfer.kernels.moe_gemm import dock
        from vllm.distributed import get_tensor_model_parallel_rank
        from vllm.models.deepseek_v41.nvidia import model

        self._pc_cfg = cfg
        self._pc_rank = get_tensor_model_parallel_rank()
        self._pc_dir = Path(cfg["out"]) / f"rank{self._pc_rank}"
        self._pc_dir.mkdir(exist_ok=False)
        self._pc_files = []
        self._pc_bytes = 0
        self._pc_counts = {}
        self._pc_experts = {}
        self._pc_active = None
        self._pc_record = None
        selected = {}
        for name, module in self.model_runner.model.named_modules():
            match = re.search(r"(?:^|\.)layers\.(\d+)$", name)
            if match and isinstance(module, model.DeepseekV4DecoderLayer):
                layer = int(match[1])
                if layer in (cfg["layer"], cfg["layer"] + 1, cfg["layer"] + 2):
                    if layer in selected:
                        raise RuntimeError(f"ambiguous target layer {layer}")
                    selected[layer] = module
        if len(selected) != 3:
            raise RuntimeError(f"need two layers and terminal boundary: {selected}")
        self._pc_modules = selected
        for layer, module in selected.items():
            attn = module.attn
            if attn.compressor is not None or attn.indexer is not None:
                raise RuntimeError(f"layer {layer} is not a regular attention layer")
            if module.engram is not None:
                raise RuntimeError(f"layer {layer} has Engram")
            if not attn.use_layer_kernel:
                raise RuntimeError(f"layer {layer} has no whole-attention kernel")
            if not module.fuse_mhc_all_reduce or attn.wo_b.reduce_results:
                raise RuntimeError("capture requires local partials at mHC seams")
            original = module.forward
            signature = inspect.signature(original)

            def decoder(*args, _layer=layer, _orig=original, _sig=signature, **kw):
                bound = _sig.bind(*args, **kw)
                positions = bound.arguments["positions"]
                count = self._pc_counts.get(_layer, 0)
                if not self._pc_wants(selected[_layer].attn, positions, count):
                    return _orig(*args, **kw)
                torch.accelerator.synchronize()
                self._pc_active = (_layer, count)
                self._pc_record = {
                    "layer": _layer,
                    "step": count,
                    "decoder_input": cpu_tree(bound.arguments),
                    "fuse_mhc_all_reduce": selected[_layer].fuse_mhc_all_reduce,
                    "attention_reduce_results": selected[
                        _layer
                    ].attn.wo_b.reduce_results,
                    "seams": [],
                }
                try:
                    result = _orig(*args, **kw)
                    torch.accelerator.synchronize()
                    self._pc_record["decoder_output"] = cpu_tree(result)
                    if len(self._pc_record["seams"]) != 2:
                        raise RuntimeError("expected attention and FFN mHC seams")
                    if _layer < cfg["layer"] + 2:
                        for key in (
                            "attention",
                            "attention_partial",
                            "routes",
                            "shared",
                        ):
                            if key not in self._pc_record:
                                raise RuntimeError(f"missing {key} capture")
                    self._pc_save(f"layer{_layer}-step{count}.pt", self._pc_record)
                    self._pc_counts[_layer] = count + 1
                    return result
                finally:
                    self._pc_active = self._pc_record = None

            module.forward = decoder
            if layer < cfg["layer"] + 2:
                self._pc_hook_attention(attn, layer)
                shared = module.ffn.shared_experts
                if shared is None:
                    raise RuntimeError("missing shared expert")
                shared_original = shared.forward

                def shared_forward(*args, _orig=shared_original, **kw):
                    result = _orig(*args, **kw)
                    if self._pc_active is not None:
                        torch.accelerator.synchronize()
                        self._pc_record["shared"] = cpu_tree(
                            {"args": args, "kwargs": kw, "output": result}
                        )
                    return result

                shared.forward = shared_forward

        seam_original = model.mhc_shifted_post_pre
        seam_signature = inspect.signature(seam_original)

        def seam(*args, **kw):
            if self._pc_active is None:
                return seam_original(*args, **kw)
            torch.accelerator.synchronize()
            bound = seam_signature.bind(*args, **kw)
            bound.apply_defaults()
            # Stream objects are execution context, not replay input tensors.
            stream = bound.arguments.pop("stream", None)
            state = {
                "input": cpu_tree(bound.arguments),
                "side_stream": stream is not None,
            }
            result = seam_original(*args, **kw)
            torch.accelerator.synchronize()
            state["output"] = cpu_tree(result)
            self._pc_record["seams"].append(state)
            return result

        model.mhc_shifted_post_pre = seam
        partial_original = bh._run_front_layer

        def partial(attn, positions, hidden_states, md, out):
            taken = partial_original(attn, positions, hidden_states, md, out)
            if self._pc_active is not None and self._pc_active[0] < cfg["layer"] + 2:
                if not taken:
                    raise RuntimeError("regular attention kernel fell back")
                self._pc_record["attention_partial"] = cpu_tree(out)
            return taken

        bh._run_front_layer = partial
        dock_original = dock.Dock.apply
        dock_signature = inspect.signature(dock_original)

        def routed(instance, *args, **kw):
            if self._pc_active is None or self._pc_active[0] >= cfg["layer"] + 2:
                return dock_original(instance, *args, **kw)
            bound = dock_signature.bind(instance, *args, **kw).arguments
            layer, _ = self._pc_active
            ids = bound["topk_ids"]
            selected_ids = torch.unique(ids).long()
            if bool((selected_ids < 0).any()):
                raise RuntimeError("negative route ID")
            saved = self._pc_experts.setdefault(layer, set())
            new = [i for i in selected_ids.tolist() if i not in saved]
            if new:
                index = torch.tensor(new, device=ids.device, dtype=torch.long)
                weights = {"expert_ids": index}
                for key in ("w1", "w2", "w1_scale", "w2_scale"):
                    value = bound[key]
                    if value.shape[0] < instance.num_experts:
                        raise RuntimeError(f"unsupported expert layout: {key}")
                    weights[key] = value.index_select(0, index)
                self._pc_save(f"layer{layer}-experts-{len(saved)}.pt", weights)
                saved.update(new)
            state = cpu_tree(
                {k: bound[k] for k in ("hidden_states", "topk_weights", "topk_ids")}
            )
            taken = dock_original(instance, *args, **kw)
            if not taken:
                raise RuntimeError("routed expert dock fell back")
            state["output"] = cpu_tree(bound["output"])
            state["kernel"] = instance.last
            state["num_experts"] = instance.num_experts
            state["intermediate"] = instance.intermediate
            state["swiglu_limit"] = instance.limit
            state["ring_tokens"] = dock.RING_TOKENS
            self._pc_record["routes"] = state
            return taken

        dock.Dock.apply = routed
        return sorted(selected)

    def _pc_wants(self, attn, positions, count):
        from vllm.forward_context import get_forward_context

        if positions.numel() != 6 or count >= self._pc_cfg["steps"]:
            return False
        md = get_forward_context().attn_metadata
        if not isinstance(md, dict):
            return False
        swa = md.get(attn.swa_cache_layer.prefix)
        return swa is not None and swa.num_prefills == 0 and swa.num_decode_tokens == 6

    def _pc_save(self, name, value):
        import torch

        cap = self._pc_cfg["max_rank_bytes"]
        if self._pc_bytes + tensor_bytes(value) + (1 << 20) > cap:
            raise RuntimeError("per-rank capture size cap exceeded")
        path = self._pc_dir / name
        if path.exists():
            raise FileExistsError(path)
        torch.save(cpu_tree(value), path)
        size = path.stat().st_size
        self._pc_bytes += size
        if self._pc_bytes > cap:
            raise RuntimeError("serialized per-rank capture size cap exceeded")
        self._pc_files.append({"name": name, "bytes": size, "sha256": sha256(path)})

    def _pc_hook_attention(self, attn, layer):
        import torch

        from superinfer.kernels.attn_layer import back_half as bh
        from vllm.forward_context import get_forward_context

        original = attn.forward
        weights_saved = False

        def forward(positions, hidden_states, *args, **kw):
            nonlocal weights_saved
            if self._pc_active is None:
                return original(positions, hidden_states, *args, **kw)
            bh.install_front(attn)
            if not weights_saved:
                module = self._pc_modules[layer]
                weights = {
                    name: getattr(attn, name)
                    for name in ("_bh_wa", "_bh_wb", "_bh_wqkv", "_bh_wqb")
                }
                weights.update(
                    {
                        "q_norm": attn.q_norm.weight,
                        "kv_norm": attn.kv_norm.weight,
                        "sink": attn.attn_sink,
                        "eps": attn.eps,
                        "scale": attn.scale,
                        "decoder": dict(module.named_parameters(recurse=False)),
                        "attn_norm": dict(module.attn_norm.named_parameters()),
                        "ffn_norm": dict(module.ffn_norm.named_parameters()),
                        "gate": dict(module.ffn.gate.named_parameters()),
                        "shared": dict(module.ffn.shared_experts.named_parameters()),
                    }
                )
                shared = module.ffn.shared_experts
                dense = {}
                for name in ("gate_up_proj", "down_proj"):
                    projection = getattr(shared, name)
                    dense[name] = bh.dense_weight(
                        lambda x, p=projection: p.quant_method.apply(p, x, None),
                        projection.input_size_per_partition,
                        hidden_states.device,
                    )
                weights["shared_dense_readback"] = dense
                weights["shared_swiglu_limit"] = (
                    module.ffn.experts.moe_config.swiglu_limit
                )
                self._pc_save(f"layer{layer}-weights.pt", weights)
                weights_saved = True
            md = get_forward_context().attn_metadata
            swa = md[attn.swa_cache_layer.prefix]
            indices = swa.decode_swa_indices[:6]
            slots = swa.slot_mapping[:6]
            cache = attn.swa_cache_layer.kv_cache
            live = torch.cat((indices.flatten().long(), slots.long()))
            blocks = torch.unique(live[live >= 0] // cache.shape[1])
            state = {
                "input": hidden_states,
                "positions": positions,
                "cos_sin_rows": attn.rotary_emb.cos_sin_cache[positions],
                "swa_indices": indices,
                "swa_lens": swa.decode_swa_lens[:6],
                "slot_mapping": slots,
                "swa_block_ids": blocks,
                "swa_before": cache[blocks],
            }
            if attn.compress_ratio:
                cmd = md[attn.compressed_cache_prefix]
                cmp = attn._compressed_kv_cache()
                top = attn.topk_indices_buffer[:6]
                req = swa.token_to_req_indices[:6].long()
                table = cmd.block_table[: swa.num_decodes]
                used = []
                for row in range(6):
                    if not bool(swa.is_valid_token[row]):
                        continue
                    valid = top[row][top[row] >= 0].long()
                    used.append(table[req[row], valid // cmp.shape[1]])
                cmp_blocks = (
                    torch.unique(torch.cat(used).long())
                    if used
                    else torch.empty(0, dtype=torch.long, device=top.device)
                )
                if bool((cmp_blocks < 0).any()):
                    raise RuntimeError("negative compressed block")
                state["compressed"] = {
                    "block_ids": cmp_blocks,
                    "pages": cmp[cmp_blocks],
                    "topk": top,
                    "token_to_req": req,
                    "block_table": table,
                    "valid": swa.is_valid_token[:6],
                }
            state = cpu_tree(state)
            result = original(positions, hidden_states, *args, **kw)
            state["output"] = cpu_tree(result)
            state["swa_after"] = cpu_tree(cache[blocks])
            self._pc_record["attention"] = state
            return result

        attn.forward = forward

    def pipeline_capture_finish(self):
        cfg = self._pc_cfg
        for layer in range(cfg["layer"], cfg["layer"] + 3):
            if self._pc_counts.get(layer) != cfg["steps"]:
                raise RuntimeError(f"incomplete layer {layer}: {self._pc_counts}")
        result = {
            "schema": 1,
            "rank": self._pc_rank,
            "configuration": cfg,
            "mode": "eager-real-trajectory-not-graph-timing",
            "counts": self._pc_counts,
            "selected_experts": {
                str(k): sorted(v) for k, v in self._pc_experts.items()
            },
            "bytes": self._pc_bytes,
            "files": self._pc_files,
        }
        (self._pc_dir / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--layer", type=int, default=9)
    parser.add_argument("--steps", type=int, choices=(1, 2), default=2)
    parser.add_argument("--context", type=int, default=4096)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(exist_ok=False)
    from superinfer.bench.attn_layer_check import MODEL, REVISION, build_prompt
    from vllm import LLM, SamplingParams
    from vllm.config.engram import EngramConfig
    from vllm.inputs import TokensPrompt

    cfg = dict(vars(args), out=str(out), max_rank_bytes=1 << 30)
    llm = LLM(
        model=MODEL,
        revision=REVISION,
        tensor_parallel_size=4,
        language_model_only=True,
        tokenizer_mode="deepseek_v41",
        engram_config=EngramConfig(cpu_offload=True),
        speculative_config={
            "method": "dspark",
            "num_speculative_tokens": 5,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "synthetic",
            "synthetic_acceptance_length": 3.51,
            "enable_adaptive_verification": False,
        },
        max_model_len=16384,
        max_num_batched_tokens=4096,
        max_num_seqs=16,
        safetensors_load_strategy="prefetch",
        enforce_eager=True,
        worker_extension_cls="superinfer.bench.persistent_pipeline_capture.PipelineCapture",
    )
    installed = llm.collective_rpc("pipeline_capture_install", args=(cfg,))
    print(f"PIPELINE-CAPTURE installed={installed}", flush=True)
    ids = build_prompt(llm.get_tokenizer(), args.context)
    llm.generate(
        TokensPrompt(prompt_token_ids=ids),
        SamplingParams(
            max_tokens=32,
            temperature=0,
            ignore_eos=True,
        ),
    )
    results = llm.collective_rpc("pipeline_capture_finish")
    if sorted(r["rank"] for r in results) != list(range(4)):
        raise RuntimeError("missing TP rank")
    manifest = {
        "model": MODEL,
        "revision": REVISION,
        "ranks": results,
        "limitations": [
            "eager trajectory, not graph timing",
            "only observed routed expert weights exported",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"PIPELINE-CAPTURE PASS bytes={sum(r['bytes'] for r in results)}", flush=True)


if __name__ == "__main__":
    root = str(Path(__file__).resolve().parents[2])
    sys.path.insert(0, root)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        filter(None, [root, os.environ.get("PYTHONPATH")])
    )
    main()
