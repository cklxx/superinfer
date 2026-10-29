# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer check of DeepSeek V4.1 attention replacements against vLLM's own
module, TP4, inside the pinned image (deliverable 2 of si-attn).

vLLM's attention is not run-to-run deterministic on H200: Humming's MXFP8 GEMMs
pick stream-K at M <= 8 and add the partials with bf16 ``atomicAdd``
(humming/include/humming/epilogue/gmem_writer.cuh:26), so two calls on the same
input differ by about 1% at the output. The yardstick is therefore vLLM's own
spread, measured on every checked layer.

The engine runs the pinned serve config (superinfer/pins.yaml) except that it is
eager, so the hook below sees every decode step. It prefills one prompt of
``--context`` real tokens: the image's vLLM Python sources, tokenized in a fixed
order. On the first ``--steps`` pure decode steps (6 rows: DSpark k=5 verify),
each selected layer's attention call goes through ``_attn_check``:

1. snapshot the cache blocks the step writes (SWA, compressed, indexer K and
   compressor state, from the step's slot mappings) and the top-k / candidate
   buffer rows;
2. run vLLM's ``DeepseekV4Attention.forward`` twice from that snapshot: ``ref``
   and ``ref2``; ref2 vs ref is the noise;
3. for every candidate: restore the snapshot, run it, compare with ref:
   the output; the written cache rows decoded to floats; every other row of
   those blocks bit for bit; the top-512 and candidate-block sets;
4. optionally (``--samples``) time ref and each non-mutant candidate as CUDA
   graphs, 96 MB L2 flush before every replay;
5. record the layer's FlashMLA tile-scheduler plan, then leave ref's state
   and return ref's output, so the engine goes on as stock.

A candidate passes a layer if its output and written-row errors are at most
``max(--rel-tol, --noise-factor x noise)``, its top-k / candidate-block deficit
(1 - Jaccard) at most ``max(--topk-deficit, --noise-factor x noise)``, and no
untouched row changed. A candidate is ``module:function``, called as
``fn(attn, positions, hidden_states)`` with vLLM's forward context live; it
returns the TP-reduced bf16 [rows, 5120] and writes the caches as vLLM does.
``attn.attn_check_orig`` is vLLM's forward. ``vllm`` runs it a third time
(must pass); the ``mutant_*`` functions below (``mutants`` names all three)
must fail.

The plan check: every layer of one type must get a bitwise-identical FlashMLA
plan; the report also counts the distinct plan objects (one planner run each).

Run in the container from the checkout root, after node_check.sh:

    python3 superinfer/bench/attn_layer_check.py --context 4096 \\
        --candidates vllm,mutants
    python3 superinfer/bench/attn_layer_check.py --context 308930 \\
        --layers 0,2,3,20,21,24 --samples 100 --out /workspace/attn_300k.json

Prints one line a (candidate, layer, step, rank), the plan summary and
``ATTN-CHECK <candidate> PASS`` / ``FAIL`` and ``ATTN-PLANS PASS`` / ``FAIL``;
exits 0 only if every non-mutant candidate and the plans pass and every mutant
fails.
"""

import argparse
import hashlib
import importlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import regex as re

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
REVISION = "314113f8a7dadb388215396ba5fbee2c610a04d6"
ROWS = 6  # DSpark k=5 verify rows at c1
THINK_TAIL = [128804, 128821]  # Assistant, <think>
FLUSH_BYTES = 96 << 20
MUTANTS = [f"attn_layer_check:mutant_{m}" for m in ("out", "kv", "topk")]
# Packed records (V4 fp8_ds_mla, SM90): per page, the data rows, then the scale
# rows. KV: 448 e4m3 NoPE + 64 bf16 RoPE (576 B), 7 UE8M0 + pad (8 B).
# Indexer K: 128 e4m3 (128 B), one fp32 scale (4 B).
KV_DATA, KV_SCALES, NOPE = 576, 8, 448
IDX_DATA, IDX_SCALE = 128, 4


def layer_type(attn) -> str:
    if attn.compress_ratio == 0:
        return "W"
    src = "s" if attn.is_kv_source else ""
    if attn.compress_ratio == 2:
        return "C2" + src
    if attn.indexer is not None and not attn.is_kv_source:
        return "C1i"
    return "C1" + src


def mutant_out(attn, positions, hidden_states):
    """VLLM's output scaled by 1.1: rel L2 0.1."""
    return attn.attn_check_orig(positions, hidden_states, None) * 1.1


def mutant_kv(attn, positions, hidden_states):
    """VLLM's forward, then the NoPE bytes of the first written SWA row with
    bit 6 flipped."""
    from vllm.forward_context import get_forward_context

    out = attn.attn_check_orig(positions, hidden_states, None)
    md = get_forward_context().attn_metadata[attn.swa_cache_layer.prefix]
    cache = attn.swa_cache_layer.kv_cache
    slot = int(md.slot_mapping[0])
    row = cache[slot // cache.shape[1]].view(-1)[(slot % cache.shape[1]) * KV_DATA :]
    row[:NOPE] ^= 0x40
    return out


def mutant_topk(attn, positions, hidden_states):
    """VLLM's forward, then 64 of row 0's top-512 dropped (index layers)."""
    out = attn.attn_check_orig(positions, hidden_states, None)
    if attn.indexer is not None:
        attn.topk_indices_buffer[0, :64] = -1
    return out


def _load(spec: str):
    if spec == "vllm":
        return lambda attn, p, x: attn.attn_check_orig(p, x, None)
    mod, _, fn = spec.partition(":")
    return getattr(importlib.import_module(mod), fn)


def _decode(name: str, blocks, rows):
    """Floats of the given (block index, row) of saved cache blocks."""
    import torch

    b, r = rows
    if name == "compressor_state":
        return blocks[b, r].float()
    n, pb = blocks.shape[0], blocks.shape[1]
    flat = blocks.reshape(n, -1)
    if name == "indexer_k":
        vals = flat[:, : pb * IDX_DATA].reshape(n, pb, IDX_DATA)[b, r]
        scale = flat[:, pb * IDX_DATA : pb * (IDX_DATA + IDX_SCALE)]
        scale = scale.reshape(n, pb, IDX_SCALE)[b, r].contiguous().view(torch.float32)
        return vals.view(torch.float8_e4m3fn).float() * scale
    data = flat[:, : pb * KV_DATA].reshape(n, pb, KV_DATA)[b, r]
    exp = flat[:, pb * KV_DATA : pb * (KV_DATA + KV_SCALES)]
    exp = exp.reshape(n, pb, KV_SCALES)[b, r, : NOPE // 64].float() - 127
    nope = data[:, :NOPE].view(torch.float8_e4m3fn).float()
    nope = nope * torch.exp2(exp).repeat_interleave(64, dim=-1)
    rope = data[:, NOPE:].contiguous().view(torch.bfloat16).float()
    return torch.cat([nope, rope], dim=-1)


def _page_bytes(blocks):
    import torch

    return blocks.reshape(blocks.shape[0], -1).view(torch.uint8)


def _written_bytes(name: str, blocks, rows):
    """Mask over each saved block's bytes: True where a written row lives.
    The packed pages hold every row's data first, then every row's scales."""
    import torch

    pb = blocks.shape[1]
    page = _page_bytes(blocks)
    mask = torch.zeros(page.shape, dtype=torch.bool, device=page.device)
    b, r = rows
    if name == "compressor_state":
        row = page.shape[1] // pb
        spans = [(r * row, row)]
    elif name == "indexer_k":
        spans = [(r * IDX_DATA, IDX_DATA), (pb * IDX_DATA + r * IDX_SCALE, IDX_SCALE)]
    else:
        spans = [(r * KV_DATA, KV_DATA), (pb * KV_DATA + r * KV_SCALES, KV_SCALES)]
    for start, width in spans:
        cols = start[:, None] + torch.arange(width, device=page.device)
        mask[b[:, None], cols] = True
    return mask


def _rel(a, b) -> float:
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def _set_deficit(ref, got) -> float:
    """Largest per-row 1 - Jaccard of two index sets (-1 = padding)."""
    worst = 0.0
    for a, b in zip(ref.tolist(), got.tolist()):
        sa, sb = {i for i in a if i >= 0}, {i for i in b if i >= 0}
        worst = max(worst, 1 - len(sa & sb) / max(len(sa | sb), 1))
    return worst


class AttnLayerCheck:
    """Worker extension (``worker_extension_cls``): installs the hook on the
    target model's attention modules and returns the results."""

    def attn_check_install(self, cfg: dict) -> int:
        from vllm.models.deepseek_v41.attention import DeepseekV4Attention

        self._attn_cfg = cfg
        self._attn_results: list[dict] = []
        self._attn_steps: dict[int, int] = {}
        self._attn_cands = [(c, _load(c)) for c in cfg["candidates"]]
        self._attn_flush = None
        n = 0
        for name, mod in self.model_runner.model.named_modules():
            m = re.search(r"layers\.(\d+)\.attn$", name)
            if not (m and isinstance(mod, DeepseekV4Attention)):
                continue
            layer = int(m.group(1))
            if cfg["layers"] is not None and layer not in cfg["layers"]:
                continue
            mod.attn_check_orig = mod.forward

            def hooked(positions, hidden_states, llama_4_scaling=None, *, _a=mod):
                if not self._attn_wants(_a, hidden_states):
                    return _a.attn_check_orig(positions, hidden_states, llama_4_scaling)
                return self._attn_check(_a, positions, hidden_states)

            mod.forward = hooked
            n += 1
        return n

    def attn_check_results(self) -> list[dict]:
        return self._attn_results

    def _attn_wants(self, attn, hidden_states) -> bool:
        from vllm.forward_context import get_forward_context

        if hidden_states.shape[0] != ROWS:
            return False
        md = get_forward_context().attn_metadata
        if not isinstance(md, dict):
            return False
        swa = md.get(attn.swa_cache_layer.prefix)
        if swa is None or swa.num_prefills != 0 or swa.num_decode_tokens != ROWS:
            return False
        return self._attn_steps.get(attn.layer_id, 0) < self._attn_cfg["steps"]

    def _attn_regions(self, attn):
        """(name, tensor, block ids, written (block index, row)) of every cache
        block this step writes, plus the shared top-k / candidate buffer rows
        (block ids None)."""
        import torch

        from vllm.forward_context import get_forward_context

        md = get_forward_context().attn_metadata
        out = []

        def add(name, cache, slots):
            if cache is None or cache.numel() == 0:
                return
            slots = slots[:ROWS].long()
            slots = slots[slots >= 0]
            blocks = torch.unique(slots // cache.shape[1])
            rows = (
                torch.searchsorted(blocks, slots // cache.shape[1]),
                slots % cache.shape[1],
            )
            out.append((name, cache, blocks, rows))

        swa = attn.swa_cache_layer
        add("swa", swa.kv_cache, md[swa.prefix].slot_mapping)
        if attn.compressor is not None:
            add("compressed", attn.kv_cache, md[attn.prefix].slot_mapping)
            state = attn.compressor.state_cache
            if state is not None:
                add("compressor_state", state.kv_cache, md[state.prefix].slot_mapping)
        if attn.indexer is not None:
            if attn.indexer.owns_k:
                k = attn.indexer.k_cache
                add("indexer_k", k.kv_cache, md[k.prefix].slot_mapping)
            out.append(("topk", attn.topk_indices_buffer, None, None))
            if attn.candidate_block_buffer is not None:
                out.append(("candidates", attn.candidate_block_buffer, None, None))
        return out

    @staticmethod
    def _attn_save(regions):
        return [
            t[:ROWS].clone() if b is None else t[b].clone() for _, t, b, _ in regions
        ]

    @staticmethod
    def _attn_load(regions, saved):
        for (_, t, b, _), s in zip(regions, saved):
            if b is None:
                t[:ROWS].copy_(s)
            else:
                t[b] = s

    @staticmethod
    def _attn_compare(regions, ref, got, ref_state, got_state) -> dict:
        """Output rel L2, per-region written-row rel L2 or set deficit, and the
        bytes changed outside the written rows."""
        import torch

        res = {"out": _rel(got.float(), ref.float()), "bitwise": torch.equal(ref, got)}
        for (name, _, b, rows), rs, gs in zip(regions, ref_state, got_state):
            if b is None:
                res[name] = _set_deficit(rs, gs)
                continue
            res[name] = _rel(_decode(name, gs, rows), _decode(name, rs, rows))
            keep = ~_written_bytes(name, rs, rows)
            diff = _page_bytes(rs)[keep].ne(_page_bytes(gs)[keep])
            res[name + "_untouched_bytes"] = int(diff.sum().item())
        return res

    def _attn_plan(self, attn) -> dict:
        """The FlashMLA plan this layer's decode used: object id, a hash of its
        tensors and the planner's inputs (SWA and compressed key counts)."""
        from vllm.forward_context import get_forward_context

        md = get_forward_context().attn_metadata[attn.swa_cache_layer.prefix]
        sched = {0: md.tile_sched_swaonly, 1: md.tile_sched_c1a, 2: md.tile_sched_c2a}[
            attn.compress_ratio
        ]
        # DecodingSchedMeta's 8th int is padding the planner never writes
        # (FlashMLA kernels/params.h:20), so it is left out of the hash.
        meta = sched.tile_scheduler_metadata.view(-1, 8)[:, :7]
        h = hashlib.sha1()
        for t in (meta, sched.num_splits):
            h.update(t.contiguous().cpu().numpy().tobytes())
        lens = [md.decode_swa_lens[:ROWS].tolist()]
        if attn.compress_ratio:
            # What compute_global_topk_indices_and_lens hands the planner.
            top = attn.topk_indices_buffer[:ROWS]
            valid = md.is_valid_token[:ROWS]
            lens.append(((top >= 0).sum(-1) * valid).tolist())
        return {"object": id(sched), "hash": h.hexdigest(), "lens": lens}

    def _attn_time(self, fn, attn, positions, hidden_states) -> dict:
        import torch

        from vllm.distributed.parallel_state import graph_capture

        if self._attn_flush is None:
            self._attn_flush = torch.empty(
                FLUSH_BYTES, dtype=torch.uint8, device=hidden_states.device
            )
        torch.accelerator.synchronize()
        g = torch.cuda.CUDAGraph()
        with graph_capture(device=hidden_states.device) as ctx:
            fn(attn, positions, hidden_states)  # warm-up on the capture stream
            torch.cuda.current_stream().synchronize()
            with torch.cuda.graph(
                g, stream=ctx.stream, capture_error_mode="thread_local"
            ):
                fn(attn, positions, hidden_states)
        torch.accelerator.synchronize()
        n = self._attn_cfg["samples"]
        ev = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(n)
        ]
        for a, b in ev:
            self._attn_flush.zero_()
            a.record()
            g.replay()
            b.record()
        torch.accelerator.synchronize()
        us = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
        del g
        return {
            "p10": us[n // 10],
            "p50": statistics.median(us),
            "p90": us[n * 9 // 10],
            "n": n,
        }

    def _attn_check(self, attn, positions, hidden_states):
        import torch.distributed as dist

        step = self._attn_steps.get(attn.layer_id, 0)
        self._attn_steps[attn.layer_id] = step + 1
        regions = self._attn_regions(attn)
        before = self._attn_save(regions)
        ref_fn = _load("vllm")

        def run(fn):
            self._attn_load(regions, before)
            # Clone: the all-reduce may return a buffer the next call reuses.
            out = fn(attn, positions, hidden_states).clone()
            return out, self._attn_save(regions)

        ref, ref_state = run(ref_fn)
        plan = self._attn_plan(attn)
        ref2, ref2_state = run(ref_fn)
        base = {
            "layer": attn.layer_id,
            "type": layer_type(attn),
            "step": step,
            "rank": dist.get_rank() if dist.is_initialized() else 0,
            "context": int(positions.max().item()) + 1,
            "plan": plan,
            "noise": self._attn_compare(regions, ref, ref2, ref_state, ref2_state),
        }
        timed = bool(self._attn_cfg["samples"])
        if timed:
            base["ref_us"] = self._attn_time(ref_fn, attn, positions, hidden_states)
        for spec, fn in self._attn_cands:
            got, got_state = run(fn)
            res = dict(base, candidate=spec)
            res["err"] = self._attn_compare(regions, ref, got, ref_state, got_state)
            if timed and spec != "vllm" and ":mutant_" not in spec:
                res["cand_us"] = self._attn_time(fn, attn, positions, hidden_states)
            self._attn_results.append(res)

        self._attn_load(regions, ref_state)
        return ref


def build_prompt(tokenizer, n_tokens: int) -> list[int]:
    """``n_tokens`` real tokens: the image's vLLM sources in sorted order,
    ending on Assistant + <think> so the decode starts as a reply does."""
    import vllm

    ids: list[int] = []
    want = n_tokens - len(THINK_TAIL)
    for path in sorted(Path(vllm.__file__).parent.rglob("*.py")):
        text = path.read_text(errors="replace")
        ids += tokenizer.encode(text, add_special_tokens=False)
        if len(ids) >= want:
            break
    if len(ids) < want:
        sys.exit(f"only {len(ids)} source tokens for --context {n_tokens}")
    return ids[:want] + THINK_TAIL


def judge(res: dict, args) -> list[str]:
    """The checks a result fails (empty: pass)."""
    bad = []
    for key, err in res["err"].items():
        if key == "bitwise":
            continue
        if key.endswith("_untouched_bytes"):
            if err:
                bad.append(f"{key}={err}")
            continue
        floor = args.topk_deficit if key in ("topk", "candidates") else args.rel_tol
        bound = max(floor, args.noise_factor * res["noise"][key])
        if not err <= bound:  # NaN fails too
            bad.append(f"{key} {err:.2e}>{bound:.2e}")
    return bad


def report(results: list[dict], args) -> dict[str, bool]:
    """Print a line a result; a candidate passes if all its results do."""
    verdict: dict[str, bool] = {}
    for r in sorted(
        results, key=lambda r: (r["candidate"], r["layer"], r["step"], r["rank"])
    ):
        bad = judge(r, args)
        verdict[r["candidate"]] = verdict.get(r["candidate"], True) and not bad
        us = f" ref {r['ref_us']['p50']:.1f}us" if "ref_us" in r else ""
        if "cand_us" in r:
            us += f" cand {r['cand_us']['p50']:.1f}us"
        err = " ".join(
            f"{k} {v:.1e}/{r['noise'][k]:.1e}"
            for k, v in r["err"].items()
            if k != "bitwise" and not k.endswith("_untouched_bytes")
        )
        print(
            f"{r['candidate']} layer {r['layer']:2d} {r['type']:4s} step "
            f"{r['step']} rank {r['rank']} ctx {r['context']}: err/noise {err}{us} "
            f"{'ok' if not bad else 'BAD ' + ', '.join(bad)}"
        )
    return verdict


def check_plans(results: list[dict]) -> bool:
    """Every layer of a type and step must get one bitwise-identical plan."""
    plans: dict[tuple, set] = {}
    objects: dict[tuple, set] = {}
    inputs: dict[tuple, set] = {}
    for r in results:
        if r["candidate"] != results[0]["candidate"]:
            continue
        key = (r["rank"], r["step"], r["type"].rstrip("is"))
        plans.setdefault(key, set()).add(r["plan"]["hash"])
        objects.setdefault(key, set()).add(r["plan"]["object"])
        inputs.setdefault(key, set()).add(str(r["plan"].get("lens")))
    for key in sorted(plans):
        print(
            f"plans rank {key[0]} step {key[1]} type {key[2]}: "
            f"{len(plans[key])} distinct, {len(objects[key])} planner runs, "
            f"{len(inputs[key])} distinct planner inputs"
        )
    return all(len(h) == 1 for h in plans.values())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--layers", default="all", help="comma list of layer ids, or all")
    p.add_argument("--steps", type=int, default=1, help="decode steps a layer")
    p.add_argument(
        "--candidates", default="vllm", help="comma list: vllm, mutants or module:fn"
    )
    p.add_argument("--samples", type=int, default=0, help="timed replays (0: none)")
    p.add_argument("--rel-tol", type=float, default=2e-3, help="rel L2 floor")
    p.add_argument("--topk-deficit", type=float, default=0.03, help="1-Jaccard floor")
    p.add_argument("--noise-factor", type=float, default=3.0)
    p.add_argument("--out", default="attn_layer_check.json")
    args = p.parse_args()
    cands = [
        c
        for spec in args.candidates.split(",")
        for c in (MUTANTS if spec == "mutants" else [spec])
    ]

    from vllm import LLM, SamplingParams
    from vllm.config.engram import EngramConfig
    from vllm.inputs import TokensPrompt

    t0 = time.time()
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
        max_model_len=1048576,
        max_num_batched_tokens=4096,
        max_num_seqs=16,
        safetensors_load_strategy="prefetch",
        enforce_eager=True,
        worker_extension_cls=f"{Path(__file__).stem}.AttnLayerCheck",
    )
    layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    cfg = {
        "layers": layers,
        "steps": args.steps,
        "candidates": cands,
        "samples": args.samples,
    }
    hooked = llm.collective_rpc("attn_check_install", args=(cfg,))
    print(
        f"engine up in {time.time() - t0:.0f} s; hooked per rank {hooked}", flush=True
    )

    ids = build_prompt(llm.get_tokenizer(), args.context)
    t0 = time.time()
    llm.generate(
        TokensPrompt(prompt_token_ids=ids),
        SamplingParams(max_tokens=8 * (args.steps + 1), temperature=0, ignore_eos=True),
    )
    print(f"prefill + decode in {time.time() - t0:.0f} s", flush=True)

    results = [r for rank in llm.collective_rpc("attn_check_results") for r in rank]
    Path(args.out).write_text(
        json.dumps(
            {"args": vars(args), "prompt_tokens": len(ids), "results": results},
            indent=1,
        )
    )
    if not results:
        sys.exit("ATTN-CHECK FAIL: no decode step reached the hook")
    verdict = report(results, args)
    ok = True
    for cand, good in verdict.items():
        mutant = ":mutant_" in cand
        ok &= good != mutant
        print(
            f"ATTN-CHECK {cand} {'PASS' if good else 'FAIL'}"
            f"{' (mutant: must fail)' if mutant else ''}"
        )
    plans_ok = check_plans(results)
    print(f"ATTN-PLANS {'PASS' if plans_ok else 'FAIL'}")
    print(f"results in {args.out}")
    sys.exit(0 if ok and plans_ok else 1)


if __name__ == "__main__":
    # The workers import this module (the extension) and the candidates'.
    here = Path(__file__).resolve().parent
    paths = [str(here), str(here.parents[1]), os.environ.get("PYTHONPATH", "")]
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
    sys.path[:0] = paths[:2]
    main()
