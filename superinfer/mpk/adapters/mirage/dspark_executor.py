"""V4.1 DSpark draft/strict-verify executor on the real CPU plan runtime.

The reduced fixture exercises the supported plain decoder, not release HC/compressed
attention. No GPU imports or discovery on the CPU path. Device times are unavailable on CPU; measured
host times live in a separate optional file so observations are byte deterministic.

--device is the MPK path. It writes the same observation contract (write_observations) or nothing:
without a CUDA device it prints `DSPARK-EXEC: REFUSED no CUDA device`, and with one it names the MPK
pieces that are still missing (device_missing) instead of producing a number.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from superinfer.engine._safetensors import load_checkpoint
from superinfer.mpk.adapters.cpu.runtime import PAGE_SIZE, CPUGroupRuntime, CPURuntime, _stored
from superinfer.mpk.adapters.mirage import single_card as sc
from superinfer.mpk.adapters.mirage.dspark_bench import POLICIES, require, selected_length
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders.packed_weight import PackedWeight

RUNTIME = Path(__file__).resolve().parent / "runtime"
DEVICE_TIME_NOTE = (
    "n/a on CPU: record CUDA-event full draft/target/verify/commit iteration durations "
    "and launch-to-first-token TTFT in the persistent on-card DSpark step log"
)


# The --rows-check fixture's main layers: L0 window-only, L1-L2 C2 (L1 the KV and index source), L3-L4 C1 (L3 the KV
# source, L4 its own index source); MTP entries 0. index_topk 8 is below the compressed count the check reaches.
COMPRESSED = dict(compress_ratios=[0, 2, 2, 1, 1, 0, 0, 0], kv_source_layer_ids=[1, 3],
                  index_source_layer_ids=[1, 3, 4], index_topk=8)


def write_fixture(root: Path, seed: int, compressed: bool = False) -> None:
    """Seeded tensor checkpoint, including all three actual draft decoder layers and heads. `compressed`: five main
    layers with COMPRESSED's CSA/HCA layout instead of three window-only ones."""
    widths = dict(
        vocab_size=256,
        hidden_size=64,
        num_attention_heads=8,
        head_dim=32,
        qk_rope_head_dim=16,
        q_lora_rank=32,
        o_lora_rank=32,
        o_groups=8,
        moe_intermediate_size=64,
    )
    if compressed:
        widths |= COMPRESSED
    weights.write_synthetic(root, layers=5 if compressed else 3, experts=16, seed=seed, tiny=True, widths=widths)
    cfg = json.loads((root / "config.json").read_text())
    t = cfg["text_config"]
    t.update(
        dspark_block_size=8,
        dspark_target_layer_ids=[0, 1, 2],
        dspark_markov_rank=16,
        dspark_n_routed_experts=16,
        dspark_num_experts_per_tok=3,
        dspark_noise_token_id=3,
        num_nextn_predict_layers=3,
    )
    cfg["fixture"] = {
        "kind": "DSpark reduced CPU plain decoder",
        "seed": seed,
        "scope": "seeded tensors; no release HC" + ("" if compressed else ", compressed attention") + " or speed claim",
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    draft_cfg = draft_config(cfg)
    tensors = {}
    for _, entries in weights._synthetic_tensors(draft_cfg["text_config"]):
        for name, spec in entries.items():
            if name.startswith("layers."):
                tensors[name.replace("layers.", "mtp.", 1)] = spec
    h, v, r = t["hidden_size"], t["vocab_size"], t["dspark_markov_rank"]
    tensors.update(
        {
            "mtp.0.main_proj.weight": ("BF16", (h, 3 * h)),
            "mtp.0.main_norm.weight": ("BF16", (h,)),
            "mtp.2.norm.weight": ("BF16", (h,)),
            "mtp.2.markov_head.embed.weight": ("BF16", (v, r)),
            "mtp.2.markov_head.head.weight": ("BF16", (v, r)),
            "mtp.2.confidence_head.proj.weight": ("BF16", (1, h + r)),
        }
    )
    shard = "dspark.safetensors"
    weights._write_synthetic_shard(root / shard, tensors, np.random.default_rng(seed + 1), random_max=None, trained_scale=True)
    index = json.loads((root / weights.INDEX).read_text())
    index["weight_map"].update(dict.fromkeys(tensors, shard))
    index["metadata"]["total_size"] += sum(np.prod(shape).item() * (2 if dtype == "BF16" else 4) for dtype, shape in tensors.values())
    (root / weights.INDEX).write_text(json.dumps(index, indent=2) + "\n")


def draft_config(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    t = cfg["text_config"]
    n = t["num_nextn_predict_layers"]
    t.update(
        num_hidden_layers=n,
        n_routed_experts=t["dspark_n_routed_experts"],
        num_experts_per_tok=t["dspark_num_experts_per_tok"],
        first_k_dense_replace=0,
        compress_ratios=[0] * (2 * n),
        kv_source_layer_ids=list(range(n)),
        index_source_layer_ids=list(range(n)),
        engram_layer_ids=[],
    )
    return cfg


def draft_aliases(tensors, last: int) -> dict[str, str]:
    """Draft-plan tensor name -> checkpoint name: the mtp.* layers as layers.*, the shared embedding and head."""
    aliases = {"embed.weight": "embed.weight", "head.weight": "head.weight", "norm.weight": f"mtp.{last}.norm.weight"}
    for name in tensors:
        if name.startswith("mtp.") and name.split(".", 2)[2].startswith(("attn", "ffn", "hc_")):
            aliases[name.replace("mtp.", "layers.", 1)] = name
    return aliases


def draft_index(index: weights.CheckpointIndex, aliases: dict[str, str]) -> weights.CheckpointIndex:
    return replace(index, config=draft_config(index.config),
                   tensors={name: index.tensors[src] for name, src in aliases.items() if src in index.tensors})


def bind(index: weights.CheckpointIndex, world: int, max_len: int, rows: int = 1) -> CPURuntime:
    plan = build_v41_graph(index.config, seq_len=max_len - 1, max_new=1, rows=rows)
    pmap = weights.map_parameters(index, plan, packed_weights=True)
    kw = dict(config=index.config, max_batch_size=1, max_model_len=max_len, weights=pmap)
    return CPURuntime(plan, **kw) if world == 1 else CPUGroupRuntime(plan, world=world, **kw)


def ranks(runtime: CPURuntime) -> list[CPURuntime]:
    return runtime.ranks if isinstance(runtime, CPUGroupRuntime) else [runtime]


def block(runtime: CPURuntime, token_ids: list[int], start: int) -> list[dict]:
    """The draft block as one R-row pass (R = len(token_ids)) through the real plan ops, with bidirectional block
    attention: every row gathers the same window, the committed context and the whole block.

    Every row's KV store runs before any row gathers that layer. The group executes each reduction once for all
    rows, as the device's one pass does, and counts it once.
    """
    rs = ranks(runtime)
    for rank in rs:
        rank.resident_weight_bytes()
        rank.block_start = max(0, start - rank.cfg["sliding_window"])
        rank.block_end = start + len(token_ids)
    envs = [{"tokens": torch.tensor([[token] for token in token_ids], dtype=torch.int64)} for _ in rs]
    last = start + len(token_ids) - 1  # the R-row pass names its last row's position
    try:
        with torch.inference_mode():
            for ops in zip(*(rank.plan.ops for rank in rs), strict=True):
                if ops[0].name in ("allreduce", "argmax_allreduce"):
                    runtime.collective_count += 1
                    key = "x_partial" if ops[0].name == "allreduce" else "argmax_slots"
                    dtype = torch.float64 if key == "x_partial" else torch.float32
                    total = envs[0][key].to(dtype)
                    for env in envs[1:]:
                        total = total + env[key].to(dtype)
                    for env in envs:
                        env["x" if key == "x_partial" else key] = _stored("x" if key == "x_partial" else key, total)
                else:
                    for rank, op, env in zip(rs, ops, envs, strict=True):
                        rank._apply(op, env, 0, last)
        return [{"hidden": envs[0]["x"][t:t + 1], "logits": torch.cat([e["logits"][t].float() for e in envs])}
                for t in range(len(token_ids))]
    finally:
        for rank in rs:
            rank.block_start = rank.block_end = None


class Executor:
    def __init__(self, model: Path, world: int, max_len: int) -> None:
        self.index = weights.open_checkpoint(model)
        self.cfg = self.index.config
        self.t = self.cfg["text_config"]
        require(self.t["num_nextn_predict_layers"] == 3, "DSpark requires the three checkpoint draft layers")
        self.features = self.t["dspark_target_layer_ids"]
        require(
            all(0 <= i < self.t["num_hidden_layers"] for i in self.features), "DSpark target feature layers are absent from the checkpoint"
        )
        self.target = bind(self.index, world, max_len)
        self.target.observe(self.features)
        last = self.t["num_nextn_predict_layers"] - 1
        aliases = draft_aliases(self.index.tensors, last)
        self.draft = bind(draft_index(self.index, aliases), world, max_len)
        reverse = {src: name for name, src in aliases.items()}
        self.heads = {}
        head_names = {
            "mtp.0.main_proj.weight",
            "mtp.0.main_norm.weight",
            f"mtp.{last}.markov_head.embed.weight",
            f"mtp.{last}.markov_head.head.weight",
            f"mtp.{last}.confidence_head.proj.weight",
        }

        def consume(name: str, dtype: str, shape: tuple[int, ...], data: memoryview) -> None:
            self.target.load_weight(name, dtype, shape, data)
            if name in reverse:
                self.draft.load_weight(reverse[name], dtype, shape, data)
            if name in head_names:
                require(dtype == "BF16", f"CPU DSpark head {name} needs BF16; packed projection is not supported")
                self.heads[name] = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(shape)

        load_checkpoint(model, consume)
        require(set(self.heads) == head_names, "checkpoint is missing DSpark projection, Markov or confidence weights")
        self.last = last
        self.world = world

    def propose(self, golden: int, start: int, cap: int) -> tuple[list[int], list[float]]:
        # Target features at committed positions only. No rejected suffix can reach the draft context.
        self.draft.free(0)
        rs = ranks(self.draft)
        for rank in rs:
            rank.resident_weight_bytes()
        with torch.inference_mode():
            for position in range(max(0, start - self.t["sliding_window"]), start):
                fs = self.target.observations[position]["features"]
                x = torch.cat([fs[layer] for layer in self.features], dim=-1)
                x = torch.nn.functional.linear(x, self.heads["mtp.0.main_proj.weight"]).float()
                x = (
                    x
                    * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.t["rms_norm_eps"])
                    * self.heads["mtp.0.main_norm.weight"].float()
                ).bfloat16()
                # Reference main_kv_proj merges each draft layer's Wkv, applying it to projected target features.
                for rank in rs:
                    for op in rank.plan.ops:
                        if op.name == "swa_kv_store":
                            qkv_op = next(o for o in rank.plan.ops if o.layer == op.layer and o.name == "q_a_kv_proj")
                            w = rank.weight(qkv_op)
                            # Fused Wq.A|Wkv.A's final head_dim rows are exactly main_kv_proj's layer slice.
                            wkv = (
                                w.rows(w.shape[0] - self.t["head_dim"], w.shape[0])
                                if isinstance(w, PackedWeight)
                                else w[-self.t["head_dim"] :]
                            )
                            kv = torch.nn.functional.linear(x, wkv).bfloat16()
                            qa = torch.zeros((1, self.t["q_lora_rank"]), dtype=torch.bfloat16)
                            rank._apply(op, {"q_a_kv": torch.cat([qa, kv], dim=-1)}, 0, position)
            rows = block(self.draft, [golden] + [self.t["dspark_noise_token_id"]] * (cap - 1), start)
            proposals, confidences = [], []
            previous = golden
            for row in rows:
                emb = self.heads[f"mtp.{self.last}.markov_head.embed.weight"][previous]
                logits = row["logits"] + torch.nn.functional.linear(
                    emb.float(), self.heads[f"mtp.{self.last}.markov_head.head.weight"].float()
                )
                # DFlash confidence uses the hidden BEFORE post_norm and the previous Markov embedding.
                features = torch.cat([row["hidden"][0], emb]).float()
                z = features @ self.heads[f"mtp.{self.last}.confidence_head.proj.weight"][0].float()
                confidences.append(float(torch.sigmoid(z)))
                previous = int(logits.argmax())
                proposals.append(previous)
        return proposals, confidences

    def request(
        self,
        prompt: list[int],
        out: int,
        mode: str,
        cap: int,
        curve: list[float] | None,
        forced_length: int | None = None,
        step_limit: int | None = None,
    ) -> tuple[dict, dict]:
        target = self.target
        target.free(0)
        target.observe(self.features)
        t0 = time.perf_counter()
        output = [int(target.prefill(0, prompt).argmax())]
        ttft = (time.perf_counter() - t0) * 1000
        steps, host_steps = [], []
        while len(output) < out and (step_limit is None or len(steps) < step_limit):
            start = len(prompt) + len(output) - 1
            before = target.collective_count + self.draft.collective_count
            t0 = time.perf_counter()
            draft, confidence = self.propose(output[-1], start, cap)
            selected = cap if mode == "spec_fixed" else selected_length(confidence, curve)
            if forced_length is not None:
                selected = forced_length
            length = min(selected, out - len(output) - 1)
            draft = draft[:length]
            # the verify: golden + draft as one (length + 1)-row pass
            target_ids = [int(row.argmax()) for row in target.verify(0, [output[-1], *draft], start)]
            accepted = next((i for i, (a, b) in enumerate(zip(draft, target_ids, strict=False)) if a != b), length)
            expert_ids = {
                str(layer): [target.observations[start + i]["expert_ids"][str(layer)] for i in range(length + 1)]
                for layer in range(self.t["num_hidden_layers"])
            }
            output.extend(target_ids[: accepted + 1])
            target.truncate(0, start + accepted + 1)
            duration = (time.perf_counter() - t0) * 1000
            count = target.collective_count + self.draft.collective_count - before
            step = dict(
                draft_ids=draft,
                target_ids=target_ids,
                confidences=confidence,
                accepted_tokens=accepted,
                duration_ms=None,
                duration_ms_note=DEVICE_TIME_NOTE,
                collectives=count,
                expert_ids=expert_ids,
            )
            if mode == "spec_confidence":
                step["measured_step_ms_by_L"] = curve
            steps.append(step)
            host_steps.append(duration)
        target.free(0)
        self.draft.free(0)
        return dict(output_ids=output, ttft_ms=None, steps=steps), dict(ttft_ms=ttft, duration_ms=host_steps)

    def base(self, prompt: list[int], out: int) -> list[int]:
        runtime = self.target
        runtime.free(0)
        runtime.observe(self.features)
        ids = [int(runtime.prefill(0, prompt).argmax())]
        while len(ids) < out:
            ids.append(int(runtime.decode([0], [ids[-1]], [len(prompt) + len(ids) - 1])[0].argmax()))
        runtime.free(0)
        return ids

    def close(self) -> None:
        self.target.close()
        self.draft.close()


ROWS_CHECKED = (2, 5, 6)


def rows_check(model: Path, worlds: list[int], seed: int) -> str:
    """The R-row pass against R single-row passes, bit for bit (docs/reports/dspark-multirow.md, slice B).

    For each R a runtime of the rows = R plan runs `verify` and one of the one-row plan runs R decodes, on the same
    seeded prompt and tokens, for at least 2R steps and until the committed positions pass the sliding window by R;
    step i keeps i % R + 1 rows, so every rejection position and the full accept occur, and later passes rewrite
    rejected positions. Compared: every row's logits, every committed
    position's stored KV record in every layer, the routed experts of every committed row and, on compressed layers,
    the compressor state, compressed rows and index K of every committed position. Raises on the first difference."""
    index = weights.open_checkpoint(model)
    vocab = index.config["text_config"]["vocab_size"]
    window = index.config["text_config"]["sliding_window"]
    checked = positions = compressed = 0
    for world in worlds:
        for r in ROWS_CHECKED:
            g = torch.Generator().manual_seed(seed * 1000 + world * 10 + r)
            prompt = torch.randint(0, vocab, (4,), generator=g).tolist()
            max_len = len(prompt) + (3 * r + window + 1) * r + 1
            runtimes = []
            for rows in (1, r):
                rt = bind(index, world, max_len, rows)
                load_checkpoint(model, rt.load_weight)
                rt.observe(range(index.config["text_config"]["num_hidden_layers"]))
                runtimes.append(rt)
            one, many = runtimes
            try:
                require(torch.equal(one.prefill(0, prompt), many.prefill(0, prompt)), "prefill logits differ")
                start, step = len(prompt), 0
                while step < 2 * r or start <= window + r:
                    tokens = torch.randint(0, vocab, (r,), generator=g).tolist()
                    single = torch.stack([one.decode([0], [t], [start + i])[0] for i, t in enumerate(tokens)])
                    batched = many.verify(0, tokens, start)
                    require(torch.equal(single, batched), f"world {world} R={r} step {step}: logits differ")
                    checked += r
                    keep = step % r + 1  # rows 0 .. keep - 1 committed, the rest rejected
                    one.truncate(0, start + keep)
                    many.truncate(0, start + keep)
                    start += keep
                    step += 1
                for a, b in zip(ranks(one), ranks(many), strict=True):
                    for layer, pool in a._pools.items():
                        for p in range(start):
                            pa, pb = a._pages[0][p // PAGE_SIZE], b._pages[0][p // PAGE_SIZE]
                            require(torch.equal(pool[pa, p % PAGE_SIZE], b._pools[layer][pb, p % PAGE_SIZE]),
                                    f"world {world} R={r}: layer {layer} KV at position {p} differs")
                    shape = a.shape()
                    for name in ("_c_state", "_c_rows", "_index_k"):
                        for (layer, slot), store in getattr(a, name).items():
                            ratio = 1 if name == "_c_state" else shape.compress_ratios[layer]
                            other = getattr(b, name)[layer, slot]
                            for c in range(start // ratio):
                                require(c in store and torch.equal(store[c], other[c]),
                                        f"world {world} R={r}: layer {layer} {name[1:]} at {c} differs")
                                compressed += 1
                require({p: o["expert_ids"] for p, o in one.observations.items() if p < start}
                        == {p: o["expert_ids"] for p, o in many.observations.items() if p < start},
                        f"world {world} R={r}: routed experts differ")
                positions += start
            finally:
                one.close()
                many.close()
    return (f"DSPARK-ROWS: PASS cpu, R-row pass equals R single-row passes bit for bit (logits, SWA KV, routed "
            f"experts, compressor state, compressed rows, index K) at R = {', '.join(map(str, ROWS_CHECKED))}, with "
            f"rejections at every position; layouts {', '.join(map(str, worlds))}; {checked} rows over {positions} "
            f"committed positions; {compressed} compressed-store entries")


def write_observations(path: Path, observation: dict) -> None:
    """The one writer of the steps.json contract (docs/reports/dspark-executor.md), for the CPU and the device path."""
    on_cpu = observation["runtime"] == "cpu"
    require(observation["engine"] == sc.ENGINE and observation["measured_on"] == ("cpu" if on_cpu else "device"),
            "observation does not name its engine and where it was measured")
    for layout in observation["layouts"]:
        require(all(m["mode"].startswith("spec_") and m["reps"] for m in layout["modes"]),
                f"layout {layout['world']} has a policy without reps")
        for mode in layout["modes"]:
            for rep in mode["reps"]:
                require((rep["ttft_ms"] is None) == on_cpu, "TTFT is null on CPU and measured on the device")
                require(all((step["duration_ms"] is None) == on_cpu for step in rep["steps"]),
                        "step durations are null on CPU and measured on the device")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(observation, sort_keys=True, indent=2, allow_nan=False) + "\n")


def device_missing() -> list[str]:
    """What the MPK runtime lacks for a DSpark step on SM90, read from the runtime source, not assumed."""
    missing = []
    hopper = (RUNTIME / "tasks/hopper/task_header.cuh").read_text()
    if "tasks/speculative_decoding/" not in hopper:
        missing.append("tasks/hopper/task_header.cuh includes no tasks/speculative_decoding/* (mtp_verify_strict, "
                       "mtp_accept_commit, mtp_prepare_verify are compiled for Blackwell only)")
    # The heads module (builders/dspark_heads.py) runs main_proj, main_norm and the Markov head on existing tasks; its
    # two glue kinds need patch 0009's tasks, registered in wire and included in the hopper header.
    from superinfer.mpk.adapters.mirage import wire

    heads = [kind for kind in ("dspark_features", "dspark_confidence")
             if wire.REGISTRARS.get(wire.GLUE_KERNELS.get(kind, "")) is None]
    if heads or "tasks/hopper/v41_dspark_hopper.cuh" not in hopper:
        missing.append(f"no MPK task for the DSpark heads' {', '.join(heads) or 'v41_dspark_hopper.cuh'}")
    if importlib.util.find_spec("superinfer.mpk.builders.dspark_step") is None:
        missing.append("no persistent-kernel graph that runs the 3 draft layers as one block, the heads and the "
                       "verify tasks, and logs a step")
    elif wire.REGISTRARS.get(wire.GLUE_KERNELS.get("dspark_golden", "")) is None:
        missing.append("the DSpark step module's golden-token gather (v41_dspark_golden_sm90) is not registered")
    # The step module (builders/dspark_step.py) takes these as inputs; the V4.1 decoder plan is batch 1 (the SM90
    # rmsnorm task asserts it), so nothing produces them yet.
    missing.append("no k + 1-row target verify pass (the step's dspark_target_ids and its three features) and no "
                   "k-row draft block pass through the 3 draft layers (each row's hidden and logits): the V4.1 "
                   "decoder plan is batch 1")
    return missing


def device(worlds: list[int]) -> int:
    """The device path: refuse before loading anything when it cannot run; never an invented number."""
    if not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
        print("DSPARK-EXEC: REFUSED no CUDA device")
        return 0
    problem = sc.device_problem(max(worlds), 0)
    missing = ([problem] if problem else []) + device_missing()
    if missing:
        print("DSPARK-EXEC: REFUSED " + "; ".join(missing) + "; nothing loaded, launched or written")
        return 0
    print("DSPARK-EXEC: REFUSED the device step loop is not written; nothing loaded, launched or written")
    return 0


HEAD_TENSORS = ("mtp.0.main_proj.weight", "mtp.0.main_norm.weight", "mtp.2.markov_head.embed.weight",
                "mtp.2.markov_head.head.weight", "mtp.2.confidence_head.proj.weight")
VERIFY_TASKS = ("mtp_prepare_verify", "mtp_verify_strict", "mtp_accept_commit")  # persistent_kernel.py *_layer


def device_plan(worlds: list[int], protocol: sc.Protocol) -> dict:
    """What the device path would launch per speculative step, from the release headers alone (no payload, no card).

    One step: one draft block pass over the k rows (golden + k-1 noise) through the 3 draft layers, the three heads
    per row, one target pass over the golden row and the k verified drafts (k + 1 rows), and the verify/commit tasks.
    Rows of one pass share each collective, so the count per step does not grow with k.
    """
    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes
    from superinfer.mpk.builders.tp_shard import rank_parameters, tp_shards

    index = weights.release_index()
    t = index.config["text_config"]
    last = t["num_nextn_predict_layers"] - 1
    dindex = draft_index(index, draft_aliases(index.tensors, last))
    dplan = build_v41_graph(dindex.config, seq_len=protocol.prompt, max_new=protocol.out)
    dmap = weights.map_parameters(dindex, dplan)
    require(not dmap.unmapped_ops, f"draft plan ops without release tensors: {dmap.unmapped_ops[:3]}")
    heads = {name: [index.tensors[name].dtype, list(index.tensors[name].shape)] for name in HEAD_TENSORS}
    layouts = []
    tplan = build_v41_graph(index.config, seq_len=protocol.prompt, max_new=protocol.out, drop_engram_layers=sc.DROP_ENGRAM)
    for world in worlds:
        cut = sc.release_cut(world, protocol) if world > 1 else None
        target_ops = len(cut["shards"][0].plan.ops) if cut else len(tplan.ops)
        target_coll = cut["collectives"][0] if cut else 0
        if world > 1:
            shard = tp_shards(dplan, world, config=dindex.config)[0]
            draft_ops, draft_coll = len(shard.plan.ops), len(shard.allreduces)
            draft_bytes = device_weight_bytes(shard.plan, rank_parameters(dmap, dplan, shard))
        else:
            draft_ops, draft_coll, draft_bytes = len(dplan.ops), 0, device_weight_bytes(dplan, dmap)
        steps = {}
        for mode, k in POLICIES:
            steps[f"{mode}:{k}"] = dict(
                draft_rows=k, draft_tasks_per_rank=draft_ops, head_rows=k, target_rows=k + 1,
                target_tasks_per_rank=target_ops, verify_tasks=len(VERIFY_TASKS),
                collectives=draft_coll + target_coll)
        layouts.append(dict(world=world, draft_collectives=draft_coll, target_collectives=target_coll,
                            draft_weight_bytes_per_card=draft_bytes, steps=steps))
    return dict(engine=sc.ENGINE, runtime="mirage", measured_on="plan", weights=dplan.weights,
                protocol=asdict(protocol), block_size=t["dspark_block_size"], heads=heads,
                verify_tasks=list(VERIFY_TASKS), layouts=layouts, missing_on_sm90=device_missing())


def checkpoint_hash(index: weights.CheckpointIndex) -> str:
    h = hashlib.sha256()
    h.update((index.root / "config.json").read_bytes())
    for shard in index.shards:
        with (index.root / shard).open("rb") as stream:
            while data := stream.read(1 << 20):
                h.update(data)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path)
    source.add_argument("--synthetic", type=Path, help="create/reuse a small real tensor checkpoint, including DSpark heads")
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--device", action="store_true", help="the MPK device path; refuses without a usable CUDA device")
    parser.add_argument("--dry-run", action="store_true", help="with --device: print the device plan per step (CPU, release headers)")
    parser.add_argument("--plan", type=Path, help="with --device --dry-run: write the plan JSON here, for bench-dspark.sh --dry-run --plan")
    parser.add_argument("--host-timings", type=Path, help="optional nondeterministic CPU timings, separate from deterministic observations")
    parser.add_argument("--curve", type=Path, help="persistent measured CPU scheduling curve; default: MODEL/dspark-curve-<pairing-hash>.json")
    parser.add_argument("--layout", type=int, choices=(1, 8), action="append")
    parser.add_argument("--policy", choices=("all", "fixed", "confidence"), default="all")
    parser.add_argument("--k", type=int, choices=(1, 2, 4, 8), help="select a fixed cap, or 8 for the confidence policy (default: sweep)")
    parser.add_argument("--prompt-ids", help="JSON list; overrides the seeded prompt at the requested --prompt length")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rows-check", action="store_true",
                        help="R-row pass vs R single-row passes, bit for bit, at R = 2, 5, 6 (DSPARK-ROWS)")
    cpu_protocol = dict(prompt=4, out=11, warmup=0, reps=1)  # the device plan defaults to single_card.PROTOCOL
    for flag in cpu_protocol:
        parser.add_argument("--" + flag, type=int)
    try:
        args = parser.parse_args(argv)
        if args.device and args.dry_run:
            protocol = replace(sc.PROTOCOL, **{f: getattr(args, f) for f in cpu_protocol if getattr(args, f) is not None})
            plan = device_plan(args.layout or [1, 8], protocol)
            if args.plan:
                args.plan.parent.mkdir(parents=True, exist_ok=True)
                args.plan.write_text(json.dumps(plan, sort_keys=True, indent=2) + "\n")
            per = "; ".join(f"{row['world']} card{'s' if row['world'] > 1 else ''}: draft {row['steps']['spec_fixed:1']['draft_tasks_per_rank']} "
                            f"+ target {row['steps']['spec_fixed:1']['target_tasks_per_rank']} tasks/rank + "
                            f"{len(VERIFY_TASKS)} verify/commit, {row['draft_collectives']} + {row['target_collectives']} "
                            f"= {row['steps']['spec_fixed:1']['collectives']} collectives/step at every k" for row in plan["layouts"])
            print(f"DSPARK-PLAN: PASS device plan from release headers, k=1,2,4,8 and cap 8, block size {plan['block_size']}: "
                  f"{per}; timings UNMEASURED; SM90 missing {len(plan['missing_on_sm90'])}: {'; '.join(plan['missing_on_sm90'])}")
            return 0
        if args.device:
            return device(args.layout or [1, 8])
        if args.rows_check:
            require((args.model or args.synthetic) is not None, "--rows-check needs --model or --synthetic")
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            model = args.model or args.synthetic
            if args.synthetic and not (model / "config.json").exists():
                write_fixture(model, args.seed, compressed=True)
            try:
                print(rows_check(model, args.layout or [1, 8], args.seed))
            except Exception as exc:
                print("DSPARK-ROWS: FAIL " + " ".join(str(exc).split()))
                return 1
            return 0
        require(args.observations is not None and (args.model or args.synthetic) is not None,
                "the CPU path needs --model or --synthetic, and --observations")
        for flag, default in cpu_protocol.items():
            setattr(args, flag, default if getattr(args, flag) is None else getattr(args, flag))
        require(args.prompt > 0 and args.out > 1 and args.warmup >= 0 and args.reps > 0, "invalid request protocol")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        model = args.model or args.synthetic
        if args.synthetic and not (model / "config.json").exists():
            write_fixture(model, args.seed)
        index = weights.open_checkpoint(model)
        fingerprint = checkpoint_hash(index)
        t = index.config["text_config"]
        protocol = replace(
            sc.PROTOCOL,
            prompt=args.prompt,
            out=args.out,
            warmup=args.warmup,
            reps=args.reps,
            first_ids=min(sc.PROTOCOL.first_ids, args.out),
        )
        prompt = json.loads(args.prompt_ids) if args.prompt_ids else sc.prompt_ids(t["vocab_size"], args.prompt, args.seed)
        require(
            isinstance(prompt, list) and len(prompt) == args.prompt and all(type(i) is int and 0 <= i < t["vocab_size"] for i in prompt),
            "invalid prompt ids",
        )
        worlds = args.layout or [1, 8]
        require(len(set(worlds)) == len(worlds), "duplicate layout requested")
        policies = [(m, k) for m, k in POLICIES if (args.policy == "all" or m == "spec_" + args.policy) and (args.k is None or k == args.k)]
        require(bool(policies), "requested policy/cap is not in the DSpark sweep")
        profile_key = hashlib.sha256(json.dumps([fingerprint, prompt], sort_keys=True).encode()).hexdigest()
        curve_path = args.curve or model / f"dspark-curve-{profile_key[:16]}.json"
        needs_curve = any(mode == "spec_confidence" for mode, _ in policies)
        profiles = json.loads(curve_path.read_text()) if needs_curve and curve_path.exists() else {}
        if profiles:
            require(
                profiles["pairing_key"] == profile_key and profiles["measured_on"] == "cpu",
                "scheduling curve checkpoint/prompt pairing differs",
            )
        else:
            profiles = dict(pairing_key=profile_key, measured_on="cpu", curves={})
        layouts, timings = [], []
        # The graph's W4A8 policy also permits plain BF16 operands. Identify the
        # checkpoint storage, rather than labeling a BF16-only fixture W4A8.
        weight_format = "w4a8" if any(info.dtype in ("I8", "F8_E4M3") for info in index.tensors.values()) else "bf16"
        for world in worlds:
            ex = Executor(model, world, args.prompt + args.out + 8)
            try:
                base = ex.base(prompt, args.out)
                modes, host_modes = [], []
                for mode, cap in policies:
                    curve = None
                    key = f"{world}:{cap}"
                    if mode == "spec_confidence":
                        if key not in profiles["curves"]:
                            measured = []
                            # Each denominator measures the whole executed iteration, including capped draft work.
                            for length in range(cap + 1):
                                _, host = ex.request(prompt, cap + 2, "spec_fixed", cap, None, forced_length=length, step_limit=1)
                                measured.append(host["duration_ms"][0])
                            profiles["curves"][key] = measured
                            curve_path.parent.mkdir(parents=True, exist_ok=True)
                            curve_path.write_text(json.dumps(profiles, indent=2) + "\n")
                        curve = profiles["curves"][key]
                        require(
                            len(curve) == cap + 1 and all(type(v) in (int, float) and np.isfinite(v) and v > 0 for v in curve),
                            "scheduling curve needs positive finite durations for every length",
                        )
                    for _ in range(args.warmup):
                        ex.request(prompt, args.out, mode, cap, curve)
                    reps, host_reps = [], []
                    for _ in range(args.reps):
                        rep, host = ex.request(prompt, args.out, mode, cap, curve)
                        require(rep["output_ids"] == base, "strict verification differs from paired greedy base")
                        rep["base_ids"] = base
                        reps.append(rep)
                        host_reps.append(host)
                    modes.append(dict(mode=mode, draft_tokens=cap, reps=reps))
                    host_modes.append(dict(mode=mode, draft_tokens=cap, reps=host_reps))
                layouts.append(dict(world=world, modes=modes))
                timings.append(dict(world=world, modes=host_modes))
            finally:
                ex.close()
        observation = dict(
            engine="mpk",
            runtime="cpu",
            dtype="bf16",
            weights=weight_format,
            measured_on="cpu",
            protocol=asdict(protocol),
            layouts=layouts,
            prompt_ids=prompt,
            checkpoint_sha256=fingerprint,
            config=t,
            measurement_scope=index.config.get("fixture", "CPU supported decoder ops"),
            duration_ms_note=DEVICE_TIME_NOTE,
            collective_count_source="executed CPU row reductions, target and draft; excludes calibration/warmup/prefill",
            scheduling_curve=(
                {
                    **profiles,
                    "curves": {f"{w}:{k}": profiles["curves"][f"{w}:{k}"] for w in worlds for m, k in policies if m == "spec_confidence"},
                }
                if any(m == "spec_confidence" for m, _ in policies)
                else None
            ),
        )
        write_observations(args.observations, observation)
        if args.host_timings:
            args.host_timings.parent.mkdir(parents=True, exist_ok=True)
            args.host_timings.write_text(json.dumps(dict(measured_on="cpu", layouts=timings), indent=2) + "\n")
        print(f"DSPARK-EXECUTOR: PASS cpu, {len(worlds)} layouts, {len(policies)} policies; observations {args.observations}")
        return 0
    except Exception as exc:
        print("DSPARK-EXECUTOR: FAIL " + " ".join(str(exc).split()))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
