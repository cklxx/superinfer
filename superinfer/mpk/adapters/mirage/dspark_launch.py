"""The DSpark step graph on the node: k drafts verified and proposed inside one persistent kernel per rank, world 4.

    python -m superinfer.mpk.adapters.mirage.dspark_launch --rank-cache DIR --release REL [--prompts prompts.json]
    python -m superinfer.mpk.adapters.mirage.dspark_launch --dry-run [--compile]      # CPU, release headers

Each of `world` MPI ranks builds the step graph (builders/dspark_graph.py: target over k + 1 rows, or
MPK_PREFILL_ROWS, front, draft, back) cut for its rank (wire.step_graph_register's cut: tp_shard for target, draft
and back, the front replicated), loads its weights -- the main stack from its rank-cache directory
(bench_eight_w4a8.py fetch: rank-<r>, a no-copy manifest already cut, or sparse shards it cuts), the mtp.* tensors
(the draft layers and heads, which the rank cache leaves out) from the release snapshot, cut here -- compiles one
kernel (wire.wire_step_graph) and runs each prompt in one launch: the prefill, then greedy decode by verify + accept
+ draft until the request's extent.

Per prompt, from the launch: the committed ids, eagle3_commit's accept histogram (dspark_step.ACCEPT_HIST: bin a
counts the passes that committed a tokens, prefill passes included) and the step timeline (wire._StepPoller).
- decode passes: the histogram's passes less the prefill's, ceil(prompt / rows) for prefill chunks of `rows`, k + 1
  or MPK_PREFILL_ROWS (a prefill pass commits its rows, counted in bin min(rows, k + 1)); `decode_hist` is the
  histogram without them, the same whatever the chunk width
- tau: tokens decoded per decode pass, (ids - prompt) / decode passes, the accepted drafts + 1
- ITL: decode wall time per decoded token, from the first step past the prompt to the launch's end
The ranks must commit the same ids. --base runs the same prompts through MPK's own non-speculative decoder (the target
plan at one row a pass, no draft: the bench's kernel) and writes its ids; --baseline (that run's result.json) then
holds the step graph to them: strict verify commits the target's own argmax, so every decoded id must equal the
non-speculative run's, and the verdict fails on the first difference. That is the accept/rollback's correctness
proof. With --reference (the accept run's accept.json, node_reference.py), each prompt
also reports how many of its decoded ids match the reference's greedy ids before the first difference (a near tie
can split W4A8 from the reference: the prefix is the evidence, not the full match).
The last line is `DSPARK-STEP: PASS|FAIL ...`, or `DSPARK-STEP: DRY-RUN PASS|FAIL ...`.

--target-top2 (default off): save target_top2 per decoded position in each result.json run, with absolute position,
zero-based decoded_index, committed token, two global ids/values (bf16 logits, descending value, lowest id on ties),
and their margin. This diagnostic disables target-head argmax fusion; it is not an identity or throughput claim for
that fused path. Each rank holds a full local-vocab bf16 trace, capped at 512 MiB before registration/launch, then
reduces it in 64-position chunks and gathers only its top-two candidates. Later verifies overwrite rejected suffixes;
committed positions are never revisited. Compare histories only through the first divergent token. Missing/nonfinite
logits or a captured winner different from the committed id FAIL. The diagnostic metadata labels timing overhead.
CPU --metrics-json --target-top2 takes target_trace={vocab_size, shards:[{vocab:[lo,hi], positions:[{position,ids,values}]}]}
and uses the same final rank merge/alignment checks; it does not prove GPU capture. --dry-run supports step capture
compilation, not base capture; the latter is available in live --base launches and CPU metrics replay.

--dry-run (no GPU, no MPI): every rank's cut and parameter map against the release headers, the tensors it would
read from the rank cache and from the release, each at the dtype and shape its slot takes (the load's own routing,
every slot filled), its device weight bytes, and its registration (step_graph_register);
--compile also compiles each rank's kernel for sm_90 (minutes and ~10 GB of host memory each, one at a time).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

K = 5
WORLD = 4
OUT = 256


def _cut(cfg: dict, *, k: int, seq_len: int, max_new: int, world: int, rank: int, index: Any,
         base: bool = False) -> list[tuple]:
    """(name, plan, parameter map, shard or None) per step-graph part for rank `rank`, as step_graph_register cuts;
    `base`: the one part of MPK's non-speculative decoder, the target plan at one row."""
    from superinfer.mpk.adapters.mirage import single_card as sc
    from superinfer.mpk.builders import dspark_draft, dspark_graph
    from superinfer.mpk.builders import weights as plan_weights
    from superinfer.mpk.builders.tp_shard import rank_parameters, tp_shard

    text = cfg.get("text_config", cfg)
    tasks = sc._argmax_tasks(text["vocab_size"], "mirage", world)
    if base:
        from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

        named = [("target", build_v41_graph(cfg, seq_len=seq_len, max_new=max_new, argmax_tasks=tasks,
                                            drop_engram_layers=True))]
    else:
        named = list(
            dspark_graph.build_dspark_graph(
                cfg,
                k=k,
                seq_len=seq_len,
                max_new=max_new,
                drop_engram_layers=True,
                argmax_tasks=tasks,
                prefill_rows=dspark_graph.prefill_rows(),
            ).parts
        )
    parts = []
    for name, whole in named:
        pmap = plan_weights.map_parameters(dspark_draft.offset_index(index) if name == "draft" else index, whole)
        shard = None
        if world > 1 and name != "front":
            shard = tp_shard(whole, rank, world, config=dspark_draft.draft_config(cfg) if name == "draft" else cfg)
            pmap = rank_parameters(pmap, whole, shard)
        parts.append((name, whole if shard is None else shard.plan, pmap, shard))
    return parts


def _sources(cfg: dict, parts: list[tuple]) -> tuple[set[str], set[str]]:
    """The checkpoint tensors the rank reads: (from its rank cache, from the release). The draft's final norm is
    mapped as norm.weight (dspark_draft.offset_index) but read as the release's mtp.<last>.norm.weight."""
    names: set[str] = set()
    for name, _, pmap, _ in parts:
        mapped = set(pmap.entries) | set(pmap.scale_of)
        names |= {_draft_norm(cfg) if name == "draft" and n == "norm.weight" else n for n in mapped}
    return {n for n in names if not n.startswith("mtp.")}, {n for n in names if n.startswith("mtp.")}


def _draft_norm(cfg: dict) -> str:
    text = cfg.get("text_config", cfg)
    return f"mtp.{text['num_nextn_predict_layers'] - 1}.norm.weight"


def _routes(cfg: dict, parts: list[tuple], name: str) -> list[tuple[int, str, Any]]:
    """Where checkpoint tensor `name` goes: (part position, its name in the part's map, the cut to apply or None),
    and the cut: the rank's slice (tp_shard.rank_slice) at the part's expert count. A main-stack tensor arrives cut by
    the rank cache's rule (the main stack's, which a cut part shares for embed and head); an mtp.* tensor whole from
    the release, so a cut part cuts it at its own experts (the draft's 128) and the replicated front keeps it whole."""
    text = cfg.get("text_config", cfg)
    out = []
    for i, (part, _, pmap, shard) in enumerate(parts):
        target = name
        if part == "draft" and name == "norm.weight":
            continue  # the main stack's final norm; the draft's is mtp.<last>.norm, mapped as norm.weight
        if part == "draft" and name == _draft_norm(cfg):
            target = "norm.weight"
        if target not in pmap.entries and target not in pmap.scale_of:
            continue
        experts = text["dspark_n_routed_experts"] if part == "draft" else text["n_routed_experts"]
        cut = None
        if name.startswith("mtp.") and shard is not None:
            cut = (shard.rank, shard.world, experts)
        elif not name.startswith("mtp."):
            cut = "cache"
        out.append((i, target, cut))
    return out


def _prompts(args: argparse.Namespace, vocab: int) -> list[dict]:
    """[{name, ids}]: --prompts (the accept run's prompts.json), else W4A8_PROMPT_IDS, else one seeded prompt; each must
    end in the release's generation prefix <｜Assistant｜><think> (single_card.GENERATION)."""
    from superinfer.mpk.adapters.mirage import single_card as sc

    if args.prompts:
        out = [{"name": p["name"], "ids": [int(t) for t in p["ids"]]} for p in json.loads(args.prompts.read_text())]
    elif os.environ.get("W4A8_PROMPT_IDS"):
        out = [{"name": "W4A8_PROMPT_IDS", "ids": [int(t) for t in json.loads(os.environ["W4A8_PROMPT_IDS"])]}]
    else:
        out = [{"name": "seeded", "ids": sc.prompt_ids(vocab, args.prompt)}]
    bad = [f"{p['name']} ends {p['ids'][-2:]}" for p in out if not sc.ends_in_generation(vocab, p["ids"])]
    if bad:
        raise ValueError(f"prompts without the generation prefix <｜Assistant｜><think> {list(sc.GENERATION)}: "
                         f"{', '.join(bad)}")
    return out


def metrics(ids: list[int], prompt: int, hist: list[int], timeline: list[tuple[float, int]], k: int, rows: int | None = None) -> dict:
    """One launch's numbers (module docstring). `hist` is eagle3_commit's histogram, bins 0 .. k + 1; `rows` the
    prefill chunk's width [k + 1]."""
    rows = rows or k + 1
    passes = sum(hist[1 : k + 2])
    prefill = -(-prompt // rows)
    decode_hist = list(hist[: k + 2])
    if prefill:  # the full chunks, then the last one's rows
        decode_hist[min(rows, k + 1)] -= prefill - 1
        decode_hist[min(prompt - (prefill - 1) * rows, k + 1)] -= 1
    decoded = len(ids) - prompt
    decode_passes = passes - prefill
    t0 = timeline[0][0] if timeline else None
    first = next(((t, s) for t, s in timeline if s >= prompt), None)
    last = timeline[-1] if timeline else None
    itl = ttft = None
    if first is not None and last is not None and last[1] > first[1]:
        itl = 1e3 * (last[0] - first[0]) / (last[1] - first[1])
        ttft = 1e3 * (first[0] - t0)
    return {
        "prompt": prompt,
        "decoded": decoded,
        "passes": passes,
        "prefill_passes": prefill,
        "decode_passes": decode_passes,
        "tau": decoded / decode_passes if decode_passes > 0 else None,
        "itl_ms": itl,
        "ttft_ms": ttft,
        "hist": hist[: k + 2],
        "prefill_rows": rows,
        "decode_hist": decode_hist,
    }


def target_top2(ids: list[int], prompt: int, trace: dict) -> list[dict]:
    """Merge rank-local top-two candidates; ties use the target argmax's lowest global id."""
    shards = sorted(trace["shards"], key=lambda s: s["vocab"][0])
    end = 0
    for shard in shards:
        lo, hi = shard["vocab"]
        if lo != end or hi - lo < 2 or len(shard["positions"]) != len(ids) - prompt:
            raise ValueError("target top2 trace has missing/overlapping vocab or positions")
        end = hi
    if end != trace["vocab_size"] or not shards:
        raise ValueError("target top2 trace does not cover the vocabulary")
    out = []
    for index, token in enumerate(ids[prompt:]):
        position = prompt + index
        candidates = []
        for shard in shards:
            row = shard["positions"][index]
            tokens, values = row["ids"], row["values"]
            lo, hi = shard["vocab"]
            if (
                row["position"] != position
                or len(tokens) != 2
                or len(values) != 2
                or len(set(tokens)) != 2
                or any(type(t) is not int or not lo <= t < hi for t in tokens)
                or any(not math.isfinite(v) for v in values)
            ):
                raise ValueError(f"target top2 invalid candidates at position {position}")
            pair = list(zip(tokens, values, strict=True))
            if pair != sorted(pair, key=lambda p: (-p[1], p[0])):
                raise ValueError(f"target top2 unordered candidates at position {position}")
            candidates.extend(pair)
        best = sorted(candidates, key=lambda p: (-p[1], p[0]))[:2]
        if token != best[0][0]:
            raise ValueError(f"target top2 winner {best[0][0]} != committed id {token} at position {position}")
        out.append(
            {
                "position": position,
                "decoded_index": index,
                "token": token,
                "ids": [p[0] for p in best],
                "values": [p[1] for p in best],
                "margin": best[0][1] - best[1][1],
            }
        )
    return out


def _local_target_top2(meta: dict, prompt: int, end: int, lo: int) -> dict:
    """GPU-ONLY. Reduce the final trace, after rejected suffixes have been overwritten by later verifies."""
    import torch

    trace = meta["target_logits_trace"]
    positions = []
    for start in range(prompt, end, 64):
        logits = trace[start : min(start + 64, end)].float()
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("target top2 trace contains unwritten or non-finite logits")
        values, indices = [], []
        for _ in range(2):
            # torch.max returns the first index on a tie; topk does not promise that.
            value, index = logits.max(dim=1)
            values.append(value.cpu().tolist())
            indices.append((index + lo).cpu().tolist())
            logits.scatter_(1, index[:, None], float("-inf"))
        positions.extend(
            {"position": start + i, "ids": [indices[0][i], indices[1][i]], "values": [values[0][i], values[1][i]]}
            for i in range(logits.shape[0])
        )
    return {"vocab": [lo, lo + trace.shape[1]], "positions": positions}


def launch_metrics(
    ids: list[int],
    prompt: int,
    hist: list[int],
    timeline: list[tuple[float, int]],
    k: int,
    *,
    base: bool = False,
    rows: int | None = None,
    target_trace: dict | None = None,
) -> dict:
    """Account for a completed launch; the base decoder prefills and commits one row per pass."""
    if base:
        hist = [0, len(ids)]  # prompt one-row passes plus one pass per decoded id
        rows = 1
    result = metrics(ids, prompt, hist, timeline, k, rows)
    if target_trace is not None:
        result["target_top2"] = target_top2(ids, prompt, target_trace)
    return result


def failure_detail(exc: BaseException) -> str:
    """Keep the original exception and its innermost source location on the node's FAIL line."""
    frames = traceback.extract_tb(exc.__traceback__)
    where = f" at {frames[-1].filename}:{frames[-1].lineno}" if frames else ""
    return f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}{where}"


def _match(decoded: list[int], greedy: list[int]) -> int:
    n = 0
    while n < min(len(decoded), len(greedy)) and decoded[n] == greedy[n]:
        n += 1
    return n


# -- the rank (an MPI process) ---------------------------------------------------------------------------------------

def rank_main(args: argparse.Namespace) -> int:
    """GPU-ONLY, UNTESTED on a device. One rank: cut, load, compile, launch every prompt; rank 0 writes the result."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, world = comm.Get_rank(), comm.Get_size()
    log = Path(args.logs) / f"rank-{rank}.stdout"
    with log.open("a", buffering=1) as out:
        os.dup2(out.fileno(), 1)
        os.dup2(out.fileno(), 2)
        try:
            result = _rank(args, rank, world, comm)
        except Exception as exc:  # every rank stops when one fails
            print(f"DSPARK-STEP: FAIL rank {rank} {failure_detail(exc)}", flush=True)
            comm.Abort(1)
            return 1
        if rank == 0:
            (Path(args.logs) / "result.json").write_text(json.dumps(result))
        comm.Barrier()
        return 0


def _rank(args: argparse.Namespace, rank: int, world: int, comm: Any) -> dict | None:
    import torch

    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.adapters.mirage.bind import HBM_FRACTION, device_weight_bytes
    from superinfer.mpk.builders import dspark_draft, dspark_graph, dspark_step
    from superinfer.mpk.builders import weights as plan_weights
    from superinfer.mpk.builders.tp_shard import rank_tensor

    def say(message: str) -> None:
        print(f"rank {rank}: {message}", flush=True)

    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"
    cfg = json.loads((args.release / "config.json").read_text())
    text = cfg.get("text_config", cfg)
    prompts = _prompts(args, text["vocab_size"])
    seq_len = max(len(p["ids"]) for p in prompts)
    index = plan_weights.release_index(cfg)
    parts = _cut(cfg, k=args.k, seq_len=seq_len, max_new=args.out, world=world, rank=rank, index=index,
                 base=args.base)
    held = sum(device_weight_bytes(plan, pmap) for _, plan, pmap, _ in parts)
    total = torch.cuda.get_device_properties(rank).total_memory
    say(f"step graph k={args.k}: " + ", ".join(f"{n} {len(p.ops)} ops" for n, p, _, _ in parts)
        + f"; weights {held / 1e9:.2f} GB of {total / 1e9:.2f} GB")
    if held > HBM_FRACTION * total:
        raise RuntimeError(f"the step graph's weights {held / 1e9:.2f} GB exceed {HBM_FRACTION} x {total / 1e9:.2f} GB")
    loaders = [plan_weights.FusedLoader(pmap, device) for _, _, pmap, _ in parts]

    def feed(name: str, dtype: str, shape: tuple[int, ...], data: memoryview, sliced: bool) -> None:
        name = name.removeprefix("model.")
        for i, target, cut in _routes(cfg, parts, name):
            piece, piece_shape = data, shape
            if cut == "cache" and not sliced:  # sparse shards at the uncut shape: the rank cache's cut, here
                cut = (rank, world, text["n_routed_experts"])
            if cut not in (None, "cache"):
                tensor = rank_tensor(name, dtype, shape, data, *cut)
                if tensor is None:
                    raise RuntimeError(f"{parts[i][0]}: mapped tensor {name} has no slice on rank {rank}")
                piece, piece_shape = memoryview(tensor.view(torch.uint8).numpy()), tuple(tensor.shape)
            if not loaders[i].load(target, dtype, piece_shape, piece):
                raise RuntimeError(f"{parts[i][0]}: no slot takes {target}")

    cache, main_names, mtp_names = args.rank_cache / f"rank-{rank}", *_sources(cfg, parts)
    sliced = (cache / "manifest.json").is_file()
    t = time.perf_counter()
    report = load_checkpoint(cache, lambda n, d, s, b: feed(n, d, s, b, sliced),
                             wanted=lambda n: n.removeprefix("model.") in main_names)
    say(f"rank cache {cache}: {report.tensors} tensors ({'cut' if sliced else 'cut here'}) in "
        f"{time.perf_counter() - t:.1f} s")
    t = time.perf_counter()
    report = load_checkpoint(args.release, lambda n, d, s, b: feed(n, d, s, b, False),
                             wanted=lambda n: n in mtp_names)
    say(f"release {args.release}: {report.tensors} mtp.* tensors in {time.perf_counter() - t:.1f} s")
    fused = []
    for (_, plan, pmap, shard), loader in zip(parts, loaders, strict=True):
        fused.append((plan, wire.fuse_loaded(plan, pmap, loader.buffers, loader.written), shard))
    t = time.perf_counter()
    kernel = wire.wire_step_graph(
        fused,
        k=None if args.base else args.k,
        device=device,
        max_seq_length=seq_len + args.out,
        capture_target_top2=args.target_top2,
        capture_accept_window=args.accept_window,
    )
    say(f"compiled in {time.perf_counter() - t:.1f} s, {kernel.output_dir}")
    meta = kernel.meta
    runs = []
    for prompt in prompts:
        if not args.base:
            meta[dspark_draft.BLOCK_TOKENS].fill_(int(text["dspark_noise_token_id"]))  # slot 0 the scatter writes
            meta[dspark_step.PREV_DRAFTS].zero_()
            meta[dspark_step.ACCEPT_HIST].zero_()
        comm.Barrier()
        timeline: list[tuple[float, int]] = []
        ids = kernel.generate(prompt["ids"], timeline)
        hist = [] if args.base else [int(v) for v in meta[dspark_step.ACCEPT_HIST].reshape(-1).tolist()]
        target_trace = None
        if args.target_top2:
            shard = parts[0][3]
            local_trace = _local_target_top2(meta, len(prompt["ids"]), len(ids), shard.vocab[0] if shard else 0)
            traces = comm.gather(local_trace, root=0)
            if rank == 0:
                target_trace = {"vocab_size": text["vocab_size"], "shards": traces}
        row = {
            "name": prompt["name"],
            **launch_metrics(
                ids,
                len(prompt["ids"]),
                hist,
                timeline,
                args.k,
                base=args.base,
                rows=max(args.k + 1, dspark_graph.prefill_rows() or 0),
                target_trace=target_trace,
            ),
            "ids": ids[len(prompt["ids"]) :],
        }
        if args.accept_window:
            from superinfer.mpk.adapters.mirage.accept_window import acceptance_window

            trace = [int(v) for v in meta["accept_window"].tolist()]
            traces = comm.allgather(trace)
            if any(t != traces[0] for t in traces):
                raise ValueError("acceptance-window records disagree across ranks")
            row["accept_window"] = acceptance_window(trace, row["decoded"], args.k)
        say(
            f"{prompt['name']}: "
            + ", ".join(f"{key} {value}" for key, value in row.items() if key not in {"ids", "target_top2", "accept_window"})
        )
        runs.append(row)
    gathered = comm.gather([r["ids"] for r in runs], root=0)
    if rank != 0:
        return None
    result = {
        "world": world,
        "k": args.k,
        "base": args.base,
        "runs": runs,
        "ranks_agree": all(g == gathered[0] for g in gathered),
        "weights_gb": held / 1e9,
        "output_dir": kernel.output_dir,
    }
    if args.target_top2:
        result["target_top2_diagnostic"] = {
            "head": "unfused",
            "logits_dtype": "bf16",
            "trace_cap_bytes_per_rank": 512 * 1024**2,
            "history": "committed prefix; compare runs only through their first divergent token",
            "timing": "diagnostic capture overhead included; not a throughput measurement",
        }
    return result


# -- the launcher (no MPI) -------------------------------------------------------------------------------------------

def verdict(result: dict, reference: dict | None, baseline: dict | None = None) -> tuple[bool, str]:
    """The DSPARK-STEP line for rank 0's result (`rank_main`), and whether it passes. `baseline`: the --base run's
    result, whose ids every decoded id must equal."""
    runs, k = result["runs"], result["k"]
    greedy = {p["name"]: p["greedy"] for p in (reference or {}).get("prompts", [])}
    why = []
    if not result["ranks_agree"]:
        why.append("the ranks committed different ids")
    base = ""
    if baseline is not None:
        want = {r["name"]: r["ids"] for r in baseline["runs"]}
        pairs = [(r["name"], _match(r["ids"], want[r["name"]]), min(len(r["ids"]), len(want[r["name"]])))
                 for r in runs if r["name"] in want]
        split = [f"{name} at decoded id {m}" for name, m, n in pairs if m < n]
        if len(pairs) < len(runs) or split:
            why.append("ids differ from the non-speculative run: " + (", ".join(split) or "a prompt it lacks"))
        base = f"; equal to non-speculative MPK {sum(m for _, m, _ in pairs)}/{sum(n for _, _, n in pairs)} ids"
    decoded = sum(r["decoded"] for r in runs)
    passes = sum(r["decode_passes"] for r in runs)
    timed = [r for r in runs if r["itl_ms"] is not None]
    if passes <= 0 or decoded <= 0:
        why.append(f"{decoded} ids decoded in {passes} decode passes")
    tau = decoded / passes if passes > 0 else float("nan")
    if passes > 0 and not 1 <= tau <= k + 1:
        why.append(f"tau {tau:.3f} outside [1, {k + 1}]: the histogram or the prefill count is off")
    if not timed:
        why.append("no launch has a decode timeline")
    itl = sum(r["itl_ms"] * r["decoded"] for r in timed) / sum(r["decoded"] for r in timed) if timed else float("nan")
    per = ", ".join(f"{r['name']} {r['tau']:.2f}" if r["tau"] else f"{r['name']} n/a" for r in runs)
    match = ""
    if greedy:
        pairs = [(_match(r["ids"], greedy[r["name"]]), min(len(r["ids"]), len(greedy[r["name"]])))
                 for r in runs if r["name"] in greedy]
        match = f"; reference greedy prefix {sum(m for m, _ in pairs)}/{sum(n for _, n in pairs)} ids"
    line = (f"tau={tau:.3f} itl={itl:.3f}ms tok/s={1e3 / itl if itl == itl and itl > 0 else float('nan'):.1f} "
            f"k={k} world={result['world']} decoded={decoded} decode_passes={passes} prompts={len(runs)} "
            f"[{per}]{base}{match}; weights {result['weights_gb']:.1f} GB/rank")
    return not why, (f"PASS {line}" if not why else f"FAIL {'; '.join(why)}; {line}")


def dry_run(args: argparse.Namespace) -> int:
    """CPU only: every rank's cut, sources, bytes and registration (module docstring)."""
    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes
    from superinfer.mpk.builders import weights as plan_weights
    from superinfer.mpk.builders.tp_shard import rank_slice
    from superinfer.mpk.builders.weights import fused_layout

    config = args.config or Path(__file__).resolve().parents[4] / "tests/server/models/checkpoints/deepseek_v4_1/config.json"
    cfg = json.loads(config.read_text())
    index = plan_weights.release_index(cfg)
    prompt = list(range(args.prompt))
    problems = []
    for rank in range(args.world):
        parts = _cut(cfg, k=args.k, seq_len=args.prompt, max_new=args.out, world=args.world, rank=rank, index=index)
        main_names, mtp_names = _sources(cfg, parts)
        missing = sorted(n for n in main_names | mtp_names if n not in index.tensors)
        slots = [fused_layout(pmap)[0] for _, _, pmap, _ in parts]
        filled: dict[int, set[str]] = {i: set() for i in range(len(parts))}
        n_main = cfg.get("text_config", cfg)["n_routed_experts"]
        for name in sorted((main_names | mtp_names) - set(missing)):
            info = index.tensors[name]
            for i, target, cut in _routes(cfg, parts, name):
                cut = (rank, args.world, n_main) if cut == "cache" else cut
                sl = rank_slice(name, info.shape, *cut) if cut is not None else tuple(slice(0, d) for d in info.shape)
                got = None if sl is None else tuple(x.stop - x.start for x in sl)
                slot = slots[i][target]
                if (info.dtype, got) != (slot.dtype, slot.shape):
                    problems.append(f"rank {rank} {parts[i][0]}: {name} would arrive {info.dtype} {got}, mapped "
                                    f"{slot.dtype} {slot.shape}")
                filled[i].add(target)
        for i, (part, *_) in enumerate(parts):
            if unfilled := sorted(set(slots[i]) - filled[i]):
                problems.append(f"rank {rank} {part}: {len(unfilled)} slots nothing loads ({unfilled[0]}, ...)")
        held = sum(device_weight_bytes(plan, pmap) for _, plan, pmap, _ in parts)
        print(f"DSPARK-STEP rank {rank}: " + ", ".join(f"{n} {len(p.ops)} ops" for n, p, _, _ in parts)
              + f"; reads {len(main_names)} tensors from the rank cache, {len(mtp_names)} mtp.* from the release; "
              f"weights {held / 1e9:.2f} GB", flush=True)
        if missing:
            problems.append(f"rank {rank}: {len(missing)} mapped tensors absent from the release ({missing[0]}, ...)")
        if held > 0.85 * 141e9:
            problems.append(f"rank {rank}: {held / 1e9:.1f} GB of weights exceed 0.85 x an H200's 141 GB")
        compile_to = Path(args.compile) / f"rank-{rank}" if args.compile else None
        rc = wire.step_graph_register(
            config,
            args.k,
            args.out,
            prompt,
            compile_to=compile_to,
            drop_engram=True,
            packed_release=True,
            world=args.world,
            rank=rank,
            capture_target_top2=args.target_top2,
            capture_accept_window=args.accept_window,
        )
        if rc:
            problems.append(f"rank {rank}: {'compile' if compile_to else 'registration'} failed")
    head = f"k={args.k} world={args.world} prompt={args.prompt} out={args.out}"
    if problems:
        print(f"DSPARK-STEP: DRY-RUN FAIL {head}: {'; '.join(problems)}")
        return 1
    print(f"DSPARK-STEP: DRY-RUN PASS {head}: {args.world} ranks cut, mapped and "
          f"{'compiled for sm_90' if args.compile else 'registered'}; the device run is UNMEASURED")
    return 0


def launch(args: argparse.Namespace) -> int:
    """mpirun of `world` ranks; prints the verdict from rank 0's result."""
    tag = "DSPARK-BASE" if args.base else "DSPARK-STEP"
    launcher = shutil.which("mpirun")
    if launcher is None:
        print(f"{tag}: FAIL mpirun is not on PATH")
        return 1
    for rank in range(args.world):
        if not (args.rank_cache / f"rank-{rank}").is_dir():
            print(f"{tag}: FAIL no rank cache {args.rank_cache / f'rank-{rank}'} (node-run.sh four --setup-only)")
            return 1
    cfg = json.loads((args.release / "config.json").read_text())
    _prompts(args, cfg.get("text_config", cfg)["vocab_size"])  # a prompt without <think> fails here, not in a rank
    logs = Path(args.logs)
    logs.mkdir(parents=True, exist_ok=True)
    print(f"{tag} logs {logs}", flush=True)
    env = dict(os.environ, W4A8_EIGHT_LOGS=str(logs))
    if os.geteuid() == 0:
        env.setdefault("OMPI_ALLOW_RUN_AS_ROOT", "1")
        env.setdefault("OMPI_ALLOW_RUN_AS_ROOT_CONFIRM", "1")
    command = [launcher, "-n", str(args.world), sys.executable, "-m", "superinfer.mpk.adapters.mirage.dspark_launch",
               "--rank-main", "--logs", str(logs), "--rank-cache", str(args.rank_cache), "--release", str(args.release),
               "--k", str(args.k), "--out", str(args.out), "--prompt", str(args.prompt)] + (["--base"] if args.base else [])
    if args.target_top2:
        command += ["--target-top2"]
    if args.accept_window:
        command += ["--accept-window"]
    if args.prompts:
        command += ["--prompts", str(args.prompts)]
    with (logs / "mpirun.txt").open("w") as out:
        done = subprocess.run(command, check=False, stdout=out, stderr=subprocess.STDOUT, env=env)
    result_path = logs / "result.json"
    if done.returncode or not result_path.is_file():
        first = ""
        for rank in range(args.world):
            path = logs / f"rank-{rank}.stdout"
            lines = [x for x in path.read_text(errors="replace").splitlines() if "DSPARK-STEP: FAIL" in x] \
                if path.is_file() else []
            if lines:
                first = lines[0].split("DSPARK-STEP: FAIL ", 1)[1]
                break
        if not first:  # a rank that died before its log opened (an import): mpirun's own output
            errors = [x for x in (logs / "mpirun.txt").read_text(errors="replace").splitlines() if "Error" in x]
            first = errors[-1].strip() if errors else ""
        print(f"{tag}: FAIL mpirun exited {done.returncode}" + (f": {first}" if first else "")
              + f"; see {logs}")
        return 1
    result = json.loads(result_path.read_text())
    for r in result["runs"]:
        print(f"DSPARK-STEP {r['name']}: prompt {r['prompt']}, decoded {r['decoded']} in {r['decode_passes']} passes "
              f"(tau {r['tau']}), ITL {r['itl_ms']} ms, TTFT {r['ttft_ms']} ms, hist {r['hist']}")
    if args.base:
        timed = [r for r in result["runs"] if r["itl_ms"] is not None]
        itl = sum(r["itl_ms"] * r["decoded"] for r in timed) / max(1, sum(r["decoded"] for r in timed))
        ok = result["ranks_agree"] and bool(timed)
        print(f"DSPARK-BASE: {'PASS' if ok else 'FAIL the ranks committed different ids or no timeline'} "
              f"non-speculative ids of {len(result['runs'])} prompts, itl={itl:.3f}ms; {result_path}", flush=True)
        return 0 if ok else 1
    reference = json.loads(args.reference.read_text()) if args.reference else None
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    ok, line = verdict(result, reference, baseline)
    print(f"DSPARK-STEP: {line}", flush=True)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m superinfer.mpk.adapters.mirage.dspark_launch",
                                description=__doc__.splitlines()[0])
    p.add_argument(
        "--target-top2", action="store_true", help="diagnostic: unfused target head, top2 per decoded position; 512 MiB trace cap/rank"
    )
    p.add_argument("--accept-window", action="store_true", help="with --target-top2 k5: exact diagnostic first-256 acceptance records")
    p.add_argument("--metrics-json", type=Path, help="CPU replay: JSON with ids, prompt length, hist, timeline, optional rows/target_trace")
    p.add_argument("--dry-run", action="store_true", help="CPU only: cut, map and register every rank")
    p.add_argument("--compile", type=Path, metavar="DIR", help="with --dry-run: also compile each rank into DIR/rank-<r>")
    p.add_argument("--config", type=Path, help="with --dry-run: the release config.json [the repo's copy]")
    p.add_argument("--rank-cache", type=Path, default=Path(os.environ.get("RANK_CACHE", "/workspace/rank-cache")))
    p.add_argument("--release", type=Path, default=Path(os.environ.get("REL", "/workspace/DeepSeek-V4.1-Flash-1017")))
    p.add_argument("--prompts", type=Path, help="[{name, ids}] (the accept run's prompts.json)")
    p.add_argument("--reference", type=Path, help="the accept run's accept.json: report the greedy prefix match")
    p.add_argument("--base", action="store_true", help="MPK's non-speculative decoder on the same prompts (DSPARK-BASE)")
    p.add_argument("--baseline", type=Path, help="a --base run's result.json: every decoded id must equal its ids")
    p.add_argument("--k", type=int, default=K)
    p.add_argument("--world", type=int, default=WORLD)
    p.add_argument("--prompt", type=int, default=2048, help="the seeded prompt's length, without --prompts")
    p.add_argument("--out", type=int, default=OUT, help="ids past the longest prompt the kernel holds")
    p.add_argument("--logs", default=os.environ.get("DSPARK_LOGS", "lab/runs/dspark-step-" + time.strftime("%Y%m%dT%H%M%S")))
    p.add_argument("--rank-main", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.accept_window and (not a.target_top2 or a.base or a.k != 5):
        p.error("--accept-window requires --target-top2, k5 and non-base mode")
    if a.target_top2 and a.base and a.dry_run:
        p.error("--base --target-top2 has no dry-run path; use the live base decoder or --metrics-json replay")
    if a.compile and not a.dry_run:
        p.error("--compile needs --dry-run")
    if a.rank_main:
        return rank_main(a)
    try:
        if a.metrics_json:
            data = json.loads(a.metrics_json.read_text())
            if a.target_top2 and not isinstance(data.get("target_trace"), dict):
                raise ValueError("--target-top2 requires a non-null target_trace object")
            result = launch_metrics(
                data["ids"],
                data["prompt"],
                data.get("hist", []),
                data.get("timeline", []),
                a.k,
                base=a.base,
                rows=data.get("rows"),
                target_trace=data["target_trace"] if a.target_top2 else None,
            )
            if a.accept_window:
                from superinfer.mpk.adapters.mirage.accept_window import acceptance_window

                result["accept_window"] = acceptance_window(data["accept_window"], result["decoded"], a.k)
            print("DSPARK-METRICS: " + json.dumps(result, sort_keys=True))
            return 0
        return dry_run(a) if a.dry_run else launch(a)
    except (Exception, KeyboardInterrupt) as exc:  # the cap's SIGINT too: the verdict line still prints
        print(f"{'DSPARK-BASE' if a.base else 'DSPARK-STEP'}: {'DRY-RUN ' if a.dry_run else ''}FAIL {failure_detail(exc)}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
