#!/usr/bin/env python3
"""MPK world-4 tokens against DeepSeek's own reference implementation, the `inference/` directory of the release
repo at the pinned revision (model.py, tilelang kernels, convert.py). scripts/node-reference-check.sh drives it:

    fetch   --to REF                         the reference files, each checked against its pinned sha256
    prompt  --tokenizer T --to F [--n 64]    the fixed text as a user turn in the release's chat framing (CHAT:
                                             BOS <｜User｜> text <｜Assistant｜><think>; the paragraph repeats up to n
                                             ids), as a JSON list of ids
    convert --ref REF --snapshot S --layers N --to DIR [--engram]
            the release convert.py, MP=4, over the snapshot's tensors that an N-layer, Engram-free, MTP-free,
            vision-free model loads (N=40: the whole backbone); the other tensors are never read. --engram keeps
            the Engram layers below N (layer 1, and 14 from N=15): their tables (~101 GB a layer, FP8 + scales),
            row-sharded over the 4 ranks as convert.py shards them
    run     --ref REF --ckpt DIR --layers N --prompt F --mpk F --to OUT [--engram --tokenizer T]    (under
            torchrun, one process per rank) the reference model, cut the same way, prefills the prompt in one
            forward, then is fed MPK's output ids one at a time (teacher forcing): for every step, its fp32 top-5
            and where MPK's token stands in it. --engram: Engram on, its n-gram hash built from the tokenizer as
            the release's generate.py builds it (engram.build_compressed_token_map: 99092 compressed ids at
            1bae0e10, MPK's engram_host.token_table equal id for id)
    judge   --result OUT --tol X [--label L] the one verdict line
    dspark  --observations STEPS --prompt F --base F [--reference OUT]
            a DSpark run (dspark_executor's steps.json): its ids must equal plain greedy MPK's exactly, as speculation
            must never change the output, and every step must commit the matching draft prefix plus one; with the
            acceptance rate and tokens per step of each k
    prompts --tokenizer T --to F [--set accept|agent|all] [--max-ids N]
            the DSpark acceptance prompts, tokenized: accept (the default) is ACCEPT_PROMPTS, each a user turn in
            the same chat framing; agent is scripts/agent_prompts.py's coding-agent sessions (system prompt, tool
            schemas, multi-turn tool calls and results, ~1k to ~16k ids) encoded as served traffic is, by
            superinfer/models/chat.py's DeepSeekV41ChatEncoder with thinking on, so it needs superinfer's python;
            all is both. --max-ids N drops (and names) the prompts longer than N ids
    engramcheck --ref REF --tokenizer T --prompt F [--layers N]
            `ENGRAM-HASH-CHECK: PASS|FAIL`: the release engram.py's n-gram hash of F's ids (cut at N layers) against
            MPK's (engram_host.token_table, engram_ngram's windows, NgramHashMapping), row id for row id; CPU
    thinkcheck --tokenizer T --prompts F     `THINK-CHECK: PASS|FAIL`: every prompt in F (prompts' or prompt's
                                             output) ends in the generation prefix <｜Assistant｜><think>
    accept  --ref REF --ckpt DIR --mtp DIR --prompts F --out N --to OUT    (under torchrun)
            the whole reference model with its DSpark draft (the 3 mtp.* layers): greedy decode of N ids per prompt,
            and at every position the draft block the release's forward_spec proposes from there
            [--routes F]: also every MoE gate's routed experts, per decode forward (the backbone) and per
            forward_spec call (the draft layers)
            [--alts N --branch-depth D]: also, per draft call, each position's top-N ids ("top") and the branches
            (`branch_chains`): at each position b < D, the rank 2..N id there, then greedy on through the block with
            the Markov head re-chained from it (no extra draft pass; the base logits are the call's own)
    tau     --result OUT --k 1 2 4 5         the speculative loop over those drafts at each k: one
            `DSPARK-ACCEPT: k=<k> tau=<x> per-token=<p> over <n> steps` line each, then the summary line
    tree    --result OUT --tree K,B,L ...     tree verify over accept --alts's branches: a main chain of K plus, at
            each of the first B positions, the rank 2..N alternatives with L ids each (the alternative and L - 1 of
            its continuation, capped at the block); per shape `DSPARK-TREE: K,B,L rows=<r> tau=<x>` and how often an
            alternative was taken. `--confidence` adds the confidence-cut sweep (`confcut`)
    treetest                                  a synthetic self-test of branch_chains and the tree loop (no GPU)
    routes  --result OUT --routes F --k 5    distinct routed experts per layer in a k + 1 row verify pass (and per EP
            rank), against the k + 1 rows x top-k slots it routes: what grouping the experts' tasks by expert saves
    indexcap --ref REF --ckpt DIR --layers N --layer L --prompt F --to DIR    (under torchrun)
            the reference model prefills the prompt; each rank saves what layer L's indexer computes
            (rank<r>.pt): wq_b's output before RoPE, q and k before and after fp4_act_quant, the head weights, its
            index_score before and after the all_reduce, and q again through wq_b without the activation quant
            (the FP8 weight dequantized, a bf16 GEMM, as MPK runs it), rotated as the reference rotates.
            scripts/index_fp4_proof.py scores MPK's FP4 indexer against them

The cut matches the MPK side: W4A8_DIAG_LAYERS=N plans layers 0..N-1, and W4A8_DROP_ENGRAM=1 drops Engram there,
as engram_layer_ids=[] does here; with --engram, W4A8_ENGRAM_HOST=1 keeps it there as engram_layer_ids below N does
here (diagnostic.config cuts the same layers). MPK reports ids only (its argmax runs in the kernel), so agreement is measured on
the reference's logits: a step agrees when MPK's id is the reference's argmax, and is a near tie when the reference
ranks it lower but within `tol` of its top logit. PASS: every step agrees or is a near tie.
"""

import argparse
import ctypes
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REV = "1bae0e1088993b9b82de08f59de5be5a34e42170"
UA = {"User-Agent": "superinfer-g0/1"}  # the CDN behind the redirect 403s urllib's default agent
FILES = {  # inference/<name> at REV
    "config.json": "2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809",
    "convert.py": "035028340479145594a81d6084a8424e57363adf83c0d5983914783d95614d76",
    "engram.py": "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
    "image_processor.py": "482759e3bcc4e9bb5ee582b244cc563f5d0e163d8b48dda91ebb7106e62f9272",
    "kernel.py": "1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455",
    "model.py": "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d",
    "vision.py": "5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c",
}
MP = 4
TOP = 5
SEQ_ALIGN = 128  # max_seq_len, prompt + out rounded up: the reference sizes its KV caches from it, not its rope
TEXT = (
    "The history of the printing press begins in the fifteenth century, when Johannes Gutenberg combined movable "
    "metal type, oil-based ink and a wooden screw press into a system that could produce books quickly and "
    "cheaply. Within fifty years, printing shops had spread to more than two hundred cities across Europe, and "
    "the number of books in circulation grew from thousands to millions. Scholars argue that this change made "
    "the Reformation, the scientific revolution and the rise of literacy possible, because"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(a) -> int:
    a.to.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    for name, want in FILES.items():
        path = a.to / name
        if not path.exists() or sha256(path) != want:
            url = f"{endpoint}/{REPO}/resolve/{REV}/inference/{name}"
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                path.write_bytes(r.read())
        if sha256(path) != want:
            print(f"fetch: {url} has sha256 {sha256(path)}, pinned {want}", file=sys.stderr)
            return 1
    print(f"fetch: {len(FILES)} reference files of {REPO}@{REV[:8]} in {a.to}, sha256 pinned")
    return 0


def bos_token(cfg: dict) -> str:
    """tokenizer_config.json's bos_token: a string, or an AddedToken dict with its content."""
    bos = cfg["bos_token"]
    return bos["content"] if isinstance(bos, dict) else bos


# The release's chat framing of a thinking-mode request (its tokenizer_config.json has no chat_template;
# superinfer/models/chat.py ports deepseek-recipe's): BOS <｜User｜> text <｜Assistant｜><think>. Every prompt ends in
# the generation prefix <｜Assistant｜><think>, as served traffic does.
CHAT = ("<｜User｜>", "<｜Assistant｜>", "<think>")


def chat_ids(tok) -> tuple[int, int, int]:
    """The ids of CHAT in the tokenizer; a tokenizer without one of them cannot frame a prompt."""
    ids = tuple(tok.token_to_id(t) for t in CHAT)
    if None in ids:
        raise SystemExit(f"the tokenizer has no {CHAT[ids.index(None)]} token: not the release's")
    return ids


def prompt(a) -> int:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(a.tokenizer))
    cfg = json.loads((a.tokenizer.parent / "tokenizer_config.json").read_text())
    bos = tok.token_to_id(bos_token(cfg))
    user, assistant, think = chat_ids(tok)
    text = tok.encode(" " + TEXT, add_special_tokens=False).ids  # one paragraph is ~90 ids; a long prompt repeats it
    body = tok.encode(TEXT, add_special_tokens=False).ids
    while len(body) < a.n - 4:
        body += text
    ids = [bos, user] + body[: max(0, a.n - 4)] + [assistant, think]
    a.to.write_text(json.dumps(ids) + "\n")
    print(f"prompt: {len(ids)} ids (BOS {bos} <｜User｜> first, <｜Assistant｜><think> last) in {a.to}: "
          f"{tok.decode(ids[: min(a.n, 64)], skip_special_tokens=False)!r}...")
    return 0


def cut_config(cfg: dict, layers: int, max_seq_len: int = SEQ_ALIGN, dspark: bool = False,
               engram: bool = False) -> dict:
    """The release config.json cut to `layers` backbone layers, with no Engram (unless `engram`: the Engram layers
    below `layers`, each with its table size), MTP/DSpark (unless `dspark`: the release's draft layers) or vision.
    compress_ratios and the source layer lists are indexed by layer id, so they stay as they are. Cutting Engram
    layers off the end keeps the rest's hashes: EngramLayout draws each layer's primes in layer order, and the
    multipliers are seeded by layer id."""
    draft = {} if dspark else {"n_mtp_layers": 0, "dspark_block_size": 0, "dspark_target_layer_ids": []}
    keep = [i for i, layer in enumerate(cfg.get("engram_layer_ids", [])) if engram and layer < layers]
    grams = {"engram_layer_ids": [cfg["engram_layer_ids"][i] for i in keep],
             "engram_num_embeddings": [cfg["engram_num_embeddings"][i] for i in keep]} if keep else {"engram_layer_ids": []}
    return {**cfg, "n_layers": layers, **draft, **grams, "vision_n_layers": 0, "max_batch_size": 1,
            "max_seq_len": max_seq_len, "temperature": 0.0}


class EngramTokenizer:
    """What engram.NgramHashState reads of the transformers tokenizer generate.py passes: the Rust tokenizer and its
    length with the added tokens. The reference venv has tokenizers, not transformers."""

    def __init__(self, path: Path) -> None:
        from tokenizers import Tokenizer

        self.backend_tokenizer = Tokenizer.from_file(str(path))

    def __len__(self) -> int:
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)


def wanted(name: str, layers: int, mtp: bool = False, engram: bool = False) -> bool:
    """The checkpoint tensors the cut model loads (gate.bias_vl, the routing bias of image tokens, exists only with
    vision); with `mtp`, only the DSpark draft layers' (mtp.*) instead."""
    parts = name.removeprefix("model.").split(".")
    if mtp:
        return parts[0] == "mtp" and parts[-1] != "bias_vl"
    if parts[0] == "layers":
        return int(parts[1]) < layers and (engram or parts[2] != "engram") and parts[-1] != "bias_vl"
    return parts[0] in ("embed", "head", "norm")


def converted_outputs(root: Path) -> dict:
    """Every rank has a nonempty, complete safetensors payload; record its header and file identity."""
    from node_snapshot import fingerprint

    sizes = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
             "I16": 2, "U16": 2, "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4,
             "I64": 8, "U64": 8, "F64": 8}
    result = {}
    for rank in range(MP):
        path = root / f"model{rank}-mp{MP}.safetensors"
        before = fingerprint(path)
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < length <= 32 * 1024 * 1024:
                raise ValueError(f"invalid converted header length: {path}")
            raw = stream.read(length)
        header = json.loads(raw)
        ranges = []
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            lo, hi = tensor["data_offsets"]
            bits = 4 if tensor["dtype"] == "F4" else 8 * sizes[tensor["dtype"]]
            if (any(type(dim) is not int or dim < 0 for dim in tensor["shape"])
                    or type(lo) is not int or type(hi) is not int or lo < 0 or hi < lo
                    or 8 * (hi - lo) != math.prod(tensor["shape"]) * bits):
                raise ValueError(f"invalid converted tensor extent: {path}:{name}")
            ranges.append((lo, hi))
        end = 0
        for lo, hi in sorted(ranges):
            if lo != end:
                raise ValueError(f"converted payload gap/overlap: {path}")
            end = hi
        if not ranges or before["size"] != 8 + length + end or fingerprint(path) != before:
            raise ValueError(f"incomplete or changing converted output: {path}")
        result[path.name] = {"fingerprint": before, "header_sha256": hashlib.sha256(raw).hexdigest()}
    return result


def conversion_bytes(a: argparse.Namespace, source: dict, mapping: dict) -> int:
    """Conservative on-disk bound from the pinned converter's shard/replicate rules, not free RAM."""
    total = MP * 1024 * 1024  # output headers, padding and stamp allowance
    for name in source["shards"]:
        with (a.snapshot / name).open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < length <= 32 * 1024 * 1024:
                raise ValueError(f"invalid source header length: {name}")
            header = json.loads(stream.read(length))
        total += MP * length
        for name, tensor in header.items():
            if name == "__metadata__" or not wanted(name, a.layers, a.mtp, a.engram):
                continue
            name = name.removeprefix("model.").replace("self_attn", "attn").replace("mlp", "ffn")
            name = name.replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias")
            lo, hi = tensor["data_offsets"]
            size = hi - lo
            key = name.split(".")[-1 if any(x in name for x in ("hc", "attn_sink", "tie2eid", "tid2eid", "ape", "image_")) else -2]
            if ".engram.embed." in name:
                rows = tensor["shape"][0]
                size = ((rows + MP - 1) // MP) * MP * (size // rows) if rows else 0
            elif "experts" in name and "shared_experts" not in name:
                pass  # experts partition across ranks without replication
            elif mapping.get(key, (None, None))[1] is None:
                size *= MP
            if name.endswith("wo_a.weight"):
                size *= 2  # FP8 -> BF16; retained scale bytes make the bound conservative
            total += size
    return total


def publish_conversion(stage: Path, destination: Path) -> None:
    """Exchange complete generations atomically, retaining the old one for existing readers."""
    if not destination.exists():
        os.rename(stage, destination)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "renameat2"):
        raise RuntimeError("atomic checkpoint replacement requires Linux renameat2; old checkpoint retained")
    if libc.renameat2(-100, os.fsencode(stage), -100, os.fsencode(destination), 2) != 0:  # RENAME_EXCHANGE
        raise OSError(ctypes.get_errno(), "atomic checkpoint exchange failed; old checkpoint retained")


def convert(a) -> int:
    # Also support python -I: import only our repository helper, never one from the snapshot.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from node_snapshot import atomic_json, unchanged, validate

    a.to = a.to.absolute()
    a.to.parent.mkdir(parents=True, exist_ok=True)
    with Path(f"{a.to}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source = validate(a.snapshot, a.source_manifest, a.hash_workers)  # BEFORE the reuse fast path
        stamp = {"schema": 2, "source": source, "rev": REV, "layers": a.layers, "mp": MP,
                 "convert.py": sha256(a.ref / "convert.py"), "config.json": sha256(a.ref / "config.json"),
                 **({"mtp": True} if a.mtp else {}),
                 **({"engram": True} if a.engram else {})}
        what = "DSpark draft (mtp.*)" if a.mtp else f"{a.layers}-layer{' Engram' if a.engram else ''}"
        try:
            old = json.loads((a.to / "stamp.json").read_text())
            if old == {**stamp, "outputs": converted_outputs(a.to)}:
                print(f"convert: {a.to} already holds the {what} MP={MP} shards")
                return 0
        except (OSError, ValueError, KeyError, TypeError, struct.error):
            pass  # old/partial generations cannot authorize reuse
        t = time.monotonic()
        sys.path.insert(0, str(a.ref))
        import convert as release

        if a.disk_reserve_bytes < 0:
            raise ValueError("disk reserve bytes must be nonnegative")
        required = conversion_bytes(a, source, release.mapping) + a.disk_reserve_bytes
        free = shutil.disk_usage(a.to.parent).free
        print(f"CONVERT-DISK: MODEL upper bound {required} bytes; MEASURED free {free} bytes; prior generation retained", flush=True)
        if free < required:
            raise ValueError(f"conversion needs {required} additional bytes, only {free} free; old checkpoint retained")
        if a.mtp:
            cfg = json.loads((a.ref / "config.json").read_text())
            release.infer_num_experts = lambda _names: (cfg["n_routed_experts"],
                                                        cfg.get("dspark_n_routed_experts") or cfg["n_routed_experts"])
        stage = Path(tempfile.mkdtemp(prefix=f".{a.to.name}.generation-", dir=a.to.parent))
        full_open = release.safe_open
        print(f"convert: staging generation {stage}; prior checkpoint retained until atomic publication", flush=True)
        try:
            src = stage / "src"
            src.mkdir()
            for name in source["shards"]:
                (src / name).symlink_to((a.snapshot / name).resolve())

            @contextmanager
            def cut_open(path: str, framework: str, device: str):
                with full_open(path, framework=framework, device=device) as f:
                    keys = [k for k in f.keys() if wanted(k, a.layers, a.mtp, a.engram)]  # noqa: SIM118 - safe_open is not iterable
                    yield argparse.Namespace(keys=lambda: keys, get_tensor=f.get_tensor)

            release.safe_open = cut_open
            release.main(str(src), str(stage), MP, "fp4")
            outputs = converted_outputs(stage)
            if not unchanged(a.snapshot, source):
                raise ValueError("source changed during conversion; previous checkpoint retained")
            atomic_json(stage / "stamp.json", {**stamp, "outputs": outputs})
            publish_conversion(stage, a.to)
            if stage.exists():
                print(f"convert: previous checkpoint retained at {stage}", flush=True)
        finally:
            release.safe_open = full_open
            # Keep generations on failure/cancellation too: never delete a directory that
            # could have become the previous checkpoint during an interrupted exchange.
        s, gb = time.monotonic() - t, sum(f.stat().st_size for f in a.to.glob("model*-mp*.safetensors")) / 1e9
        print(f"CONVERT: {gb:.1f} GB in {s:.0f} s ({gb * 1000 / max(s, 1e-9):.0f} MB/s written), {what} MP={MP} shards in {a.to}")
    return 0


def run(a) -> int:
    import torch
    import torch.distributed as dist

    sys.path.insert(0, str(a.ref))
    import model as release
    from safetensors.torch import load_model

    world, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    if world != MP:
        raise SystemExit(f"run: {world} processes; the shards are MP={MP}")
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    torch.set_default_dtype(torch.bfloat16)
    ids = json.loads(a.prompt.read_text())
    mpk = json.loads(a.mpk.read_text())
    length = -(-(len(ids) + len(mpk)) // SEQ_ALIGN) * SEQ_ALIGN
    if a.engram and a.tokenizer is None:
        raise SystemExit("run --engram: --tokenizer, the snapshot's tokenizer.json, builds the n-gram hash")
    cfg = cut_config(json.loads((a.ref / "config.json").read_text()), a.layers, length, engram=a.engram)
    if a.engram and not cfg["engram_layer_ids"]:
        raise SystemExit(f"run --engram: no Engram layer below {a.layers}")
    args = release.ModelArgs(**cfg)
    with torch.device("cuda"):
        model = release.Transformer(args, EngramTokenizer(a.tokenizer) if a.engram else None)
    load_model(model, str(a.ckpt / f"model{rank}-mp{world}.safetensors"))  # strict: every tensor, nothing extra
    torch.set_default_device("cuda")
    tokens = torch.tensor([ids + mpk], dtype=torch.long)
    # the SwiGLU inputs before Expert.forward clamps them (swiglu_limit, routed and shared experts). MPK clamps them
    # too (E2, patch 0027: the w13 epilogue), so a step over the limit is where the two clamps meet, worth a look when
    # it diverges
    peak = torch.zeros(2, device="cuda")  # max gate, max |up| over every expert of every layer in one forward

    def watch(j: int):
        def hook(_module, _inputs, out) -> None:  # returns None: the output stays as it is
            if out.numel():
                peak[j] = torch.maximum(peak[j], out.float().max() if j == 0 else out.float().abs().max())
        return hook

    for module in model.modules():
        if isinstance(module, release.Expert):
            module.w1.register_forward_hook(watch(0))
            module.w3.register_forward_hook(watch(1))
    steps = []
    for t, token in enumerate(mpk):
        start = 0 if t == 0 else len(ids) + t - 1
        peak.zero_()
        _, logits, _ = model.forward(tokens[:, start : len(ids) + t], start)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)  # each rank holds a quarter of the routed experts
        logits = logits[0].float()
        logprobs = logits.log_softmax(-1)
        top = logits.topk(TOP)
        steps.append({"mpk": token, "top": top.indices.tolist(), "top_logits": top.values.tolist(),
                      "mpk_logit": logits[token].item(), "mpk_rank": int((logits > logits[token]).sum()),
                      "mpk_logprob": logprobs[token].item(), "top_logprob": logprobs[top.indices[0]].item(),
                      "gate_max": peak[0].item(), "up_absmax": peak[1].item()})
    if rank == 0:
        a.to.write_text(json.dumps({"layers": a.layers, "rev": REV, "prompt": ids, "steps": steps,
                                    "swiglu_limit": args.swiglu_limit}) + "\n")
    dist.destroy_process_group()
    return 0


def indexcap(a) -> int:
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    sys.path.insert(0, str(a.ref))
    import model as release
    from safetensors.torch import load_model

    world, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    if world != MP:
        raise SystemExit(f"indexcap: {world} processes; the shards are MP={MP}")
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.set_default_dtype(torch.bfloat16)
    ids = json.loads(a.prompt.read_text())
    length = -(-(len(ids) + 1) // SEQ_ALIGN) * SEQ_ALIGN
    args = release.ModelArgs(**cut_config(json.loads((a.ref / "config.json").read_text()), a.layers, length))
    with torch.device("cuda"):
        model = release.Transformer(args)
    load_model(model, str(a.ckpt / f"model{rank}-mp{world}.safetensors"))
    torch.set_default_device("cuda")
    indexer = model.layers[a.layer].attn.indexer
    if indexer is None or indexer.wq_b.weight.dtype != torch.float8_e4m3fn:
        raise SystemExit(f"indexcap: layer {a.layer} has no indexer with an FP8 wq_b")
    cap, live = {}, [False]
    quant, reduce = release.fp4_act_quant, release.dist.all_reduce

    def fp4(x, *args, **kw):  # q is [b, s, heads, d], k [b, n, d]
        if live[0]:
            cap["q_in" if x.dim() == 4 else "k_in"] = x.detach().clone().cpu()
        out = quant(x, *args, **kw)
        if live[0]:
            cap["q_fp4" if x.dim() == 4 else "k_fp4"] = x.detach().clone().cpu()
        return out

    def all_reduce(t, *args, **kw):
        if live[0] and "score_rank" not in cap:
            cap["score_rank"] = t.detach().clone().cpu()
            out = reduce(t, *args, **kw)
            cap["score"] = t.detach().clone().cpu()
            return out
        return reduce(t, *args, **kw)

    forward = indexer.forward

    def wrapped(x, qr, latent, start_pos, offset):
        live[0] = start_pos == 0
        try:
            return forward(x, qr, latent, start_pos, offset)
        finally:
            if live[0]:
                with torch.no_grad():
                    rd, end = indexer.rope_head_dim, start_pos + x.size(1)
                    cap["q_pre_rope"] = indexer.wq_b(qr).unflatten(-1, (indexer.n_local_heads, -1)).cpu()
                    w, s = indexer.wq_b.weight, indexer.wq_b.weight.scale
                    dq = (w.float() * s.float().repeat_interleave(32, 0)[: w.size(0)]
                          .repeat_interleave(32, 1)[:, : w.size(1)]).bfloat16()
                    q = F.linear(qr, dq).unflatten(-1, (indexer.n_local_heads, -1))
                    release.apply_rotary_emb(q[..., -rd:], indexer.freqs_cis[start_pos:end])
                    cap["q_noaq_in"] = q.cpu()
                    cap["weights"] = (indexer.weights_proj(x) * (indexer.softmax_scale * indexer.n_heads**-0.5)).cpu()
                    cap["ratio"] = indexer.compress_ratio
                    cap["freqs"] = indexer.freqs_cis[start_pos:end].cpu()  # complex64 [s, rope / 2]
            live[0] = False

    indexer.forward = wrapped
    release.fp4_act_quant, release.dist.all_reduce = fp4, all_reduce
    try:
        with torch.no_grad():
            model.forward(torch.tensor([ids], dtype=torch.long), 0)
    finally:
        release.fp4_act_quant, release.dist.all_reduce = quant, reduce
    missing = {"q_in", "q_fp4", "k_in", "k_fp4", "score_rank", "score", "q_noaq_in"} - set(cap)
    if missing:
        raise SystemExit(f"indexcap: rank {rank} captured no {sorted(missing)}")
    a.to.mkdir(parents=True, exist_ok=True)
    torch.save({**cap, "rank": rank, "world": world, "layer": a.layer, "rev": REV}, a.to / f"rank{rank}.pt")
    dist.destroy_process_group()
    return 0


def engramcheck(a: argparse.Namespace) -> int:
    """`ENGRAM-HASH-CHECK: PASS|FAIL`: the release engram.py's NgramHashState, given the reference's cut config and
    the tokenizer, against MPK's Engram hash (engram_host.token_table, the windows the device's engram_ngram reads,
    builders.engram.NgramHashMapping) on a prompt's ids: every table row id of every position, layer and column must
    be equal. CPU, superinfer's python (torch, numpy, sympy), no GPU."""
    import numpy as np
    import torch

    sys.path[:0] = [str(a.ref), str(Path(__file__).resolve().parents[1])]  # the release's engram.py, superinfer
    import engram as release

    from superinfer.mpk.adapters.mirage.engram_host import token_table
    from superinfer.mpk.builders.engram import NgramHashMapping

    say = lambda what: print(f"ENGRAM-HASH-CHECK: {what}", flush=True)  # noqa: E731
    ids = json.loads(a.prompt.read_text())
    ids = ids["ids"] if isinstance(ids, dict) else ids
    cfg = cut_config(json.loads((a.ref / "config.json").read_text()), a.layers, len(ids), engram=True)
    if not cfg["engram_layer_ids"]:
        say(f"FAIL no Engram layer below {a.layers}")
        return 1
    args = argparse.Namespace(**cfg)
    layout = release.EngramLayout.from_args(args)
    ref = release.NgramHashState(args, layout, EngramTokenizer(a.tokenizer))(torch.tensor([ids]), 0)[0]  # [L, n, cols]
    lut = token_table(a.tokenizer)
    order, pad = cfg["engram_max_ngram_size"], int(lut[cfg["engram_pad_id"]])
    compressed = lut[np.asarray(ids)]
    windows = np.stack([np.concatenate([np.full(r, pad), compressed[: len(ids) - r]]) for r in range(order)], -1)
    mpk = NgramHashMapping.from_config(cfg).hash_ids(windows)  # [layers, L, cols]
    ref = ref.permute(1, 0, 2).numpy()
    if ref.shape != mpk.shape:
        say(f"FAIL shapes: reference {list(ref.shape)}, MPK {list(mpk.shape)}")
        return 1
    bad = np.argwhere(ref != mpk)
    what = (f"{len(ids)} positions x layers {cfg['engram_layer_ids']} x {ref.shape[-1]} ids, the release engram.py "
            f"vs MPK's token_table + NgramHashMapping ({a.prompt.name})")
    if len(bad):
        layer, pos, col = bad[0]
        say(f"FAIL {len(bad)} of {ref.size} row ids differ, first layer {cfg['engram_layer_ids'][layer]} position {pos} "
            f"column {col}: reference {ref[layer, pos, col]}, MPK {mpk[layer, pos, col]}; {what}")
        return 1
    say(f"PASS {ref.size} row ids equal: {what}")
    return 0


def judge(a) -> int:
    r = json.loads(a.result.read_text())
    steps = r["steps"]
    n = len(steps)
    deficit = [s["top_logits"][0] - s["mpk_logit"] for s in steps]
    equal = [s["top"][0] == s["mpk"] for s in steps]
    prefix = next((i for i, e in enumerate(equal) if not e), n)
    ties = [i for i in range(n) if not equal[i] and deficit[i] <= a.tol]
    far = [i for i in range(n) if not equal[i] and deficit[i] > a.tol]
    in_top = sum(s["mpk"] in s["top"] for s in steps)
    worst = max(range(n), key=lambda i: deficit[i])
    mean = lambda key: sum(s[key] for s in steps) / n  # noqa: E731
    label = f" {a.label}" if a.label else ""
    limit = r.get("swiglu_limit") or 0
    over = [i for i, s in enumerate(steps) if limit and max(s.get("gate_max", 0), s.get("up_absmax", 0)) > limit]
    clamp = (f"; SwiGLU inputs over the clamp {limit:g} (both sides clamp: the reference, MPK's E2) at {len(over)} "
             f"steps {over[:8]}" if limit else "")
    if far and limit:
        s = steps[far[0]]
        clamp += f", at step {far[0]}: gate max {s['gate_max']:.2f}, |up| max {s['up_absmax']:.2f}"
    detail = (f"{r['layers']} layers, {len(r['prompt'])} in {n} out: ids equal {n - len(ties) - len(far)}/{n} "
              f"(matched prefix {prefix}), near ties {len(ties)} {ties[:8]}, MPK id in the reference top-{TOP} "
              f"{in_top}/{n}, max logit deficit {deficit[worst]:.3f} at step {worst} (MPK {steps[worst]['mpk']} "
              f"rank {steps[worst]['mpk_rank']}, reference {steps[worst]['top'][0]}), mean log-prob of MPK's ids "
              f"{mean('mpk_logprob'):.3f} vs the reference argmax {mean('top_logprob'):.3f}; tol {a.tol}{clamp}")
    if not n or far:
        bad = f"step {far[0]}: MPK {steps[far[0]]['mpk']}, reference top {steps[far[0]]['top']}; " if far else ""
        print(f"REFERENCE-CHECK{label}: FAIL {bad}{detail}")
        return 1
    print(f"REFERENCE-CHECK{label}: PASS {detail}")
    return 0


def dspark(a) -> int:
    """A DSpark run (dspark_executor's steps.json) against plain greedy MPK ids from the same prompt: committed ids
    must equal them exactly, and every step must commit what its own verify rows say."""
    obs = json.loads(a.observations.read_text())
    base = json.loads(a.base.read_text())
    ref = json.loads(a.reference.read_text())["steps"] if a.reference else None
    n = len(base)
    problems, per_k = [], []
    if obs.get("prompt_ids") != json.loads(a.prompt.read_text()):
        problems.append("the observation's prompt_ids are not the prompt")
    for layout in obs["layouts"]:
        for mode in layout["modes"]:
            name = f"{'k' if mode['mode'] == 'spec_fixed' else 'confidence cap '}={mode['draft_tokens']}"
            drafted = accepted = steps = 0
            for r, rep in enumerate(mode["reps"]):
                where = f"world {layout['world']} {name} rep {r}"
                out = rep["output_ids"]
                committed = out[:1]
                for i, step in enumerate(rep["steps"]):
                    draft, target, took = step["draft_ids"], step["target_ids"], step["accepted_tokens"]
                    match = next((j for j, (d, t) in enumerate(zip(draft, target)) if d != t), len(draft))
                    if len(target) != len(draft) + 1 or took != match:
                        problems.append(f"{where} step {i}: {len(draft)} drafts, {len(target)} verify rows, "
                                        f"accepted {took}, the matching prefix is {match}")
                    committed += target[: took + 1]
                    drafted, accepted, steps = drafted + len(draft), accepted + took, steps + 1
                if committed[: len(out)] != out:
                    problems.append(f"{where}: output_ids are not the first id plus each step's committed ids")
                if out[:n] != base:
                    at = next((j for j in range(min(n, len(out))) if out[j] != base[j]), min(n, len(out)))
                    seen = f"DSpark {out[at] if at < len(out) else 'nothing'}, greedy {base[at]}"
                    if ref is not None:
                        top = ref[at]
                        gap = top["top_logits"][0] - top["mpk_logit"]
                        seen += f", reference top {top['top']} (greedy's deficit {gap:.3f})"
                    problems.append(f"{where}: ids differ from greedy at {at} ({seen}); {len(out)} ids")
            per_k.append(f"{name}: acceptance {accepted / drafted if drafted else 0:.3f} ({accepted}/{drafted}), "
                         f"{(accepted + steps) / steps if steps else 0:.2f} tokens/step")
    detail = (f"{len(per_k)} policies, {n} greedy ids compared exactly; " + "; ".join(per_k))
    if problems or not per_k:
        print(f"REFERENCE-CHECK dspark: FAIL {problems[0] if problems else 'no policies'}"
              f"{f' (+{len(problems) - 1} more)' if len(problems) > 1 else ''}; {detail}")
        return 1
    print(f"REFERENCE-CHECK dspark: PASS {detail}")
    return 0


# DSpark acceptance: a few kinds of text, each a user turn in the release's chat framing (CHAT)
ACCEPT_PROMPTS = [
    ("prose", TEXT),
    ("code", 'import heapq\n\n\ndef merge_intervals(intervals):\n    """Merge overlapping [start, end] intervals '
                   'and return them sorted by start."""\n'),
    ("math", "Question: A train leaves a station at 9:00 at 80 km/h. A second train leaves the same station on "
                   "the same track at 10:30 at 120 km/h. At what time does the second train catch up with the first?"
                   "\nAnswer: Let's think step by step."),
    ("json", "Here is a JSON list of eight European capitals with their country and population:\n[\n  "
                   '{"city": "Paris",'),
    ("chat-en", "Explain how a hash table works, including how collisions are handled, and give a short Python "
                        "example."),
    ("chat-zh", "请详细介绍一下长城的历史，包括修建的背景、各主要朝代的扩建，以及今天的保护情况。"),
]


class ReleaseTokenizer:
    """The tokenizers.Tokenizer behind chat.py's seam as the server's DeepSeek tokenizer is: every part through
    encode (it has no encode_ordinary, so text spelling a special token would encode as that token)."""

    def __init__(self, tok) -> None:
        self.tok = tok

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return self.tok.encode(text, add_special_tokens=add_special_tokens).ids


def agent_set(tok) -> list[dict]:
    """agent_prompts' sessions through DeepSeekV41ChatEncoder, each with the sha256 of the stdlib sources it read."""
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
    import agent_prompts
    from pydantic import TypeAdapter

    from superinfer.models.chat import DeepSeekV41ChatEncoder
    from superinfer.server.protocol import ChatMessage, Tool

    encoder, messages = DeepSeekV41ChatEncoder(ReleaseTokenizer(tok)), TypeAdapter(list[ChatMessage])
    out = []
    for name, chat, tools, sources in agent_prompts.conversations():
        encoded = encoder.encode(messages.validate_python(chat), [Tool.model_validate(t) for t in tools], "auto",
                                 "high")
        out.append({"name": name, "ids": list(encoded.input_ids), "sources": sources})
    return out


def prompts(a) -> int:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(a.tokenizer))
    cfg = json.loads((a.tokenizer.parent / "tokenizer_config.json").read_text())
    bos = tok.token_to_id(bos_token(cfg))
    user, assistant, think = chat_ids(tok)
    out = []
    if a.set in ("accept", "all"):
        out += [{"name": name, "ids": [bos, user] + tok.encode(text, add_special_tokens=False).ids + [assistant, think]}
                for name, text in ACCEPT_PROMPTS]
    if a.set in ("agent", "all"):
        out += agent_set(tok)
    dropped = [f"{p['name']} {len(p['ids'])}" for p in out if a.max_ids and len(p["ids"]) > a.max_ids]
    out = [p for p in out if not a.max_ids or len(p["ids"]) <= a.max_ids]
    if not out:
        print(f"prompts: every {a.set} prompt is longer than --max-ids {a.max_ids} ({', '.join(dropped)})",
              file=sys.stderr)
        return 1
    a.to.write_text(json.dumps(out) + "\n")
    sizes = ", ".join(f"{p['name']} {len(p['ids'])}" for p in out)
    over = f"; over --max-ids {a.max_ids}, dropped: {', '.join(dropped)}" if dropped else ""
    print(f"prompts: {a.set}: {sizes} ids (BOS {bos} first, <｜Assistant｜><think> last) in {a.to}{over}")
    return 0


def thinkcheck(a) -> int:
    """Every prompt of a prompts file ([{name, ids}], or prompt's one list of ids) ends in <｜Assistant｜><think>."""
    from tokenizers import Tokenizer

    tail = list(chat_ids(Tokenizer.from_file(str(a.tokenizer)))[1:])
    data = json.loads(a.prompts.read_text())
    named = [("prompt", data)] if data and not isinstance(data[0], dict) else [(p["name"], p["ids"]) for p in data]
    bad = [f"{name} ends {list(ids[-2:])}" for name, ids in named if list(ids[-2:]) != tail]
    if bad or not named:
        print(f"THINK-CHECK: FAIL {', '.join(bad) or 'no prompts'}, not <｜Assistant｜><think> {tail}; {a.prompts}")
        return 1
    print(f"THINK-CHECK: PASS {len(named)} prompt(s) end in <｜Assistant｜><think> {tail}; {a.prompts}")
    return 0


def accept(a) -> int:
    """Greedy decode of the whole reference model, one id per forward after the prompt's prefill. At every position p
    from the prompt's last, forward_spec (the release's draft: main_proj over the layer-37..39 inputs at p, then the 3
    draft layers over the block [t(p+1), noise...] at p+1.., the Markov head chaining greedy) proposes
    `dspark_block_size` ids for p+2... Every position goes into the draft's window cache, as a step that commits a
    accepted drafts plus one stores all a+1 rows (dspark_accepted). One pass serves every k."""
    import torch
    import torch.distributed as dist

    sys.path.insert(0, str(a.ref))
    import model as release
    from safetensors.torch import load_model

    world, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    if world != MP:
        raise SystemExit(f"accept: {world} processes; the shards are MP={MP}")
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    torch.set_default_dtype(torch.bfloat16)
    cfg = json.loads((a.ref / "config.json").read_text())
    block = cfg["dspark_block_size"]
    todo = json.loads(a.prompts.read_text())
    length = -(-(max(len(p["ids"]) for p in todo) + a.out + block + 1) // SEQ_ALIGN) * SEQ_ALIGN
    args = release.ModelArgs(**cut_config(cfg, cfg["n_layers"], length, dspark=True))
    with torch.device("cuda"):
        model = release.Transformer(args)
    missing = set()
    for i, ckpt in enumerate((a.ckpt, a.mtp)):
        gone, extra = load_model(model, str(ckpt / f"model{rank}-mp{world}.safetensors"), strict=False)
        if extra:
            raise SystemExit(f"accept: {ckpt} holds {len(extra)} tensors the model has not, e.g. {sorted(extra)[:3]}")
        missing = set(gone) if i == 0 else missing & set(gone)
    # the draft layers' embed/head are the backbone's own modules (tied in Transformer.__init__): loaded as those
    missing = {n for n in missing if not re.fullmatch(r"mtp\.\d+\.(embed|head)\.weight", n)}
    if missing:
        raise SystemExit(f"accept: {len(missing)} tensors in neither checkpoint, e.g. {sorted(missing)[:3]}")
    torch.set_default_device("cuda")
    # every gate's top-k per call, rank 0, while `phase` names the list it goes to
    gates = sorted(((n, m) for n, m in model.named_modules() if isinstance(m, release.Gate)),
                   key=lambda x: [int(v) if v.isdigit() else v for v in re.split(r"(\d+)", x[0])])
    phase: list = [None]

    def hook(name):
        def record(module, args, out):
            if phase[0] is not None and rank == 0:
                phase[0].setdefault(name, out[1].tolist())
        return record

    for name, m in gates:
        m.register_forward_hook(hook(name))
    routes = {"gates": [n for n, _ in gates], "experts": cfg["n_routed_experts"], "topk": cfg["n_activated_experts"],
              "main": {}, "draft": {}}
    results = []
    alts_err: list = [None]
    for p in todo:
        tokens = torch.tensor([p["ids"]], dtype=torch.long)
        n = tokens.size(1)
        out, _, hidden = model.forward(tokens, 0)
        greedy = [int(out[0])]
        model.forward_spec(tokens[:, 0], hidden, 0)  # the prefill seeds every draft layer's window
        drafts, confidence, top, branches = [], [], [], []

        main, spec = routes["main"].setdefault(p["name"], []), routes["draft"].setdefault(p["name"], [])

        def draft(pos: int, h, nxt: int) -> None:
            phase[0] = {}
            ids, logits, conf = model.forward_spec(torch.tensor([nxt]), h, pos)
            spec.append(phase[0])
            phase[0] = None
            drafts.append(ids[0, 1:].tolist())
            confidence.append([round(c, 4) for c in conf[0].float().tolist()])  # the head's raw scores
            # every rank runs it, on the same all-gathered logits, so the same ids and the same Markov-head
            # collectives in the same order; fail-soft: an error (raised alike on every rank) turns alts off
            if alts_err[0] is None and a.alts > 1:
                try:
                    markov = model.mtp[-1].markov_head
                    with torch.inference_mode():
                        t, b = branch_chains(logits[0].float(), ids[0].tolist(),
                                             lambda i: markov(torch.tensor([i]))[0][0].float(), a.alts, a.branch_depth)
                    top.append(t)
                    branches.append(b)
                except Exception as exc:  # noqa: BLE001  (whatever it is, the plain accept goes on)
                    alts_err[0] = f"{type(exc).__name__}: {' '.join(str(exc).split())[:200]}"
                    if rank == 0:
                        print(f"ACCEPT-ALTS: FAIL {alts_err[0]}; the run goes on without alts", flush=True)

        draft(n - 1, hidden[:, -1:], greedy[0])
        for t in range(a.out - 1):
            phase[0] = {}
            out, _, hidden = model.forward(torch.tensor([[greedy[-1]]]), n + t)
            main.append(phase[0])
            phase[0] = None
            greedy.append(int(out[0]))
            draft(n + t, hidden, greedy[-1])
        results.append({"name": p["name"], "prompt": n, "greedy": greedy, "drafts": drafts,
                        "confidence": confidence, "top": top, "branches": branches})
        if rank == 0:
            print(f"accept: {p['name']}: {n} in, {len(greedy)} out", flush=True)
    if rank == 0:
        alts = a.alts > 1 and alts_err[0] is None
        if not alts:
            for x in results:
                x.pop("top"), x.pop("branches")
        else:
            print(f"ACCEPT-ALTS: PASS top-{a.alts} and branches at depth {a.branch_depth} on every draft call", flush=True)
        a.to.write_text(json.dumps({"rev": REV, "block": block, "prompts": results,
                                    **({"alts": a.alts, "branch_depth": a.branch_depth} if alts else {}),
                                    **({"alts_error": alts_err[0]} if alts_err[0] else {})}) + "\n")
        if a.routes:
            a.routes.write_text(json.dumps(routes) + "\n")
    dist.destroy_process_group()
    return 0


def branch_chains(logits, ids: list, bias, alts: int, depth: int) -> tuple[list, list]:
    """One draft call's alternatives. logits [block, vocab] as forward_head returns them (position i's head logits
    plus the Markov bias of ids[i], the chain's input there); ids [block + 1], the input and the greedy chain;
    bias(t) -> [vocab], the Markov head's logit bias after id t. Returns (top, branches): top[i] the top-`alts` ids
    of position i; branches[b * (alts - 1) + r - 1] for b < depth, r = 1..alts-1: the block's ids with position b
    replaced by top[b][r] and positions after it greedy on logits[i] - bias(ids[i]) + bias(previous id). The
    subtraction recovers the head logits to fp32 rounding, so a near tie can go either way."""
    block = logits.shape[0]
    top = [logits[i].topk(alts).indices.tolist() for i in range(block)]
    branches = []
    for b in range(min(depth, block)):
        for r in range(1, alts):
            chain = ids[1:b + 1] + [top[b][r]]
            for i in range(b + 1, block):
                chain.append(int((logits[i] - bias(ids[i]) + bias(chain[-1])).argmax()))
            branches.append(chain)
    return top, branches


def tree_loop(x: dict, k: int, b: int, length: int, alts: int) -> tuple[int, int, int]:
    """One prompt's speculative loop over a tree: the main chain's first k drafts and, at each position m < b, the
    rank 2..alts branches' ids m .. m + length - 1 (capped at k). A step accepts the main chain's matching prefix m;
    when it stops short at m < b, the branch at m that matches longest adds its matching ids. Returns (steps,
    accepted ids, steps that took a branch)."""
    g, d, br = x["greedy"], x["drafts"], x.get("branches")
    j = steps = accepted = took = 0
    while j + k < len(g):
        m = next((i for i in range(k) if d[j][i] != g[j + 1 + i]), k)
        extra = 0
        if m < min(b, k) and br is not None:
            for r in range(alts - 1):
                ids = br[j][m * (alts - 1) + r][m:min(m + length, k)]
                extra = max(extra, next((i for i in range(len(ids)) if ids[i] != g[j + 1 + m + i]), len(ids)))
        steps, accepted, took = steps + 1, accepted + m + extra, took + (extra > 0)
        j += m + extra + 1
    return steps, accepted, took


def tree(a) -> int:
    r = json.loads(a.result.read_text())
    runs, alts = r["prompts"], r.get("alts", 1)
    if alts < 2 or any("branches" not in x for x in runs):
        print("DSPARK-TREE: FAIL the accept result has no branches (accept --alts N --branch-depth D)")
        return 1
    for shape in a.tree:
        k, b, length = (int(v) for v in shape.split(","))
        if b > r["branch_depth"] or k > r["block"]:
            print(f"DSPARK-TREE: {shape} not run: branches go to depth {r['branch_depth']}, block {r['block']}")
            continue
        res = [tree_loop(x, k, b, length, alts) for x in runs]
        steps, acc, took = (sum(v[i] for v in res) for i in range(3))
        rows = 1 + k + (alts - 1) * sum(min(length, k - m) for m in range(min(b, k)))
        per = "; ".join(f"{x['name']} {(v[1] + v[0]) / v[0]:.2f}" for x, v in zip(runs, res, strict=True) if v[0])
        print(f"DSPARK-TREE: {k},{b},{length} rows={rows} tau={(acc + steps) / steps:.3f} over {steps} steps, "
              f"a branch taken on {took} ({took / steps:.3f}); per prompt {per}")
    if a.confidence:
        confcut(runs, r["block"], a.confidence)
    return 0


def confcut(runs: list, block: int, thresholds: list) -> None:
    """The adaptive block length a confidence cut gives: each step drafts the block's first n ids, n the positions
    before the first whose confidence score falls below the threshold (at least 1), and accepts the matching prefix.
    Per threshold `DSPARK-CONFCUT: thr=<t> tau=<x> mean rows=<1 + mean n>`, the drafts histogram and tau per prompt; a kernel whose step
    cost follows its live rows turns that into ms (the R-slope of the DSpark profile)."""
    scores = sorted(v for x in runs for c in x["confidence"] for v in c)
    if scores:
        q = [scores[int(f * (len(scores) - 1))] for f in (0.1, 0.25, 0.5, 0.75, 0.9)]
        print(f"DSPARK-CONFCUT: raw scores p10/p25/p50/p75/p90 {' / '.join(f'{v:.3g}' for v in q)} (pick thresholds there)")
    for thr in thresholds:
        steps = acc = 0
        hist = [0] * (block + 1)
        per = []
        for x in runs:
            g, d, c = x["greedy"], x["drafts"], x["confidence"]
            j = s0 = a0 = 0
            while j + block < len(g):
                n = next((i for i in range(block) if c[j][i] < thr), block) or 1
                m = next((i for i in range(n) if d[j][i] != g[j + 1 + i]), n)
                steps, acc, hist[n] = steps + 1, acc + m, hist[n] + 1
                s0, a0 = s0 + 1, a0 + m
                j += m + 1
            per.append(f"{x['name']} {(a0 + s0) / s0:.2f}" if s0 else f"{x['name']} -")
        rows = sum((n + 1) * h for n, h in enumerate(hist)) / steps if steps else 0.0
        print(f"DSPARK-CONFCUT: thr={thr} tau={(acc + steps) / max(steps, 1):.3f} mean rows={rows:.2f} over {steps} "
              f"steps; drafts per step {' '.join(f'{n}:{h}' for n, h in enumerate(hist) if h)}; per prompt {'; '.join(per)}")


def treetest(a) -> int:
    """branch_chains against chains built directly from known head logits and Markov biases, and tree_loop on a
    hand-made prompt whose taus are known."""
    import torch

    g = torch.Generator().manual_seed(0)
    vocab, block = 50, 5
    head = torch.randn(block, vocab, generator=g)
    table = torch.randn(vocab, vocab, generator=g) * 0.5  # bias(t) = table[t]
    ids = [7]
    logits = torch.empty(block, vocab)
    for i in range(block):  # forward_head: logits[i] = head[i] + bias(ids[i]), the greedy chain
        logits[i] = head[i] + table[ids[i]]
        ids.append(int(logits[i].argmax()))
    top, branches = branch_chains(logits, ids, lambda t: table[t], 3, 2)
    bad = 0
    for b in range(2):
        for r in range(1, 3):
            want = ids[1:b + 1] + [int((head[b] + table[ids[b]]).topk(3).indices[r])]
            for i in range(b + 1, block):
                want.append(int((head[i] + table[want[-1]]).argmax()))
            bad += branches[b * 2 + r - 1] != want
    # a prompt of 12 ids: drafts right for 2 then wrong; every rank-2 branch is right, so the one at the miss adds 2
    greedy = list(range(100, 112))
    drafts = [[greedy[j + 1 + i] if i < 2 and j + 1 + i < 12 else -1 for i in range(block)] for j in range(12)]
    alt = [[[greedy[j + 1 + i] if j + 1 + i < 12 else -1 for i in range(block)] for _ in range(3)] for j in range(12)]
    x = {"greedy": greedy, "drafts": drafts, "branches": alt}
    plain = tree_loop({"greedy": greedy, "drafts": drafts}, 4, 0, 1, 2)
    with_tree = tree_loop(x, 4, 3, 2, 2)  # branches at positions 0..2, so the miss at 2 has one
    ok = bad == 0 and plain == (3, 6, 0) and with_tree == (2, 8, 2)
    print(f"TREE-SELFTEST: {'PASS' if ok else 'FAIL'} branch_chains {4 - bad} of 4 branches equal the direct chains; "
          f"tree_loop plain {plain} (want (3, 6, 0)), tree {with_tree} (want (2, 8, 2))")
    return 0 if ok else 1


def tau(a) -> int:
    """The speculative loop at each k over accept's drafts. Committed through position c, the step drafts from
    p = c - 1 (the verify pass's hidden at p and its bonus id t(c)), takes the first k of the block, accepts the
    prefix m that equals greedy, and commits m + 1. greedy[j] is t(n + j) and drafts[j] is proposed from
    p = n - 1 + j, so it guesses greedy[j + 1:]."""
    r = json.loads(a.result.read_text())
    block, runs = r["block"], r["prompts"]
    lines, budget, per_prompt = [], [], {}
    problems = [f"{x['name']}: {len(x['drafts'])} draft blocks for {len(x['greedy'])} ids" for x in runs
                if len(x["drafts"]) != len(x["greedy"]) or any(len(d) != block for d in x["drafts"])]
    for k in a.k:
        if k > block:
            print(f"DSPARK-ACCEPT: k={k} not run: the release's draft proposes {block} ids per call "
                  f"(dspark_block_size)")
            continue
        steps = accepted = rejected = 0
        for x in runs:
            g, d = x["greedy"], x["drafts"]
            j = s0 = a0 = 0
            while j + k < len(g):
                m = next((i for i in range(k) if d[j][i] != g[j + 1 + i]), k)
                steps, accepted, rejected = steps + 1, accepted + m, rejected + (m < k)
                s0, a0 = s0 + 1, a0 + m
                j += m + 1
            per_prompt.setdefault(x["name"], []).append(f"{(a0 + s0) / s0:.2f}" if s0 else "-")
        t = (accepted + steps) / steps if steps else 0.0
        p = accepted / (accepted + rejected) if accepted + rejected else 0.0
        print(f"DSPARK-ACCEPT: k={k} tau={t:.2f} per-token={p:.3f} over {steps} steps")
        lines.append(f"k={k} {t:.2f}")
        budget.append(f"k={k} {t * 1000 / 700:.2f} ms")
    # where the drafts line up: the first draft against the id after the input (right) and the input itself
    first = [(x["drafts"][j][0], x["greedy"][j + 1], x["greedy"][j]) for x in runs for j in range(len(x["greedy"]) - 1)]
    right = sum(d == g for d, g, _ in first) / len(first) if first else 0.0
    echo = sum(d == g for d, _, g in first) / len(first) if first else 0.0
    if not lines:
        problems.append("no k at or under the block")
    detail = (f"{len(runs)} prompts, {sum(len(x['greedy']) for x in runs)} greedy ids, block {block}; tau "
              f"{', '.join(lines)}; per prompt (k={', '.join(str(k) for k in a.k if k <= block)}) "
              f"{'; '.join(n + ' ' + '/'.join(v) for n, v in per_prompt.items())}; 700 tok/s needs a step <= "
              f"{', '.join(budget)}; first draft = the next id {right:.3f}, = its input {echo:.3f}")
    if problems or not runs:
        print(f"DSPARK-ACCEPT: FAIL {problems[0] if problems else 'no prompts'}; {detail}")
        return 1
    print(f"DSPARK-ACCEPT: PASS {detail}")
    return 0


def routes(a) -> int:
    """How many distinct experts a k + 1 row verify pass routes to, per backbone layer, against its (k + 1) x top-k
    slots. The pass committed through greedy[j] runs greedy[j] and drafts[j][:k]; rows 0..m (m the accepted prefix)
    are greedy ids on the greedy prefix, so they route as accept's own decode forwards main[j..j+m] did. The rejected
    rows m+1..k were never run: `low` counts them as adding no expert, `high` as k - m rows of new ones, and `window`
    routes them as the greedy ids at those positions (main[j+m+1..j+k]). Steps follow tau's loop. Per EP rank (window
    rows): the busiest rank's slots and its distinct experts, each the max over the ranks. The draft layers: each forward_spec
    call's rows."""
    r, g = json.loads(a.result.read_text()), json.loads(a.routes.read_text())
    E, topk, k, world = g["experts"], g["topk"], a.k, a.world
    slots = (k + 1) * topk
    main_gates = [n for n in g["gates"] if not n.startswith("mtp.")]
    agg = {"low": [], "high": [], "window": [], "rank": [], "rank_slots": [], "draft": [], "draft_slots": []}
    for x in r["prompts"]:
        G, D, M = x["greedy"], x["drafts"], g["main"].get(x["name"], [])
        j = 0
        while j + k < len(M):
            m = next((i for i in range(k) if D[j][i] != G[j + 1 + i]), k)
            for n in main_gates:
                known = {e for i in range(m + 1) for row in M[j + i][n] for e in row}
                window = {e for i in range(k + 1) for row in M[j + i][n] for e in row}
                agg["low"].append(len(known))
                agg["high"].append(min(E, len(known) + (k - m) * topk))
                agg["window"].append(len(window))
                rows = [e for i in range(k + 1) for row in M[j + i][n] for e in row]
                agg["rank"].append(max(sum(1 for e in window if e * world // E == q) for q in range(world)))
                agg["rank_slots"].append(max(sum(1 for e in rows if e * world // E == q) for q in range(world)))
            j += m + 1
        for call in g["draft"].get(x["name"], []):
            for rows in call.values():
                agg["draft"].append(len({e for row in rows for e in row}))
                agg["draft_slots"].append(sum(len(row) for row in rows))  # a draft layer routes its own top-k (3)
    mean = lambda v: sum(v) / len(v) if v else 0.0
    if not agg["window"]:
        print("DSPARK-ROUTES: FAIL no verify steps in the routes")
        return 1
    w = mean(agg["window"])
    print(f"DSPARK-ROUTES: k={k} R={k + 1}, {len(main_gates)} backbone layers x {len(agg['window']) // len(main_gates)} "
          f"steps: {slots} slots route to {w:.1f} distinct experts (window; {mean(agg['low']):.1f} .. "
          f"{mean(agg['high']):.1f} with the rejected rows unknown) = {slots / w:.2f} slots per expert; the busiest of "
          f"{world} EP ranks {mean(agg['rank_slots']):.1f} slots -> {mean(agg['rank']):.1f} distinct (window); draft "
          f"layers "
          f"{mean(agg['draft_slots']):.0f} slots -> {mean(agg['draft']):.1f} distinct")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fetch")
    s.add_argument("--to", type=Path, required=True)
    s = sub.add_parser("prompt")
    s.add_argument("--tokenizer", type=Path, required=True, help="the snapshot's tokenizer.json")
    s.add_argument("--to", type=Path, required=True)
    s.add_argument("--n", type=int, default=64)
    s = sub.add_parser("convert")
    s.add_argument("--ref", type=Path, required=True)
    s.add_argument("--snapshot", type=Path, required=True)
    s.add_argument("--source-manifest", type=Path, default=Path(__file__).with_name("v41-source-manifest.json"),
                   help="trusted source size/SHA256 pins; defaults to the released V4.1 revision")
    s.add_argument("--hash-workers", type=int, default=4)
    s.add_argument("--disk-reserve-bytes", type=int, default=0, help="additional disk space to leave free during conversion")
    s.add_argument("--layers", type=int, required=True)
    s.add_argument("--to", type=Path, required=True)
    s.add_argument("--mtp", action="store_true", help="the DSpark draft layers (mtp.*) only")
    s.add_argument("--engram", action="store_true", help="the Engram layers below --layers too, tables included")
    s = sub.add_parser("run")
    for name in ("ref", "ckpt", "prompt", "mpk", "to"):
        s.add_argument(f"--{name}", type=Path, required=True)
    s.add_argument("--layers", type=int, required=True)
    s.add_argument("--engram", action="store_true", help="Engram on: a checkpoint converted with --engram")
    s.add_argument("--tokenizer", type=Path, help="the snapshot's tokenizer.json, for --engram's n-gram hash")
    s = sub.add_parser("indexcap")
    for name in ("ref", "ckpt", "prompt", "to"):
        s.add_argument(f"--{name}", type=Path, required=True)
    s.add_argument("--layers", type=int, required=True)
    s.add_argument("--layer", type=int, default=2, help="an index source layer of the cut")
    s = sub.add_parser("judge")
    s.add_argument("--result", type=Path, required=True)
    s.add_argument("--tol", type=float, required=True)
    s.add_argument("--label", default="")
    s = sub.add_parser("dspark")
    s.add_argument("--observations", type=Path, required=True, help="dspark_executor's steps.json")
    s.add_argument("--prompt", type=Path, required=True)
    s.add_argument("--base", type=Path, required=True, help="plain greedy MPK ids from the same prompt (JSON list)")
    s.add_argument("--reference", type=Path, help="run's result on those ids: named at a divergence")
    s = sub.add_parser("prompts")
    s.add_argument("--tokenizer", type=Path, required=True, help="the snapshot's tokenizer.json")
    s.add_argument("--to", type=Path, required=True)
    s.add_argument("--set", choices=("accept", "agent", "all"), default="accept")
    s.add_argument("--max-ids", type=int, help="drop the prompts longer than this")
    s = sub.add_parser("thinkcheck")
    s.add_argument("--tokenizer", type=Path, required=True, help="the snapshot's tokenizer.json")
    s.add_argument("--prompts", type=Path, required=True, help="prompts' or prompt's output")
    s = sub.add_parser("accept")
    for name in ("ref", "ckpt", "mtp", "prompts", "to"):
        s.add_argument(f"--{name}", type=Path, required=True)
    s.add_argument("--out", type=int, default=256)
    s.add_argument("--routes", type=Path, help="every gate's routed experts per decode forward and draft call")
    s.add_argument("--alts", type=int, default=1, help="top-N ids per draft position and rank 2..N branches")
    s.add_argument("--branch-depth", type=int, default=2, help="positions the branches start at: 0 .. D-1")
    s = sub.add_parser("tree")
    s.add_argument("--result", type=Path, required=True, help="accept's OUT, run with --alts")
    s.add_argument("--tree", nargs="+", default=["5,0,1", "4,1,1", "4,1,2", "4,2,2", "5,1,2"], help="K,B,L shapes")
    s.add_argument("--confidence", type=float, nargs="*", default=[], help="confidence-cut thresholds")
    sub.add_parser("treetest")
    s = sub.add_parser("tau")
    s.add_argument("--result", type=Path, required=True)
    s.add_argument("--k", type=int, nargs="+", default=[1, 2, 4, 5])
    s = sub.add_parser("engramcheck")
    for name in ("ref", "tokenizer", "prompt"):
        s.add_argument(f"--{name}", type=Path, required=True)
    s.add_argument("--layers", type=int, default=40, help="the cut: Engram layers below it")
    s = sub.add_parser("routes")
    s.add_argument("--result", type=Path, required=True, help="accept's OUT")
    s.add_argument("--routes", type=Path, required=True)
    s.add_argument("--k", type=int, default=5)
    s.add_argument("--world", type=int, default=MP, help="EP ranks: rank r holds experts [r E/world, (r+1) E/world)")
    a = p.parse_args(argv)
    commands = {"fetch": fetch, "prompt": prompt, "convert": convert, "run": run, "judge": judge, "dspark": dspark,
                "prompts": prompts, "accept": accept, "tau": tau, "routes": routes, "indexcap": indexcap,
                "tree": tree, "treetest": treetest, "thinkcheck": thinkcheck, "engramcheck": engramcheck}
    return commands[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
