#!/usr/bin/env python3
"""MPK world-4 tokens against DeepSeek's own reference implementation, the `inference/` directory of the release
repo at the pinned revision (model.py, tilelang kernels, convert.py). scripts/node-reference-check.sh drives it:

    fetch   --to REF                         the reference files, each checked against its pinned sha256
    prompt  --tokenizer T --to F [--n 64]    the fixed text, tokenized (BOS first; the paragraph repeats up to n
                                             ids), as a JSON list of ids
    convert --ref REF --snapshot S --layers N --to DIR
            the release convert.py, MP=4, over the snapshot's tensors that an N-layer, Engram-free, MTP-free,
            vision-free model loads (N=40: the whole backbone); the other tensors are never read
    run     --ref REF --ckpt DIR --layers N --prompt F --mpk F --to OUT    (under torchrun, one process per rank)
            the reference model, cut the same way, prefills the prompt in one forward, then is fed MPK's output
            ids one at a time (teacher forcing): for every step, its fp32 top-5 and where MPK's token stands in it
    judge   --result OUT --tol X [--label L] the one verdict line
    dspark  --observations STEPS --prompt F --base F [--reference OUT]
            a DSpark run (dspark_executor's steps.json): its ids must equal plain greedy MPK's exactly, as speculation
            must never change the output, and every step must commit the matching draft prefix plus one; with the
            acceptance rate and tokens per step of each k

The cut matches the MPK side: W4A8_DIAG_LAYERS=N plans layers 0..N-1, and W4A8_DROP_ENGRAM=1 drops Engram there,
as engram_layer_ids=[] does here. MPK reports ids only (its argmax runs in the kernel), so agreement is measured on
the reference's logits: a step agrees when MPK's id is the reference's argmax, and is a near tie when the reference
ranks it lower but within `tol` of its top logit. PASS: every step agrees or is a near tie.
"""

import argparse
import hashlib
import json
import os
import sys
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


def prompt(a) -> int:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(a.tokenizer))
    cfg = json.loads((a.tokenizer.parent / "tokenizer_config.json").read_text())
    bos = tok.token_to_id(cfg["bos_token"]["content"])
    text = tok.encode(" " + TEXT, add_special_tokens=False).ids  # one paragraph is ~90 ids; a long prompt repeats it
    ids = [bos] + tok.encode(TEXT, add_special_tokens=False).ids
    while len(ids) < a.n:
        ids += text
    a.to.write_text(json.dumps(ids[: a.n]) + "\n")
    print(f"prompt: {a.n} ids (BOS {bos} first) in {a.to}: {tok.decode(ids[: min(a.n, 64)])!r}...")
    return 0


def cut_config(cfg: dict, layers: int, max_seq_len: int = SEQ_ALIGN) -> dict:
    """The release config.json cut to `layers` backbone layers, with no Engram, MTP/DSpark or vision. compress_ratios
    and the source layer lists are indexed by layer id, so they stay as they are."""
    return {**cfg, "n_layers": layers, "n_mtp_layers": 0, "dspark_block_size": 0, "dspark_target_layer_ids": [],
            "engram_layer_ids": [], "vision_n_layers": 0, "max_batch_size": 1, "max_seq_len": max_seq_len,
            "temperature": 0.0}


def wanted(name: str, layers: int) -> bool:
    """The checkpoint tensors the cut model loads (gate.bias_vl, the routing bias of image tokens, exists only with
    vision)."""
    parts = name.removeprefix("model.").split(".")
    if parts[0] == "layers":
        return int(parts[1]) < layers and parts[2] != "engram" and parts[-1] != "bias_vl"
    return parts[0] in ("embed", "head", "norm")


def convert(a) -> int:
    stamp = {"rev": REV, "layers": a.layers, "mp": MP, "convert.py": FILES["convert.py"]}
    if (a.to / "stamp.json").exists() and json.loads((a.to / "stamp.json").read_text()) == stamp:
        print(f"convert: {a.to} already holds the {a.layers}-layer MP={MP} shards")
        return 0
    sys.path.insert(0, str(a.ref))
    import convert as release

    # convert.py reads every *.safetensors of a directory (and checks the index when there is one): give it the
    # snapshot's shards without the index, and a safe_open whose keys() leaves out what the cut model does not load
    src = a.to / "src"
    src.mkdir(parents=True, exist_ok=True)
    for shard in sorted(a.snapshot.glob("*.safetensors")):
        link = src / shard.name
        if not link.exists():
            link.symlink_to(shard.resolve())
    full_open = release.safe_open

    @contextmanager
    def cut_open(path, framework, device):
        with full_open(path, framework=framework, device=device) as f:
            keys = [k for k in f.keys() if wanted(k, a.layers)]
            yield argparse.Namespace(keys=lambda: keys, get_tensor=f.get_tensor)

    release.safe_open = cut_open
    try:
        release.main(str(src), str(a.to), MP, "fp4")
    finally:
        release.safe_open = full_open
    (a.to / "stamp.json").write_text(json.dumps(stamp) + "\n")
    print(f"convert: {a.layers}-layer MP={MP} shards in {a.to}")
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
    args = release.ModelArgs(**cut_config(json.loads((a.ref / "config.json").read_text()), a.layers, length))
    with torch.device("cuda"):
        model = release.Transformer(args)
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
    s.add_argument("--layers", type=int, required=True)
    s.add_argument("--to", type=Path, required=True)
    s = sub.add_parser("run")
    for name in ("ref", "ckpt", "prompt", "mpk", "to"):
        s.add_argument(f"--{name}", type=Path, required=True)
    s.add_argument("--layers", type=int, required=True)
    s = sub.add_parser("judge")
    s.add_argument("--result", type=Path, required=True)
    s.add_argument("--tol", type=float, required=True)
    s.add_argument("--label", default="")
    s = sub.add_parser("dspark")
    s.add_argument("--observations", type=Path, required=True, help="dspark_executor's steps.json")
    s.add_argument("--prompt", type=Path, required=True)
    s.add_argument("--base", type=Path, required=True, help="plain greedy MPK ids from the same prompt (JSON list)")
    s.add_argument("--reference", type=Path, help="run's result on those ids: named at a divergence")
    a = p.parse_args(argv)
    commands = {"fetch": fetch, "prompt": prompt, "convert": convert, "run": run, "judge": judge, "dspark": dspark}
    return commands[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
