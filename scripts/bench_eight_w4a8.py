"""Describe local rank views by default, or copy rank byte ranges with --copy.

Manifest mode reads only snapshot metadata during fetch. Each loader later preads
its selected payload ranges from that snapshot. Copy mode retains durable,
resumable sparse safetensors and can fetch ranges over HTTP.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REV = "1bae0e1088993b9b82de08f59de5be5a34e42170"
# The allreduce latency per world: 8 the NCCL p50 (docs/reports/alpha-measured-8xh200.md); 4 the NVSHMEM NVLS tile
# allreduce scripts/nvshmem-alpha.sh measures on the node, committed once measured (absent: alpha n/a at world 4).
ALPHA = {8: ROOT / "docs/reports/artifacts/alpha-measured-8xh200.json",
         4: ROOT / "docs/reports/artifacts/alpha-measured-4xh200.json"}
CHUNK = 8 * 1024 * 1024


def read_alpha(path, world=8):
    """(alpha_us, label) from an alpha report for `world` ranks: the 1x5120 bf16 (10,240 B) allreduce."""
    report = json.loads(path.read_text())
    alpha = float(report["alpha_us"])
    if report["world"] != world or report["payload_bytes"] != 10240 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError(f"alpha report must measure world {world}, payload 10240, positive finite alpha_us")
    nvshmem = "NVSHMEM" in report.get("method", "")
    return alpha, ("NVSHMEM alpha measured outside the megakernel" if nvshmem else "NCCL alpha estimate")


def row(name, ok, reason):
    print(f"{'OK' if ok else 'FAIL'} {name}: {reason}", flush=True)
    return ok


from superinfer.engine._manifest import ranges, read_tensor


LOCAL_DIR = os.environ.get("W4A8_LOCAL_DIR")  # a snapshot already on the node: read bytes, do not re-download
WHOLE_FILE_CAP = 256 * 1024 * 1024  # indexes and headers only; a weights shard must always come as a range


def request(url, lo=None, hi=None):
    """Bytes for `url`, from the local snapshot when one is configured, else over HTTP ranges."""
    if LOCAL_DIR:
        name = url.rsplit("/", 1)[-1]
        if not name or "/" in name or name in (".", ".."):
            raise ValueError(f"unsafe checkpoint filename {name!r}")
        path = os.path.join(LOCAL_DIR, name)
        with open(path, "rb") as fh:
            if lo is None:
                data = fh.read(WHOLE_FILE_CAP + 1)
                if len(data) > WHOLE_FILE_CAP:
                    raise ValueError(f"{name} is not an index; refusing a whole-file read of a weights shard")
                return data
            fh.seek(lo)
            data = fh.read(hi - lo)
        if len(data) != hi - lo:
            raise ValueError(f"short local read from {name}")
        return data
    headers = {"User-Agent": "superinfer-eight/1"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    if lo is not None:
        headers["Range"] = f"bytes={lo}-{hi - 1}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
        if lo is not None:
            content_range = response.headers.get("Content-Range", "")
            if response.status != 206 or not content_range.startswith(f"bytes {lo}-{hi - 1}/"):
                raise ValueError("endpoint ignored or changed requested byte range; refusing full download")
        data = response.read((hi - lo + 1) if lo is not None else 32 * 1024 * 1024)
    if lo is not None and len(data) != hi - lo:
        raise ValueError("short or oversized HTTP range response")
    return data


def refuse_cache_inside_snapshot(model):
    """--model inside W4A8_LOCAL_DIR doubled the snapshot on the node (476 GB -> 968 GB): refuse it."""
    if LOCAL_DIR:
        snapshot, cache = Path(LOCAL_DIR).resolve(), Path(model).resolve()
        if cache == snapshot or snapshot in cache.parents:
            raise ValueError(f"--model {model} is inside W4A8_LOCAL_DIR {LOCAL_DIR}; give the rank cache its own directory")


def safe_name(name):
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("unsafe checkpoint filename")
    return name


def rank_manifest(headers, source_dir, cache, rank, experts, world=8):
    """Describe a rank from headers alone; does not read or create payloads."""
    from superinfer.mpk.builders.tp_shard import rank_slice
    from superinfer.mpk.builders.weights import _WIDTH, release_index

    allowed = release_index().tensors
    manifest = {"rank": rank, "world": world, "headers": {}, "tensors": {}}
    total = 0
    for name, (raw, header) in headers.items():
        source = str((Path(source_dir) / name).resolve())
        manifest["headers"][name] = str((cache / (name + ".header")).resolve())
        for tensor, entry in header.items():
            canonical = tensor.removeprefix("model.")
            if canonical not in allowed or canonical.startswith("mtp."):
                continue
            shape = entry["shape"]
            sl = rank_slice(tensor, shape, rank, world, experts)
            if sl is None:
                continue
            width = _WIDTH[entry["dtype"]]
            if entry["data_offsets"][1] - entry["data_offsets"][0] != math.prod(shape) * width:
                raise ValueError(f"invalid stored shape for {tensor}")
            manifest["tensors"][tensor] = dict(entry, source=source, data_start=len(raw),
                                                slice=[[s.start, s.stop] for s in sl])
            total += sum(hi - lo for lo, hi in ranges(shape, sl, width))
    return manifest, total


def fetch(root, cut, ranks=None, verify_release=False, no_copy=True, world=8):
    from superinfer.mpk.builders.tp_shard import rank_slice
    from superinfer.mpk.builders.weights import _WIDTH

    ranks = range(world) if ranks is None else ranks
    if no_copy and not LOCAL_DIR:
        raise ValueError("--no-copy requires W4A8_LOCAL_DIR pointing to the local snapshot")
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    base = f"{endpoint}/{REPO}/resolve/{REV}"
    cache = root / REV
    cache.mkdir(parents=True, exist_ok=True)
    # Metadata is shared. Manifest mode leaves every payload in the source snapshot.
    for name in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"):
        path = cache / name
        if not path.exists():
            data = request(f"{base}/{name}")
            json.loads(data)
            path.write_bytes(data)
    index = json.loads((cache / "model.safetensors.index.json").read_text())
    names = list(dict.fromkeys(index["weight_map"].values()))
    headers = {}
    for name in names:
        safe_name(name)
        path = cache / (name + ".header")
        if not path.exists():
            prefix = request(f"{base}/{name}", 0, 8)
            length = struct.unpack("<Q", prefix)[0]
            if not 0 < length < 32 * 1024 * 1024:
                raise ValueError("invalid safetensors header length")
            raw = request(f"{base}/{name}", 8, 8 + length)
            json.loads(raw)
            path.write_bytes(prefix + raw)
        raw = path.read_bytes()
        headers[name] = (raw, json.loads(raw[8:]))
    from superinfer.mpk.builders.weights import release_index
    allowed = release_index().tensors
    if verify_release:
        actual = {name.removeprefix("model."): entry for _, header in headers.values()
                  for name, entry in header.items() if name != "__metadata__"}
        for name, tensor in allowed.items():
            if name.startswith("mtp."):
                continue
            entry = actual.get(name)
            if entry is None or tuple(entry["shape"]) != tensor.shape or entry["dtype"] != tensor.dtype:
                raise ValueError(f"release header differs from pinned byte plan: {name}")
    config = json.loads((cache / "config.json").read_text())
    experts = config.get("text_config", config).get("n_routed_experts", cut["plan"].derived["n_routed_experts"][0])
    for rank in ranks:
        dest = cache / f"rank-{rank}"
        dest.mkdir(exist_ok=True)
        for name in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"):
            shutil.copyfile(cache / name, dest / name)
        if no_copy:
            manifest, total = rank_manifest(headers, LOCAL_DIR, cache, rank, experts, world)
            for entry in manifest["tensors"].values():
                if not Path(entry["source"]).is_file():
                    raise ValueError(f"missing manifest source: {entry['source']}")
            path = cache / f"rank-{rank}.manifest.json"
            raw = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
            path.write_text(raw)
            link = dest / "manifest.json"
            if link.is_symlink():
                link.unlink()
            # scripts/stored_rank_cache.py's contiguous copy of the strided slices, while it matches this manifest
            stored = cache / f"rank-{rank}.stored.manifest.json"
            if stored.is_file():
                from superinfer.mpk.builders.tp_shard import moe_layout
                want = {"layout": moe_layout(), "world": world, "from_sha256": hashlib.sha256(raw.encode()).hexdigest()}
                if json.loads(stored.read_text()).get("stored") == want:
                    path = stored
            link.symlink_to(Path("..") / path.name)
            print(f"MANIFEST rank {rank}: {path.stat().st_size} B; payload reads/load={total} B", flush=True)
            continue
        (dest / "manifest.json").unlink(missing_ok=True)
        journal = dest / "completed.jsonl"
        completed = set()
        if journal.exists():
            for line in journal.read_text().splitlines():
                try:
                    completed.add(tuple(json.loads(line)))
                except json.JSONDecodeError:
                    pass  # an interrupted final journal append is retried
        total = done = 0
        selected = []
        for name, (raw, header) in headers.items():
            path = dest / name
            if not path.exists():
                completed = {key for key in completed if key[0] != name}
                with path.open("wb") as file:
                    file.write(raw)
                    end = max(e["data_offsets"][1] for n, e in header.items() if n != "__metadata__")
                    file.truncate(len(raw) + end)
            for tensor, entry in header.items():
                if tensor.removeprefix("model.") not in allowed or tensor.removeprefix("model.").startswith("mtp."):
                    continue
                # Fetch the complete serving shard, including replicated tensors. The
                # ownership analysis TSV deliberately has different replication rules.
                shape = entry["shape"]
                sl = rank_slice(tensor, shape, rank, world, experts)
                if sl is None:
                    continue
                width = _WIDTH[entry["dtype"]]
                if entry["data_offsets"][1] - entry["data_offsets"][0] != math.prod(shape) * width:
                    raise ValueError(f"invalid stored shape for {tensor}")
                for lo, hi in ranges(shape, sl, width):
                    lo += len(raw) + entry["data_offsets"][0]
                    hi += len(raw) + entry["data_offsets"][0]
                    for start in range(lo, hi, CHUNK):
                        stop = min(start + CHUNK, hi)
                        key = (name, start, stop)
                        total += stop - start
                        if key in completed:
                            done += stop - start
                        else:
                            selected.append(key)
        print(f"FETCH rank {rank} before: {done}/{total} B", flush=True)
        # Rewrite valid entries before appending, so an interrupted final line
        # cannot swallow the next completion record on resume.
        journal.write_text("".join(json.dumps(key) + "\n" for key in sorted(completed)))
        with journal.open("a") as log:
            for name, lo, hi in selected:
                data = request(f"{base}/{name}", lo, hi)
                with (dest / name).open("r+b") as file:
                    file.seek(lo)
                    file.write(data)
                    file.flush()
                    os.fsync(file.fileno())
                log.write(json.dumps([name, lo, hi]) + "\n")
                log.flush()
                os.fsync(log.fileno())
                done += hi - lo
        print(f"FETCH rank {rank} after: {done}/{total} B", flush=True)
    return cache / "rank-0"


def cpu_fixture(model, no_copy, world=8):
    """Execute all `world` (8 or 4) CPU ranks, without pretending CPU timing predicts a device run.

    Uses the existing REPORT fields; timing fields are null in this untimed equivalence check.
    """
    import torch
    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.adapters.mirage import single_card as sc
    from superinfer.mpk.builders import weights
    from superinfer.mpk.builders.bind import bind_runtime
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

    torch.set_num_threads(1)
    index = weights.open_checkpoint(LOCAL_DIR)
    cfg = index.config
    protocol = sc.Protocol(prompt=2, out=2, warmup=0, reps=2)
    plan = build_v41_graph(cfg, seq_len=protocol.prompt, max_new=protocol.out)
    cut = {"plan": plan}
    model = fetch(model, cut, no_copy=no_copy, world=world)
    runtime = bind_runtime(plan, device="cpu", world=world, config=cfg,
                           weights=weights.map_parameters(index, plan),
                           max_batch_size=1, max_model_len=4)
    from superinfer.mpk.builders.tp_shard import rank_tensor
    for rank, rt in enumerate(runtime.ranks):
        def take(name, dtype, shape, data):
            if name not in rt.weights.entries and name not in rt.weights.scale_of:
                return
            part = rank_tensor(name, dtype, shape, data, rank, world,
                               plan.derived["n_routed_experts"][0])
            rt.load_weight(name, dtype, tuple(part.shape), memoryview(part.view(torch.uint8).numpy()))
        load_checkpoint(model.parent / f"rank-{rank}", sliced_loader(rt, plan, rank, world) if no_copy else take)
    outputs = []
    for _ in range(protocol.reps):
        row = runtime.prefill(0, [1, 2])
        ids = [int(row.argmax())]
        ids.append(int(runtime.decode([0], [ids[-1]], [2])[0].argmax()))
        runtime.free(0)
        outputs.append(ids)
    reps = [sc.stats([(0, -1)], protocol.prompt, protocol.out) for _ in outputs]
    alpha = sc.ALPHA_US if world == 8 else None  # the measured alpha is 8-rank; world 4 has none
    collectives = len(runtime.shards[0].allreduces)
    report = dict(protocol=sc.asdict(protocol), engine=sc.ENGINE, runtime="cpu", dtype=plan.dtype,
                  weights=plan.weights, model=str(Path(LOCAL_DIR).resolve()), fixture=cfg.get("fixture"),
                  device="cpu", commit=sc._commit(), **sc.report_metrics(reps, protocol),
                  peak_hbm_bytes=None, torch_peak_bytes=None, first_ids=outputs[0],
                  out_lengths=list(map(len, outputs)), deterministic=all(o == outputs[0] for o in outputs),
                  drift=[], drift_details=[], out_of_vocab=[], load_s=None, warmup_s=None,
                  world=world, cut=sc.LAYOUTS[world], collectives_per_token=collectives, alpha_us=alpha,
                  collective_ms_per_token=None if alpha is None else round(collectives * alpha / 1e3, 4),
                  collective_share_of_itl=None, measured_on="cpu", device_fields=list(sc.DEVICE_FIELDS))
    runtime.close()
    print("REPORT " + json.dumps(report, sort_keys=True))
    if world != 8 and not report["deterministic"]:
        raise ValueError(f"world {world} CPU ranks are not deterministic: {outputs}")
    layout = "" if world == 8 else f" ({world}, {world}, {world}), {world} CPU ranks, ids {outputs[0]}"
    print(f"BENCH-eight-W4A8: PASS dry-run planning only{layout}; device timing, determinism and fabric UNMEASURED")
    return 0


def hardware(out, dry, world=8):
    if dry:
        for name, requirement in (("cards", f"exactly {world} visible"), ("sm90", "all compute capability 9.0"),
                                  ("HBM", "each >=140000000000 B"), ("fabric", f"all {world * (world - 1)} peer links NVLink"),
                                  ("mpirun", "executable present")):
            row(name, True, f"dry-run requirement only, UNMEASURED: {requirement}")
        return True
    good = True
    try:
        import torch
        count = torch.cuda.device_count()
        good &= row("cards", count == world, f"{count} visible, require exactly {world}")
        caps = [torch.cuda.get_device_capability(i) for i in range(count)]
        good &= row("sm90", count == world and all(c == (9, 0) for c in caps), str(caps))
        memory = [torch.cuda.get_device_properties(i).total_memory for i in range(count)]
        good &= row("HBM", count == world and all(m >= 140_000_000_000 for m in memory), f"{memory} B; minimum 140 GB")
    except Exception as exc:
        for name in ("cards", "sm90", "HBM"):
            row(name, False, str(exc))
        good = False
    try:
        topo = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True, stderr=subprocess.STDOUT)
        (out / "topology.txt").write_text(topo)
        peers = [line.split()[1:world + 1] for line in topo.splitlines() if re.match(r"^GPU\d+\s", line.strip())]
        linked = len(peers) == world and all(len(p) == world and all(v == "X" if i == j else bool(re.fullmatch(r"NV\d+", v))
                     for j, v in enumerate(p)) for i, p in enumerate(peers))
        good &= row("fabric", linked, "all-to-all NVLink required; see topology.txt")
    except Exception as exc:
        row("fabric", False, str(exc))
        good = False
    launcher = shutil.which("mpirun")
    good &= row("mpirun", launcher is not None, f"found {launcher}" if launcher else "mpirun missing from PATH")
    return good


def sliced_loader(runtime, plan, rank, world):
    """Consumer for manifest bytes: the reader has already applied the TP cut."""
    def take(name, dtype, shape, data):
        if name in runtime.weights.entries or name in runtime.weights.scale_of:
            runtime.load_weight(name, dtype, shape, data)
    return take


def worker(argv):
    # MPI creates each worker before importing torch/native code. Capture even a
    # native abort in the rank's stdout/stderr file, inherited by subprocesses.
    rank = int(next(os.environ[k] for k in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK") if k in os.environ))
    out = Path(os.environ["W4A8_EIGHT_LOGS"])
    with (out / f"rank-{rank}.stdout").open("a", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        from superinfer.mpk.adapters.mirage import single_card as sc
        model = Path(os.environ["W4A8_EIGHT_MODEL_ROOT"]) / f"rank-{rank}"
        if (model / "manifest.json").is_file():
            sc.rank_loader = sliced_loader
        return sc.bench_rank(argv)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-fixture", action="store_true", help="untimed --world-rank CPU equivalence run on W4A8_LOCAL_DIR")
    parser.add_argument("--dry-run", action="store_true", help="CPU plans only; no downloads, GPU or MPI")
    parser.add_argument("--fetch-only", action="store_true", help="fetch rank slices without a GPU/MPI launch")
    parser.add_argument("--rank", type=int, choices=range(8), help="fetch only this rank (requires --fetch-only)")
    parser.add_argument("--world", type=int, choices=(4, 8), default=8,
                        help="ranks in the (N, N, N) cut; each world reads its own alpha report (ALPHA)")
    parser.add_argument("--model", type=Path, default=Path("/workspace/w4a8-eight"), help="resumable rank cache directory")
    parser.add_argument("--alpha-report", type=Path, help="default: the --world's report in ALPHA")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-copy", dest="no_copy", action="store_true", default=True)
    mode.add_argument("--copy", dest="no_copy", action="store_false")
    args = parser.parse_args(argv)
    if args.rank is not None and not args.fetch_only:
        parser.error("--rank requires --fetch-only")
    if args.rank is not None and args.rank >= args.world:
        parser.error(f"--rank {args.rank} is outside --world {args.world}")
    if args.fetch_only and args.dry_run:
        parser.error("--fetch-only and --dry-run are mutually exclusive")
    engram_host = os.environ.get("W4A8_ENGRAM_HOST", "") == "1"
    if engram_host and os.environ.get("W4A8_DROP_ENGRAM", "") == "1":
        parser.error("W4A8_ENGRAM_HOST=1 runs Engram from host memory, W4A8_DROP_ENGRAM=1 drops it: set one")
    if engram_host and args.world != 4:
        parser.error("W4A8_ENGRAM_HOST=1 is staged for --world 4 (the four stage)")
    if args.cpu_fixture:
        if not LOCAL_DIR or args.fetch_only or args.dry_run or args.rank is not None:
            parser.error("--cpu-fixture requires W4A8_LOCAL_DIR and cannot combine with fetch/dry-run/rank")
        return cpu_fixture(args.model, args.no_copy, args.world)
    from superinfer.mpk.adapters.mirage import diagnostic
    from superinfer.mpk.adapters.mirage import single_card as sc
    from superinfer.mpk.builders.tp_shard import rank_bytes
    from superinfer.mpk.builders.weights import release_index
    world = args.world
    alpha_report = args.alpha_report or ALPHA[world]
    # never inherited across worlds; world 4's report exists once scripts/nvshmem-alpha.sh has measured it
    alpha, alpha_label = (None, None) if args.alpha_report is None and not alpha_report.exists() else \
        read_alpha(alpha_report, world)
    sha = sc._commit()[:7]  # packaged source has no .git: SOURCE_REVISION first, as the REPORT commit
    from datetime import datetime, timezone
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path(os.environ.get("RUNS", ROOT / "lab/runs")) / f"bench-eight-w4a8-{stamp}-{sha}"
    out.mkdir(parents=True)
    (out / "report.jsonl").touch()
    (out / "topology.txt").write_text("UNMEASURED: device query has not completed\n")
    for rank in range(world):
        (out / f"rank-{rank}.stdout").write_text("UNMEASURED: rank has not launched\n")
    os.environ["W4A8_EIGHT_LOGS"] = str(out.resolve())
    if os.geteuid() == 0:
        os.environ.setdefault("OMPI_ALLOW_RUN_AS_ROOT", "1")
        os.environ.setdefault("OMPI_ALLOW_RUN_AS_ROOT_CONFIRM", "1")
    print(f"LOGS {out}", flush=True)
    with (out / "console.txt").open("a", buffering=1) as console:
        class Tee:
            def write(self, text):
                sys.__stdout__.write(text)
                console.write(text)
            def flush(self):
                sys.__stdout__.flush()
                console.flush()
        with contextlib.redirect_stdout(Tee()):
            print(f"TMPDIR={os.environ.get('TMPDIR', '')}")
            print(f"FETCH route: HF_ENDPOINT={os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}; "
                  f"HTTPS_PROXY={'set (used by urllib)' if os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') else 'unset'}")
            print(f"ALPHA {alpha} us from {alpha_report}; {alpha_label}, not measured Mirage time" if alpha else
                  f"ALPHA n/a: no {world}-rank allreduce measured ({alpha_report} absent: scripts/nvshmem-alpha.sh on "
                  "the node writes it); the 8-rank alpha is not inherited")
            print("PROTOCOL " + json.dumps(sc.asdict(sc.PROTOCOL), sort_keys=True))
            machine = hardware(out, args.dry_run or args.fetch_only, world)
            try:
                cut = sc.target_plan(world, sc.PROTOCOL, alpha=alpha)
            except Exception as exc:
                row("plan", False, str(exc))
                raise
            diag = diagnostic.describe(release_index().config)  # W4A8_DIAG_*: non-faithful, never evidence
            valid = cut["collectives"] == [2 * cut["layers"] + 1] * world and cut["plan"].weights == "w4a8"
            row("plan", valid, f"world={world} weights={cut['plan'].weights} collectives/token={cut['collectives']}")
            if engram_host:
                from superinfer.mpk.adapters.mirage.engram_host import accounting_lines, table_bytes

                for line in accounting_lines(table_bytes(cut["config"], weights=cut["plan"].weights), world=world):
                    print(line)
                print(f"ENGRAM-HOST each of {world} ranks maps the unsharded tables of W4A8_LOCAL_DIR "
                      f"({LOCAL_DIR or 'unset'}) with engram_host.map_host_tables(register=True): one page-cache copy "
                      "per node, read zero-copy by the gather")
            from superinfer.mpk.adapters.mirage import wire
            resolved = {"weights": cut["plan"].weights, "collectives": cut["collectives"],
                        "dropped_engram_layers": cut["plan"].dropped_engram_layers,
                        "unmodeled": cut["plan"].unmodeled,
                        "ops": [[{"op": op.name, "kernel": kernel, "weights": op.weights, "layer": op.layer, "task": str(op.task)}
                                 for op, kernel, _ in wire.resolve(p)] for p in cut["plans"]],
                        "resolved_op_count": [len(wire.resolve(p)) for p in cut["plans"]],
                        "task_count": None,
                        "task_count_scope": "Native counts require compilation; retained task_graph JSON on device"}
            (out / "plan.json").write_text(json.dumps(resolved, indent=2, default=str))
            (out / "collectives.txt").write_text(json.dumps(cut["collectives"]) + "\n")
            index = release_index()
            tensors = [(n, t.dtype, t.shape) for n, t in index.tensors.items()]
            for rank in range(world):
                total = rank_bytes(tensors, rank, world, cut["plan"].derived["n_routed_experts"][0])
                print(f"SHARD rank {rank}: {total} B; before=UNMEASURED after=UNMEASURED" if args.dry_run else
                      f"SHARD rank {rank}: planned {total} B")
            if args.dry_run:
                (out / "topology.txt").write_text("UNMEASURED: dry-run, no device queries\n")
                for rank in range(world):
                    (out / f"rank-{rank}.stdout").write_text("UNMEASURED: dry-run, no MPI launch\n")
                (out / "report.jsonl").touch()
                layout = "eight" if world == 8 else "four"
                print(f"COMMAND bench --layout {layout} --model <rank-cache>/rank-0 --prompt 2048 --out 256 --warmup 100 --reps 3")
                print("BENCH-eight-W4A8: PASS dry-run planning only; device timing, determinism and fabric UNMEASURED"
                      + (f"; DIAG {diag}" if diag else ""))
                return 0
            if args.fetch_only:
                refuse_cache_inside_snapshot(args.model)
                fetch(args.model, cut, [args.rank] if args.rank is not None else None, no_copy=args.no_copy, world=world)
                print("BENCH-eight-W4A8: PASS fetch-only; device benchmark UNMEASURED")
                return 0
            if not machine or not valid:
                raise ValueError("machine/plan preflight failed")
            if cut["engram_refusal"]:
                raise ValueError(cut["engram_refusal"])
            if engram_host:
                import inspect

                from superinfer.mpk.builders.bind import bind_runtime
                if not LOCAL_DIR:
                    raise ValueError("W4A8_ENGRAM_HOST=1 maps the tables from the snapshot: export W4A8_LOCAL_DIR")
                from superinfer.mpk.adapters.mirage import engram_host as eh
                if not {"host_tables", "extra_meta"} <= set(inspect.signature(bind_runtime).parameters) \
                        or not hasattr(eh, "token_table"):
                    raise ValueError("W4A8_ENGRAM_HOST=1: bind_runtime takes no host_tables/extra_meta or engram_host "
                                     "has no token_table, so the tables and the token lut cannot reach wire_plan")
            Path("/workspace/tmp").mkdir(parents=True, exist_ok=True)
            refuse_cache_inside_snapshot(args.model)
            model = fetch(args.model, cut, verify_release=True, no_copy=args.no_copy, world=world)
            os.environ["W4A8_EIGHT_MODEL_ROOT"] = str(model.parent.resolve())
            # Preserve the existing bench's output verbatim in its own log; only
            # this wrapper emits a verdict to the supervisor's stdout.
            with (out / "bench.stdout").open("w", buffering=1) as bench_log, contextlib.redirect_stdout(bench_log):
                rc = sc.bench(["--layout", "eight" if world == 8 else "four", "--model", str(model), "--report", str(out / "report.jsonl"),
                               "--prompt", os.environ.get("BENCH_PROMPT", "2048"), "--out", os.environ.get("BENCH_OUT", "256"), "--warmup", os.environ.get("BENCH_WARMUP", "100"),
                               "--reps", os.environ.get("BENCH_REPS", "3")],
                              alpha=alpha if world == 8 else None,
                              alpha_four=None if world == 8 or alpha is None else
                              dict(alpha_us=alpha, source=str(alpha_report.relative_to(ROOT)
                                                              if alpha_report.is_relative_to(ROOT) else alpha_report),
                                   label=alpha_label))
            counts = [None] * world
            for graph in out.glob("mpk-v41-*/task_graph_rank*.json"):
                rank = int(re.search(r"rank(\d+)\.json$", graph.name)[1])
                counts[rank] = len(json.loads(graph.read_text())["all_tasks"])
            resolved["task_count"] = counts
            resolved["task_count_scope"] = "Compiled native task graph counts; null means compilation did not reach graph output"
            (out / "plan.json").write_text(json.dumps(resolved, indent=2, default=str))
            if rc:
                raise ValueError(f"{world}-layout bench failed; see bench.stdout and rank stdout")
            report = json.loads((out / "report.jsonl").read_text().splitlines()[-1])
            metrics = report["rank_metrics"]
            if len(metrics) != world:
                raise ValueError("missing rank metrics")
            spread = max(r["itl_p50_ms"] for r in metrics) - min(r["itl_p50_ms"] for r in metrics)
            share = (f"{report['collective_ms'] / report['itl_p50_ms']:.6%} ({alpha_label})"
                     if report["collective_ms"] is not None else f"n/a (no {world}-rank alpha measured)")
            print(f"BENCH-eight-W4A8: PASS {sc.summary(report)}; rank ITL p50 spread {spread:.6f} ms; "
                  f"collective share of ITL {share}; "
                  f"dropped Engram layers {list(cut['plan'].dropped_engram_layers)}" + (f"; DIAG {diag}" if diag else ""))
            return 0


def main():
    if sys.argv[1:2] == ["worker"]:
        return worker(sys.argv[2:])
    import signal
    def interrupted(signum, frame):
        raise InterruptedError(f"signal {signum}")
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, interrupted)
    try:
        return run()
    except BaseException as exc:
        if isinstance(exc, SystemExit) and exc.code == 0:
            return 0
        line = f"BENCH-eight-W4A8: FAIL {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else 'interrupted'}"
        print(line, flush=True)
        if os.environ.get("W4A8_EIGHT_LOGS"):
            with (Path(os.environ["W4A8_EIGHT_LOGS"]) / "console.txt").open("a") as log:
                log.write(line + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
