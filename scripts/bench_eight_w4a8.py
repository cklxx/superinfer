"""Fetch only each serving rank's byte ranges, then run the existing eight-layout bench.

Sparse safetensors retain original headers/shapes: the existing rank loader takes the
same slices as the downloader. Holes are never uploaded. Each rank has its own directory;
no complete release is downloaded. Completed chunks are durable and resumable.
"""
from __future__ import annotations

import argparse
import contextlib
import itertools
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
ALPHA = ROOT / "docs/reports/artifacts/alpha-measured-8xh200.json"
CHUNK = 8 * 1024 * 1024


def read_alpha(path):
    report = json.loads(path.read_text())
    alpha = float(report["alpha_us"])
    if report["world"] != 8 or report["payload_bytes"] != 10240 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha report must measure world 8, payload 10240, positive finite alpha_us")
    return alpha


def row(name, ok, reason):
    print(f"{'OK' if ok else 'FAIL'} {name}: {reason}", flush=True)
    return ok


def ranges(shape, cut, width):
    """Contiguous byte intervals of a rectangular rank slice, without allocating tensors."""
    if cut is None:
        return
    pivot = len(shape) - 1
    while pivot > 0 and cut[pivot].start == 0 and cut[pivot].stop == shape[pivot]:
        pivot -= 1
    stride = math.prod(shape[pivot + 1:]) * width
    strides = [math.prod(shape[i + 1:]) for i in range(pivot)]
    for coords in itertools.product(*(range(s.start, s.stop) for s in cut[:pivot])):
        base = sum(c * s for c, s in zip(coords, strides)) * width
        yield base + cut[pivot].start * stride, base + cut[pivot].stop * stride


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


def fetch(root, cut, ranks=range(8), verify_release=False):
    from superinfer.mpk.builders.tp_shard import rank_slice
    from superinfer.mpk.builders.weights import _WIDTH

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    base = f"{endpoint}/{REPO}/resolve/{REV}"
    cache = root / REV
    cache.mkdir(parents=True, exist_ok=True)
    # Only metadata is shared; tensor payloads are fetched independently for each rank.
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
    experts = cut["plan"].derived["n_routed_experts"][0]
    for rank in ranks:
        dest = cache / f"rank-{rank}"
        dest.mkdir(exist_ok=True)
        for name in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"):
            shutil.copyfile(cache / name, dest / name)
        if LOCAL_DIR:
            # The rank loader reads only its slices (rank_tensor) out of an mmap, and a sparse rank file keeps the
            # source's header and offsets, so the source shard itself serves the same bytes: link, never copy.
            for name in headers:
                link = dest / name
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(Path(LOCAL_DIR).resolve() / name)
            print(f"LINK rank {rank}: {len(headers)} shards -> {LOCAL_DIR}; 0 B copied", flush=True)
            continue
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
                sl = rank_slice(tensor, shape, rank, 8, experts)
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


def hardware(out, dry):
    if dry:
        for name, requirement in (("cards", "exactly 8 visible"), ("sm90", "all compute capability 9.0"),
                                  ("HBM", "each >=140000000000 B"), ("fabric", "all 56 peer links NVLink"),
                                  ("mpirun", "executable present")):
            row(name, True, f"dry-run requirement only, UNMEASURED: {requirement}")
        return True
    good = True
    try:
        import torch
        count = torch.cuda.device_count()
        good &= row("cards", count == 8, f"{count} visible, require exactly 8")
        caps = [torch.cuda.get_device_capability(i) for i in range(count)]
        good &= row("sm90", count == 8 and all(c == (9, 0) for c in caps), str(caps))
        memory = [torch.cuda.get_device_properties(i).total_memory for i in range(count)]
        good &= row("HBM", count == 8 and all(m >= 140_000_000_000 for m in memory), f"{memory} B; minimum 140 GB")
    except Exception as exc:
        for name in ("cards", "sm90", "HBM"):
            row(name, False, str(exc))
        good = False
    try:
        topo = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True, stderr=subprocess.STDOUT)
        (out / "topology.txt").write_text(topo)
        peers = [line.split()[1:9] for line in topo.splitlines() if re.match(r"^GPU[0-7]\s", line.strip())]
        linked = len(peers) == 8 and all(len(p) == 8 and all(v == "X" if i == j else bool(re.fullmatch(r"NV\d+", v))
                     for j, v in enumerate(p)) for i, p in enumerate(peers))
        good &= row("fabric", linked, "all-to-all NVLink required; see topology.txt")
    except Exception as exc:
        row("fabric", False, str(exc))
        good = False
    launcher = shutil.which("mpirun")
    good &= row("mpirun", launcher is not None, f"found {launcher}" if launcher else "mpirun missing from PATH")
    return good


def worker(argv):
    # MPI creates each worker before importing torch/native code. Capture even a
    # native abort in the rank's stdout/stderr file, inherited by subprocesses.
    rank = int(next(os.environ[k] for k in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK") if k in os.environ))
    out = Path(os.environ["W4A8_EIGHT_LOGS"])
    with (out / f"rank-{rank}.stdout").open("a", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        from superinfer.mpk.adapters.mirage.single_card import bench_rank
        return bench_rank(argv)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="CPU plans only; no downloads, GPU or MPI")
    parser.add_argument("--fetch-only", action="store_true", help="fetch rank slices without a GPU/MPI launch")
    parser.add_argument("--rank", type=int, choices=range(8), help="fetch only this rank (requires --fetch-only)")
    parser.add_argument("--model", type=Path, default=Path("/workspace/w4a8-eight"), help="resumable rank cache directory")
    parser.add_argument("--alpha-report", type=Path, default=ALPHA)
    args = parser.parse_args(argv)
    if args.rank is not None and not args.fetch_only:
        parser.error("--rank requires --fetch-only")
    if args.fetch_only and args.dry_run:
        parser.error("--fetch-only and --dry-run are mutually exclusive")
    from superinfer.mpk.adapters.mirage import single_card as sc
    from superinfer.mpk.builders.tp_shard import rank_bytes
    from superinfer.mpk.builders.weights import release_index
    alpha = read_alpha(args.alpha_report)
    sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    from datetime import datetime, timezone
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path(os.environ.get("RUNS", ROOT / "lab/runs")) / f"bench-eight-w4a8-{stamp}-{sha}"
    out.mkdir(parents=True)
    (out / "report.jsonl").touch()
    (out / "topology.txt").write_text("UNMEASURED: device query has not completed\n")
    for rank in range(8):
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
            print("TMPDIR=/workspace/tmp")
            print(f"FETCH route: HF_ENDPOINT={os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}; "
                  f"HTTPS_PROXY={'set (used by urllib)' if os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') else 'unset'}")
            print(f"ALPHA {alpha} us from {args.alpha_report}; NCCL estimate, not measured Mirage time")
            print("PROTOCOL " + json.dumps(sc.asdict(sc.PROTOCOL), sort_keys=True))
            machine = hardware(out, args.dry_run or args.fetch_only)
            try:
                cut = sc.target_plan(8, sc.PROTOCOL, alpha=alpha)
            except Exception as exc:
                row("plan", False, str(exc))
                raise
            valid = cut["collectives"] == [81] * 8 and cut["plan"].weights == "w4a8"
            row("plan", valid, f"world=8 weights={cut['plan'].weights} collectives/token={cut['collectives']}")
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
            for rank in range(8):
                total = rank_bytes(tensors, rank, 8, cut["plan"].derived["n_routed_experts"][0])
                print(f"SHARD rank {rank}: {total} B; before=UNMEASURED after=UNMEASURED" if args.dry_run else
                      f"SHARD rank {rank}: planned {total} B")
            if args.dry_run:
                (out / "topology.txt").write_text("UNMEASURED: dry-run, no device queries\n")
                for rank in range(8):
                    (out / f"rank-{rank}.stdout").write_text("UNMEASURED: dry-run, no MPI launch\n")
                (out / "report.jsonl").touch()
                print("COMMAND bench --layout eight --model <rank-cache>/rank-0 --prompt 2048 --out 256 --warmup 100 --reps 3")
                print("BENCH-eight-W4A8: PASS dry-run planning only; device timing, determinism and fabric UNMEASURED")
                return 0
            if args.fetch_only:
                refuse_cache_inside_snapshot(args.model)
                fetch(args.model, cut, [args.rank] if args.rank is not None else range(8))
                print("BENCH-eight-W4A8: PASS fetch-only; device benchmark UNMEASURED")
                return 0
            if not machine or not valid:
                raise ValueError("machine/plan preflight failed")
            if cut["engram_refusal"]:
                raise ValueError(cut["engram_refusal"])
            Path("/workspace/tmp").mkdir(parents=True, exist_ok=True)
            refuse_cache_inside_snapshot(args.model)
            model = fetch(args.model, cut, verify_release=True)
            os.environ["W4A8_EIGHT_MODEL_ROOT"] = str(model.parent.resolve())
            # Preserve the existing bench's output verbatim in its own log; only
            # this wrapper emits a verdict to the supervisor's stdout.
            with (out / "bench.stdout").open("w", buffering=1) as bench_log, contextlib.redirect_stdout(bench_log):
                rc = sc.bench(["--layout", "eight", "--model", str(model), "--report", str(out / "report.jsonl"),
                               "--prompt", "2048", "--out", "256", "--warmup", "100", "--reps", "3"], alpha=alpha)
            counts = [None] * 8
            for graph in out.glob("mpk-v41-*/task_graph_rank*.json"):
                rank = int(re.search(r"rank(\d+)\.json$", graph.name)[1])
                counts[rank] = len(json.loads(graph.read_text())["all_tasks"])
            resolved["task_count"] = counts
            resolved["task_count_scope"] = "Compiled native task graph counts; null means compilation did not reach graph output"
            (out / "plan.json").write_text(json.dumps(resolved, indent=2, default=str))
            if rc:
                raise ValueError("eight-layout bench failed; see bench.stdout and rank stdout")
            report = json.loads((out / "report.jsonl").read_text().splitlines()[-1])
            metrics = report["rank_metrics"]
            if len(metrics) != 8:
                raise ValueError("missing rank metrics")
            spread = max(r["itl_p50_ms"] for r in metrics) - min(r["itl_p50_ms"] for r in metrics)
            share = report["collective_ms"] / report["itl_p50_ms"]
            print(f"BENCH-eight-W4A8: PASS {sc.summary(report)}; rank ITL p50 spread {spread:.6f} ms; "
                  f"collective share of ITL {share:.6%} (NCCL alpha estimate); "
                  f"dropped Engram layers {list(cut['plan'].dropped_engram_layers)}")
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
