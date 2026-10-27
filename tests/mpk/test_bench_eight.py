"""Black-box acceptance of the node harness; no GPU, monkeypatches or rentals."""
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/bench-eight-w4a8.sh"


def invoke(tmp_path, *args, extra=None):
    env = dict(os.environ, PY=sys.executable, RUNS=str(tmp_path / "runs"))
    env.pop("W4A8_EIGHT_LOGS", None)
    env.pop("W4A8_EIGHT_MODEL_ROOT", None)
    env.update(extra or {})
    return subprocess.run([str(SCRIPT), *map(str, args)], cwd=ROOT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)


def verdict(done, status):
    lines = [s for s in done.stdout.splitlines() if s.startswith("BENCH-eight-W4A8:")]
    assert len(lines) == 1, done.stdout
    assert done.stdout.splitlines()[-1] == lines[0]
    assert lines[0].startswith(f"BENCH-eight-W4A8: {status} "), done.stdout
    assert done.returncode == (0 if status == "PASS" else 1)


def test_dry_run(tmp_path):
    done = invoke(tmp_path, "--dry-run")
    verdict(done, "PASS")
    assert "dry-run planning only" in done.stdout
    assert "TMPDIR=/data/tmp" in done.stdout
    for name in ("cards", "sm90", "HBM", "fabric", "mpirun", "plan"):
        assert f"OK {name}:" in done.stdout
    assert '"prompt": 2048' in done.stdout and '"warmup": 100' in done.stdout
    assert '"out": 256' in done.stdout and '"reps": 3' in done.stdout
    sizes = re.findall(r"SHARD rank (\d): (\d+) B;", done.stdout)
    assert len(sizes) == 8
    assert int(sizes[0][1]) == 64_776_101_632
    assert max(int(n) for _, n in sizes) == 64_776_101_896
    assert "collectives/token=[81, 81, 81, 81, 81, 81, 81, 81]" in done.stdout
    logdir = Path(re.search(r"^LOGS (.+)$", done.stdout, re.M)[1])
    assert logdir.is_dir()
    contents = [p.read_text() for p in logdir.iterdir() if p.is_file()]
    assert any("UNMEASURED: dry-run, no device queries" in text for text in contents)
    assert sum("UNMEASURED: dry-run, no MPI launch" in text for text in contents) == 8
    assert any(done.stdout.splitlines()[-1] in text for text in contents)


@pytest.mark.parametrize("args", [("--wat",), ("--rank", "8"), ("--rank", "0"),
                                  ("--dry-run", "--fetch-only")])
def test_bad_arguments(tmp_path, args):
    verdict(invoke(tmp_path, *args), "FAIL")


@pytest.mark.parametrize("value", [0, -1, "NaN"])
def test_invalid_alpha(tmp_path, value):
    path = tmp_path / "alpha.json"
    path.write_text(json.dumps(dict(alpha_us=value, world=8, payload_bytes=10240)))
    verdict(invoke(tmp_path, "--dry-run", "--alpha-report", path), "FAIL")


def test_alpha_from_json_and_proxy(tmp_path):
    path = tmp_path / "alpha.json"
    path.write_text(json.dumps(dict(alpha_us=12.5, world=8, payload_bytes=10240)))
    done = invoke(tmp_path, "--dry-run", "--alpha-report", path,
                  extra={"HF_ENDPOINT": "https://example.invalid", "HTTPS_PROXY": "http://secret@invalid"})
    verdict(done, "PASS")
    assert "ALPHA 12.5 us" in done.stdout and "1.012" in done.stdout
    assert "HF_ENDPOINT=https://example.invalid" in done.stdout
    assert "HTTPS_PROXY=set" in done.stdout and "secret" not in done.stdout


def release_files():
    """A tiny release-shaped checkpoint, {filename: bytes}, and its payload offset; one expert belongs to another rank."""
    tensors = [("embed.weight", [16, 8]), ("model.head.weight", [16, 8]),
               ("layers.0.attn.wo_b.weight", [8, 16]),
               ("layers.0.ffn.experts.0.w1.weight", [2, 8]),
               ("layers.0.ffn.experts.100.w1.weight", [2, 8])]
    header = {}
    payload = b""
    for name, shape in tensors:
        data = bytes([len(header) + 1]) * (shape[0] * shape[1] * 2)
        header[name] = dict(dtype="BF16", shape=shape, data_offsets=[len(payload), len(payload) + len(data)])
        payload += data
    raw = json.dumps(header).encode()
    blob = struct.pack("<Q", len(raw)) + raw + payload
    files = {"config.json": b"{}", "tokenizer.json": b"{}", "tokenizer_config.json": b"{}",
             "model.safetensors.index.json": json.dumps({"weight_map": {n: "model.safetensors" for n, _ in tensors}}).encode(),
             "model.safetensors": blob}
    return files, 8 + len(raw)


@pytest.fixture
def endpoint():
    # A tiny release-shaped HTTP endpoint. Record actual transfer ranges and serve
    # sparse tensor bytes; deliberately include an expert belonging to another rank.
    files, payload_base = release_files()
    state = {"ranges": [], "ignore": False, "short": False, "payload_base": payload_base}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            data = files[self.path.rsplit("/", 1)[-1]]
            span = self.headers.get("Range")
            if span and not state["ignore"]:
                lo, hi = map(int, span.removeprefix("bytes=").split("-"))
                state["ranges"].append((lo, hi + 1))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
                self.end_headers()
                selected = data[lo:hi + 1]
                if state["short"] and lo >= state["payload_base"]:
                    selected = selected[:-1]
                self.wfile.write(selected)
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def fetch_args(tmp_path):
    return ("--copy", "--fetch-only", "--rank", "0", "--model", tmp_path / "model")


def test_rank_fetch_is_selective_and_resumable(tmp_path, endpoint):
    url, state = endpoint
    done = invoke(tmp_path, *fetch_args(tmp_path), extra={"HF_ENDPOINT": url, "NO_PROXY": "127.0.0.1"})
    verdict(done, "PASS")
    # Embedding replicated (256), head rows (32), wo_b columns (32), expert 0
    # (32). Expert 100 and all other ranks transfer zero payload bytes.
    assert "FETCH rank 0 before: 0/352 B" in done.stdout
    assert "FETCH rank 0 after: 352/352 B" in done.stdout
    assert sum(hi - lo for lo, hi in state["ranges"] if lo >= state["payload_base"]) == 352
    state["ranges"].clear()
    again = invoke(tmp_path, *fetch_args(tmp_path), extra={"HF_ENDPOINT": url, "NO_PROXY": "127.0.0.1"})
    verdict(again, "PASS")
    assert "before: 352/352 B" in again.stdout
    assert state["ranges"] == []


@pytest.mark.parametrize("problem", ["ignore", "short"])
def test_range_failures_never_pass(tmp_path, endpoint, problem):
    url, state = endpoint
    state[problem] = True
    done = invoke(tmp_path, *fetch_args(tmp_path), extra={"HF_ENDPOINT": url, "NO_PROXY": "127.0.0.1"})
    verdict(done, "FAIL")
    assert "range" in done.stdout.lower()
    state[problem] = False
    repaired = invoke(tmp_path, *fetch_args(tmp_path), extra={"HF_ENDPOINT": url, "NO_PROXY": "127.0.0.1"})
    verdict(repaired, "PASS")
    assert "after: 352/352 B" in repaired.stdout


def test_no_cards_fails_before_download(tmp_path):
    done = invoke(tmp_path, extra={"CUDA_VISIBLE_DEVICES": "", "HF_ENDPOINT": "http://127.0.0.1:1"})
    verdict(done, "FAIL")
    assert "FAIL cards:" in done.stdout
    assert "FAIL sm90:" in done.stdout
    assert "FAIL HBM:" in done.stdout
    assert "FETCH rank 0 before:" not in done.stdout
    logdir = Path(re.search(r"^LOGS (.+)$", done.stdout, re.M)[1])
    assert any(done.stdout.splitlines()[-1] in p.read_text() for p in logdir.iterdir() if p.is_file())


def snapshot(tmp_path):
    src = tmp_path / "snapshot"
    src.mkdir()
    for name, data in release_files()[0].items():
        (src / name).write_bytes(data)
    return src


def rank_bytes(model_dir):
    """What the rank loader takes: rank_tensor of every tensor load_checkpoint hands it."""
    import torch

    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.builders.tp_shard import rank_tensor

    got = {}

    def take(name, dtype, shape, data):
        part = rank_tensor(name.removeprefix("model."), dtype, shape, data, 0, 8, 384)
        if part is not None:
            got[name] = part.contiguous().view(torch.uint8).numpy().tobytes()
    load_checkpoint(model_dir, take)
    return got


def test_local_snapshot_is_described_by_a_manifest_and_serves_the_same_rank_bytes(tmp_path, endpoint):
    url, _ = endpoint
    # --copy is the reference route: it materialises the rank shards the sparse fetch is measured on.
    fetched = invoke(tmp_path, "--fetch-only", "--copy", "--rank", "0", "--model", tmp_path / "http",
                     extra={"HF_ENDPOINT": url, "NO_PROXY": "127.0.0.1"})
    verdict(fetched, "PASS")
    src = snapshot(tmp_path)
    described = invoke(tmp_path, "--fetch-only", "--rank", "0", "--model", tmp_path / "described",
                       extra={"W4A8_LOCAL_DIR": str(src), "HF_ENDPOINT": "http://127.0.0.1:1"})
    verdict(described, "PASS")
    # The snapshot is described, never copied: the endpoint points at a closed port, so any payload
    # read would fail, and the rank directory must hold no shard.
    assert "MANIFEST rank 0:" in described.stdout and "payload reads/load=" in described.stdout
    assert "FETCH rank 0 after" not in described.stdout
    rank0 = next((tmp_path / "described").glob("*/rank-0"))
    assert not list(rank0.glob("*.safetensors"))
    manifest = rank0 / "manifest.json"
    assert manifest.is_symlink()
    data = json.loads(manifest.read_text())
    assert data["rank"] == 0 and data["world"] == 8 and data["tensors"]
    assert all(Path(entry["source"]).is_file() for entry in data["tensors"].values())
    assert all(Path(entry["source"]).is_relative_to(src.resolve()) for entry in data["tensors"].values())
    journal = [json.loads(line) for line in (rank0 / "completed.jsonl").read_text().splitlines()]
    assert journal and all(len(key) == 3 for key in journal)
    # Same bytes the sparse HTTP fetch hands the same rank.
    served = int(re.search(r"payload reads/load=(\d+) B", described.stdout).group(1))
    reference = rank_bytes(next((tmp_path / "http").glob("*/rank-0")))
    assert served == sum(len(value) for value in reference.values())


def test_rank_cache_inside_the_snapshot_is_refused(tmp_path):
    src = snapshot(tmp_path)
    done = invoke(tmp_path, "--fetch-only", "--rank", "0", "--model", src / "cache",
                  extra={"W4A8_LOCAL_DIR": str(src)})
    verdict(done, "FAIL")
    assert "inside W4A8_LOCAL_DIR" in done.stdout
    assert not (src / "cache").exists()


def test_a_whole_file_read_of_a_weights_sized_file_is_refused(tmp_path):
    src = snapshot(tmp_path)
    with (src / "config.json").open("wb") as f:  # sparse: 257 MiB that occupy no disk
        f.truncate(257 * 1024 * 1024)
    done = invoke(tmp_path, "--fetch-only", "--rank", "0", "--model", tmp_path / "cache",
                  extra={"W4A8_LOCAL_DIR": str(src)})
    verdict(done, "FAIL")
    assert "refusing a whole-file read" in done.stdout


def test_the_wall_clock_cap_ends_the_run_with_a_verdict(tmp_path):
    done = invoke(tmp_path, "--dry-run", extra={"LAUNCH_CAP_MIN": "0.02"})  # 1.2 s; the dry run takes ~5 s
    assert done.returncode == 124  # timeout's own code: the cap, not the run, ended it
    assert done.stdout.splitlines()[-1] == "BENCH-eight-W4A8: FAIL InterruptedError: signal 15"
