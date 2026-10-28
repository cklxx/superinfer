"""The (4, 4, 4) cut on the eight-card harness (`--world 4`): planned and fetched on the CPU, its alpha n/a, never
inherited from the 8-rank measurement (docs/reports/world4.md). No GPU, monkeypatches or rentals."""
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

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


def test_world_4_dry_run_plans_81_collectives_on_4_ranks_with_alpha_n_a(tmp_path):
    done = invoke(tmp_path, "--dry-run", "--world", "4")
    verdict(done, "PASS")
    assert "collectives/token=[81, 81, 81, 81]" in done.stdout
    assert "OK cards: dry-run requirement only, UNMEASURED: exactly 4 visible" in done.stdout
    assert "all 12 peer links NVLink" in done.stdout
    assert "71.27 GiB on the device (max rank; min 71.27 GiB)" in done.stdout
    assert re.search(r"^ALPHA n/a: no 4-rank allreduce measured", done.stdout, re.M)
    assert "DRY collective time: 81 x alpha n/a" in done.stdout
    assert "34.68" not in done.stdout  # the 8-rank alpha is not inherited anywhere in the output
    assert "the tables must stay in host memory" in done.stdout  # 91.56 GiB of Engram rows per rank do not fit
    assert len(re.findall(r"^SHARD rank \d: \d+ B;", done.stdout, re.M)) == 4
    logdir = Path(re.search(r"^LOGS (.+)$", done.stdout, re.M)[1])
    assert json.loads((logdir / "collectives.txt").read_text()) == [81] * 4
    assert sorted(p.name for p in logdir.glob("rank-*.stdout")) == [f"rank-{r}.stdout" for r in range(4)]


@pytest.mark.parametrize("args", [("--world", "2"), ("--fetch-only", "--rank", "4", "--world", "4"),
                                  ("--cpu-fixture", "--world", "4")])
def test_bad_world_arguments(tmp_path, args):
    verdict(invoke(tmp_path, *args, extra={"W4A8_LOCAL_DIR": str(tmp_path)}), "FAIL")


def test_world_4_device_run_without_4_cards_fails_before_any_download(tmp_path):
    done = invoke(tmp_path, "--world", "4", "--model", tmp_path / "model",
                  extra={"CUDA_VISIBLE_DEVICES": "", "HF_ENDPOINT": "http://127.0.0.1:1"})
    verdict(done, "FAIL")
    assert "FAIL cards: 0 visible, require exactly 4" in done.stdout
    assert done.stdout.splitlines()[-1] == "BENCH-eight-W4A8: FAIL ValueError: machine/plan preflight failed"
    assert "FETCH rank" not in done.stdout and not (tmp_path / "model").exists()


def test_world_4_manifest_cuts_heads_by_4_and_every_experts_columns(tmp_path):
    names = [("embed.weight", [16, 8]), ("model.head.weight", [16, 8]), ("layers.0.attn.wo_b.weight", [8, 16]),
             ("layers.0.ffn.experts.0.w1.weight", [8, 8]), ("layers.0.ffn.experts.100.w1.weight", [8, 8])]
    header, payload = {}, b""
    for name, shape in names:
        data = bytes([len(header) + 1]) * (shape[0] * shape[1] * 2)
        header[name] = dict(dtype="BF16", shape=shape, data_offsets=[len(payload), len(payload) + len(data)])
        payload += data
    raw = json.dumps(header).encode()
    src = tmp_path / "snapshot"
    src.mkdir()
    (src / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (src / name).write_text("{}")
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "model.safetensors" for n, _ in names}}))
    done = invoke(tmp_path, "--fetch-only", "--rank", "1", "--world", "4", "--model", tmp_path / "cache",
                  extra={"W4A8_LOCAL_DIR": str(src), "HF_ENDPOINT": "http://127.0.0.1:1"})
    verdict(done, "PASS")
    manifest = json.loads(next((tmp_path / "cache").glob("*/rank-1.manifest.json")).read_text())
    assert manifest["rank"] == 1 and manifest["world"] == 4
    cut = {name: entry["slice"] for name, entry in manifest["tensors"].items()}
    # rank 1 of 4, the default tp layout: head rows [4, 8), wo_b columns [4, 8), embedding whole, and rows [2, 4) of
    # every expert's w1 (8 rows over 4 ranks), expert 0 and expert 100 alike
    assert cut == {"embed.weight": [[0, 16], [0, 8]], "model.head.weight": [[4, 8], [0, 8]],
                   "layers.0.attn.wo_b.weight": [[0, 8], [4, 8]],
                   "layers.0.ffn.experts.0.w1.weight": [[2, 4], [0, 8]],
                   "layers.0.ffn.experts.100.w1.weight": [[2, 4], [0, 8]]}


def test_world_4_plans_a_chunked_prefill_of_8_rows_and_refuses_more(tmp_path):
    done = invoke(tmp_path, "--dry-run", "--world", "4", extra={"W4A8_PREFILL_ROWS": "8"})
    verdict(done, "PASS")
    assert ("PREFILL 8 tokens per pass (W4A8_PREFILL_ROWS): a 2048-token prompt in 256 iterations, "
            "decode one token per pass") in done.stdout.splitlines()
    assert "collectives/token=[81, 81, 81, 81]" in done.stdout  # rows add no collective: each allreduce carries R rows
    done = invoke(tmp_path, "--dry-run", "--world", "4", extra={"W4A8_PREFILL_ROWS": "9"})
    verdict(done, "FAIL")
    assert "W4A8_PREFILL_ROWS='9': 1..8 tokens per pass" in done.stdout.splitlines()[-1]
