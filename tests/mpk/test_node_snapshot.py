"""Public source/conversion CLIs; tiny 48-shard source, external converter boundary, no GPU."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def fixture(root: Path) -> tuple[Path, Path, Path]:
    source = root / "source"
    source.mkdir()
    shards = {}
    names = {}
    for number in range(1, 49):
        name = f"model-{number:05d}-of-00048.safetensors"
        header = json.dumps({f"layers.{number}.weight": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}).encode()
        raw = struct.pack("<Q", len(header)) + header + bytes([number])
        (source / name).write_bytes(raw)
        shards[name] = {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        names[f"layers.{number}.weight"] = name
    index = json.dumps({"weight_map": names, "metadata": {"total_size": 48}}).encode()
    (source / "model.safetensors.index.json").write_bytes(index)
    manifest = root / "trusted-source.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": 1,
                "repo": "fixture/v41",
                "revision": "1" * 40,
                "index": {"name": "model.safetensors.index.json", "size": len(index), "sha256": hashlib.sha256(index).hexdigest()},
                "shards": shards,
            }
        )
    )
    ref = root / "ref"
    ref.mkdir()
    (ref / "config.json").write_text('{"n_routed_experts": 384}')
    (ref / "convert.py").write_text("""import json,os,struct
from pathlib import Path
safe_open = None
mapping = {}
def main(src, out, mp, dtype):
    out=Path(out)
    marker=Path(os.environ["CONVERTER_MARKER"])
    with marker.open("a") as stream: stream.write(str(Path(src).resolve())+"\\n")
    mode=os.environ.get("CONVERTER_MODE", "ok")
    if mode=="fail": raise RuntimeError("converter fixture failed")
    for rank in range(mp - (mode=="missing-rank")):
        raw=json.dumps({"weight":{"dtype":"F4","shape":[8],"data_offsets":[0,4]}}).encode()
        (out/f"model{rank}-mp{mp}.safetensors").write_bytes(struct.pack("<Q",len(raw))+raw+b"\\x00"*4)
    if mode=="truncate":
        p=out/"model0-mp4.safetensors"; p.write_bytes(p.read_bytes()[:-1])
""")
    return source, manifest, ref


def invoke(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], cwd=ROOT, env={**os.environ, **(env or {})}, capture_output=True, text=True, timeout=30)


def test_snapshot_hashes_missing_changed_and_foreign_cache(tmp_path: Path) -> None:
    source, manifest, _ = fixture(tmp_path)
    args = ("-I", "scripts/node_snapshot.py", "--snapshot", str(source), "--manifest", str(manifest), "--workers", "2")
    first = invoke(*args)
    assert first.returncode == 0 and "hashed 48 shards/" in first.stdout, first.stdout + first.stderr
    second = invoke(*args)
    assert second.returncode == 0 and "hashed 0 shards/0 bytes" in second.stdout, second.stdout + second.stderr
    path = source / "model-00001-of-00048.safetensors"
    original = path.read_bytes()
    path.write_bytes(original[:-1] + b"x")  # same apparent size is not integrity
    bad = invoke(*args)
    assert bad.returncode != 0 and "SHA256 mismatch" in bad.stdout
    path.write_bytes(original)
    again = invoke(*args)
    assert again.returncode == 0 and "hashed 1 shards/" in again.stdout
    cache = source / ".superinfer-source-validation.json"
    data = json.loads(cache.read_text())
    data["identity"]["boot_id"] = "another-node"
    cache.write_text(json.dumps(data))
    foreign = invoke(*args)
    assert foreign.returncode == 0 and "hashed 48 shards/" in foreign.stdout
    cache.unlink()
    missing_stamp = invoke(*args)
    assert missing_stamp.returncode == 0 and "hashed 48 shards/" in missing_stamp.stdout
    path.unlink()
    assert invoke(*args).returncode != 0
    path.write_bytes(original[:-1])
    assert "size mismatch" in invoke(*args).stdout


def test_conversion_validates_before_reuse_and_preserves_old_generation(tmp_path: Path) -> None:
    source, manifest, ref = fixture(tmp_path)
    target = tmp_path / "ckpt-L40"
    marker = tmp_path / "converter-called"
    args = (
        "-I",
        "scripts/node_reference.py",
        "convert",
        "--ref",
        str(ref),
        "--snapshot",
        str(source),
        "--source-manifest",
        str(manifest),
        "--to",
        str(target),
        "--layers",
        "40",
    )
    env = {"CONVERTER_MARKER": str(marker)}
    missing = [source / f"model-{n:05d}-of-00048.safetensors" for n in (1, 14)]
    saved = [path.read_bytes() for path in missing]
    for path in missing:
        path.unlink()
    incomplete = invoke(*args, env=env)
    assert incomplete.returncode != 0 and not marker.exists() and not target.exists()
    for path, raw in zip(missing, saved, strict=True):
        path.write_bytes(raw)
    disk_full = invoke(*args, "--disk-reserve-bytes", str(2**63), env=env)
    assert disk_full.returncode != 0 and "additional bytes" in disk_full.stderr and not marker.exists()
    valid = invoke(*args, env=env)
    assert valid.returncode == 0 and "CONVERT:" in valid.stdout, valid.stdout + valid.stderr
    original_stamp = (target / "stamp.json").read_bytes()
    assert json.loads(original_stamp)["source"]["shard_count"] == 48
    reuse = invoke(*args, env=env)
    assert reuse.returncode == 0 and "already holds" in reuse.stdout, reuse.stdout + reuse.stderr
    assert len(marker.read_text().splitlines()) == 1
    missing[0].unlink()
    assert invoke(*args, env=env).returncode != 0  # stamp never bypasses source validation
    assert len(marker.read_text().splitlines()) == 1
    missing[0].write_bytes(saved[0])
    for mode in ("fail", "missing-rank", "truncate"):
        # Source's changed identity invalidates the old stamp; failed replacement leaves it intact.
        result = invoke(*args, env={**env, "CONVERTER_MODE": mode})
        assert result.returncode != 0, (mode, result.stdout, result.stderr)
        assert (target / "stamp.json").read_bytes() == original_stamp
    replaced = invoke(*args, env=env)
    assert replaced.returncode == 0 and "previous checkpoint retained" in replaced.stdout, replaced.stdout + replaced.stderr
    old_generations = [p for p in tmp_path.glob(".ckpt-L40.generation-*/stamp.json") if p.read_bytes() == original_stamp]
    assert len(old_generations) == 1
    assert all((target / "src" / path.name).resolve() == path.resolve() for path in missing)
    assert "already holds" in invoke(*args, env=env).stdout
    # A legacy stamp or missing output cannot bless reuse even with the same complete source.
    (target / "stamp.json").write_text('{"rev":"legacy"}')
    assert "CONVERT:" in invoke(*args, env=env).stdout
    (target / "model3-mp4.safetensors").unlink()
    assert "CONVERT:" in invoke(*args, env=env).stdout
    # MTP has exactly the same source validation and publication rules.
    mtp = list(args)
    mtp[mtp.index("--to") + 1] = str(tmp_path / "ckpt-mtp")
    assert invoke(*mtp, "--mtp", env=env).returncode == 0
    assert "already holds" in invoke(*mtp, "--mtp", env=env).stdout
    spec = json.loads(manifest.read_text())
    spec["revision"] = "2" * 40
    manifest.write_text(json.dumps(spec))
    changed_revision = invoke(*args, env=env)
    assert changed_revision.returncode == 0 and "CONVERT:" in changed_revision.stdout
    relocated = tmp_path / "source-relocated"
    shutil.copytree(source, relocated)
    relocated_args = list(args)
    relocated_args[relocated_args.index("--snapshot") + 1] = str(relocated)
    moved = invoke(*relocated_args, env=env)
    assert moved.returncode == 0 and "CONVERT:" in moved.stdout, moved.stdout + moved.stderr
    assert (target / "src" / missing[0].name).resolve() == relocated / missing[0].name
