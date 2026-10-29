"""Validate a pinned model snapshot before conversion/reuse; no torch or CUDA required.

Hash shards with bounded workers once per node boot, then reuse only unchanged file
fingerprints. The cache is local integrity bookkeeping, not an untrusted attestation.
--manifest explicitly selects another trusted manifest (default: pinned V4.1 release).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import stat
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_MANIFEST = Path(__file__).with_name("v41-source-manifest.json")


def fingerprint(path: Path) -> dict[str, int]:
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"not a regular source file: {path}")
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns, "inode": info.st_ino, "dev": info.st_dev}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def load_manifest(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    data = json.loads(raw)
    if data.get("schema") != 1 or not re.fullmatch(r"[0-9a-f]{40}", data.get("revision", "")) or not data.get("repo"):
        raise ValueError("invalid source manifest schema/revision/repo")
    if not isinstance(data.get("shards"), dict) or not data["shards"]:
        raise ValueError("source manifest has no shards")
    index = data["index"]
    names = [index["name"], *data["shards"]]
    if len(names) != len(set(names)) or any(Path(name).name != name or name in ("", ".", "..") for name in names):
        raise ValueError("source manifest names must be distinct basenames")
    for entry in [index, *data["shards"].values()]:
        if type(entry["size"]) is not int or entry["size"] <= 0 or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
            raise ValueError("invalid source manifest size/SHA256")
    return data, hashlib.sha256(raw).hexdigest()


def validate(snapshot: Path, manifest: Path = DEFAULT_MANIFEST, workers: int = 4) -> dict:
    if not 1 <= workers <= 16:
        raise ValueError("hash workers must be 1..16")
    started = time.monotonic()
    spec, manifest_sha = load_manifest(manifest)
    root = snapshot.resolve(strict=True)
    cache = root / ".superinfer-source-validation.json"
    node = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if not node:
        raise ValueError("cannot establish node boot identity")
    identity = {"manifest_sha256": manifest_sha, "boot_id": node, "root": str(root)}
    with (root / ".superinfer-source-validation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            previous = json.loads(cache.read_text())
        except (FileNotFoundError, ValueError):
            previous = {}
        if not isinstance(previous, dict) or previous.get("identity") != identity:
            previous = {}
        entries = {spec["index"]["name"]: spec["index"], **spec["shards"]}
        # All names and sizes must exist before reading any payload or invoking conversion.
        before = {name: fingerprint(root / name) for name in entries}
        for name, want in entries.items():
            if before[name]["size"] != want["size"]:
                raise ValueError(f"source size mismatch {name}: {before[name]['size']} != {want['size']}")
        old = previous.get("files", {})
        if not isinstance(old, dict):
            old = {}
        todo = [name for name, want in entries.items() if old.get(name) != {"fingerprint": before[name], "sha256": want["sha256"]}]

        def check(name: str) -> None:
            got = digest(root / name)
            if fingerprint(root / name) != before[name]:
                raise ValueError(f"source changed while hashing: {name}")
            if got != entries[name]["sha256"]:
                raise ValueError(f"source SHA256 mismatch {name}: {got} != {entries[name]['sha256']}")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(check, todo))
        index = json.loads((root / spec["index"]["name"]).read_text())
        if set(index["weight_map"].values()) != set(spec["shards"]):
            raise ValueError("pinned index shard names disagree with manifest")
        if any(fingerprint(root / name) != before[name] for name in entries):
            raise ValueError("source changed during validation")
        files = {name: {"fingerprint": before[name], "sha256": want["sha256"]} for name, want in entries.items()}
        atomic_json(cache, {"identity": identity, "files": files})
    shards_hashed = [name for name in todo if name in spec["shards"]]
    total = sum(entry["size"] for entry in spec["shards"].values())
    print(
        f"SOURCE-VALIDATION: PASS {len(spec['shards'])} shards, {total} raw bytes, revision {spec['revision']}; "
        f"hashed {len(shards_hashed)} shards/{sum(entries[name]['size'] for name in shards_hashed)} bytes, "
        f"{workers} workers, MEASURED wall {time.monotonic() - started:.3f}s",
        flush=True,
    )
    return {
        **identity,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "shard_count": len(spec["shards"]),
        "raw_bytes": total,
        "files": files,
        "shards": sorted(spec["shards"]),
    }


def unchanged(snapshot: Path, source: dict) -> bool:
    return all(fingerprint(snapshot / name) == entry["fingerprint"] for name, entry in source["files"].items())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="trusted expected source identities")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        validate(args.snapshot, args.manifest, args.workers)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"SOURCE-VALIDATION: FAIL {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
