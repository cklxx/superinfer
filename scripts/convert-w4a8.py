#!/usr/bin/env python3
"""G1: convert a DeepSeek-V4.1 checkpoint to the W4A8 layout the MPK engine loads (superinfer/mpk/builders/convert.py).

    python scripts/convert-w4a8.py SRC OUT            # convert; prints the manifest summary and one verdict line
    python scripts/convert-w4a8.py --dry-run SRC      # SRC a checkpoint dir or a dir of *.safetensors.json headers
                                                      # (scripts/v41-shard-headers.py --cache): classify every
                                                      # tensor and print the manifest, nothing read or written
Exit 0 only when every tensor matched a rule. An unknown tensor name, an orphan scale or a malformed scale exits 1
naming it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from superinfer.mpk.builders import convert  # noqa: E402


def _summary(manifest: dict) -> str:
    lossy = [g for g in manifest["groups"] if not g["lossless"]]
    worst = max((g["max_abs_error"] or 0.0 for g in lossy), default=0.0)
    return (f"{manifest['tensors_out']} tensors, {len(manifest['groups'])} groups, {manifest['bytes_out']} bytes "
            f"({manifest['bytes_out'] / 2**30:.2f} GiB) in {len(manifest['shards'])} shards; "
            f"{len(lossy)} requantised groups, max abs error {worst:g}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--dry-run", action="store_true", help="classify from headers only; write nothing")
    p.add_argument("--manifest", type=Path, help="with --dry-run: also write the manifest JSON here")
    p.add_argument("--no-sha", action="store_true", help="skip the per-shard sha256 (faster; no determinism record)")
    a = p.parse_args(argv)
    try:
        if a.dry_run:
            headers = (convert.read_headers(a.src) if any(a.src.glob("*.safetensors.json"))
                       else {n: (s.dtype, s.shape) for n, s in convert.read_sources(a.src).items()})
            manifest = convert.dry_run(headers)
            if a.manifest:
                a.manifest.write_text(json.dumps(manifest, indent=1, sort_keys=True))
            for g in manifest["groups"]:
                if g["format"] != convert.KEEP or not g["lossless"]:
                    print(f"  {g['group']:<48} {g['count']:>6}  {g['source']['dtype']:>8} -> {g['target']['dtype']:<8}"
                          f" {g['format']:<12} {'copy' if g['lossless'] else 'REQUANTISE'}")
            print(f"CONVERT DRY-RUN PASS: {_summary(manifest)}")
            return 0
        if a.out is None:
            p.error("OUT is required unless --dry-run")
        manifest = convert.convert(a.src, a.out, sha=not a.no_sha)
        print(f"CONVERT PASS: {_summary(manifest)}; manifest {a.out / convert.MANIFEST}")
        return 0
    except convert.ConversionError as exc:
        print(f"CONVERT FAIL: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
