# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify archived selected messages reconstruct every measured prompt exactly."""

import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--deps", help="Optional trusted installed dependency directory")
p.add_argument("--encoder", type=Path, required=True)
p.add_argument("--tokenizer", type=Path, required=True)
p.add_argument("kit", type=Path)
a = p.parse_args()
if a.deps:
    sys.path.append(a.deps)
from tokenizers import Tokenizer  # noqa: E402

manifest = json.loads((a.kit / "manifest.json").read_text())
assert hashlib.sha256(a.encoder.read_bytes()).hexdigest() == manifest["encoder_sha256"]
assert (
    hashlib.sha256(a.tokenizer.read_bytes()).hexdigest() == manifest["tokenizer_sha256"]
)
archive = a.kit / "histories.json.gz"
assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest["histories_sha256"]
with gzip.open(archive, "rt") as f:
    histories = json.load(f)
spec = importlib.util.spec_from_file_location("native_encoder", a.encoder)
encoder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(encoder)
tok = Tokenizer.from_file(str(a.tokenizer))
for r in manifest["requests"]:
    messages = histories[r["traj_id"]]
    prompt = encoder.encode_messages(
        messages[: r["message_index"]],
        thinking_mode="thinking",
        reasoning_effort="high",
    )
    assert hashlib.sha256(prompt.encode()).hexdigest() == r["prompt_sha256"], r
    assert len(tok.encode(prompt, add_special_tokens=False).ids) == r["isl"], r
    target = messages[r["message_index"]]
    assert target["role"] == "assistant" and not target["content"].startswith(
        "Exit due to"
    )
    count = len(tok.encode(target["content"], add_special_tokens=False).ids)
    assert (
        count == r["recorded_output_tokens"] and min(count, 1024) == r["max_tokens"]
    ), r
print(
    f"ARCHIVE PASS: {len(manifest['requests'])} exact native-framed "
    "prompt hashes/ISLs and recorded output caps"
)
