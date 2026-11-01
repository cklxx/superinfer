# SPDX-License-Identifier: Apache-2.0
"""Retain the actual built extension and resource evidence before measurement."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import moe_gemm

out = Path(sys.argv[1])
out.mkdir()
ext = moe_gemm.load_stream_extension()
binary = Path(ext.__file__)
shutil.copy2(binary, out / binary.name)
cuobjdump = shutil.which("cuobjdump")
if cuobjdump is None:
    raise RuntimeError("cuobjdump unavailable; cannot retain built resource proof")
with (out / "cuobjdump.txt").open("w") as handle:
    subprocess.run([cuobjdump, "--dump-resource-usage", str(binary)], stdout=handle, check=True)
for name in ("build.ninja", "stream.cuda.o"):
    source = binary.parent / name
    if source.exists():
        shutil.copy2(source, out / name)
(out / "build-identity.json").write_text(json.dumps({
    "module_path": str(binary),
    "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    "knobs": moe_gemm.STREAM_KNOBS,
    "note": "Node-built binary retained; compare resources, not path-sensitive binary hash, against CPU reference."
}, indent=2))
