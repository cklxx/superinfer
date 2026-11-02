# SPDX-License-Identifier: Apache-2.0
"""Build pipeline.cu on the node, keep the binary, res-usage and SASS, and grade
the frozen SASS gate (PIPELINE.md §5) into sass_gate.json.

Gate, per moe_pipeline instantiation: REG 152, STACK 0, LOCAL 0; no LDGSTS;
every inner HMMA loop (a backward branch whose body holds HMMA and is at most
400 instructions; the W13 and W2 K-group loops) <= 181 instructions, and at
least two such loops. Probe: REG 56, STACK 0, LOCAL 0.
"""

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

MAX_LOOP, INNER = 181, 400


def res_usage(text):
    out = {}
    for name, body in re.findall(r"Function ([^:\s]+):\s*\n\s*(REG:[^\n]*)", text):
        fields = dict(re.findall(r"(\w+):(\d+)", body))
        out[name] = {k: int(v) for k, v in fields.items()}
    return out


def hmma_loops(sass_function):
    ins = re.findall(r"/\*([0-9a-f]{4,})\*/\s+([^;]*);", sass_function)
    addr = [int(a, 16) for a, _ in ins]
    ops = [o.strip() for _, o in ins]
    where = {a: i for i, a in enumerate(addr)}
    loops = []
    for i, op in enumerate(ops):
        m = re.search(r"\bBRA\b.*?(0x[0-9a-f]+)", op)
        if m and (t := int(m.group(1), 16)) < addr[i] and t in where:
            body = ops[where[t]:i + 1]
            if any("HMMA" in b for b in body) and len(body) <= INNER:
                loops.append(len(body))
    return loops, sum("LDGSTS" in o for o in ops)


def sass_gate(res, sass):
    bad, rows = [], {}
    functions = dict(re.findall(r"Function : (\S+)\n(.*?)(?=\n\s+Function : |\Z)", sass, re.S))
    for name, usage in res.items():
        if "moe_pipeline" in name:
            loops, ldgsts = hmma_loops(functions.get(name, ""))
            rows[name] = {**usage, "hmma_loops": loops, "ldgsts": ldgsts}
            if (usage.get("REG"), usage.get("STACK"), usage.get("LOCAL")) != (152, 0, 0):
                bad.append(f"{name}: {usage}")
            if ldgsts or len(loops) < 2 or max(loops) > MAX_LOOP:
                bad.append(f"{name}: LDGSTS {ldgsts}, HMMA loops {loops}")
        elif "r1_probe" in name:
            rows[name] = usage
            if (usage.get("REG"), usage.get("STACK"), usage.get("LOCAL")) != (56, 0, 0):
                bad.append(f"{name}: {usage}")
    if sum("moe_pipeline" in n for n in rows) != 12 or not any("r1_probe" in n for n in rows):
        bad.append(f"expected 12 moe_pipeline + probe functions, got {sorted(rows)}")
    return {"ok": not bad, "reason": "; ".join(bad) or None, "functions": rows}


def main():
    out = Path(sys.argv[1])
    out.mkdir()
    import pipeline
    import torch

    ext = pipeline.load_extension(torch.device("cuda"))
    binary = Path(ext.__file__)
    shutil.copy2(binary, out / binary.name)
    for name in ("build.ninja", "pipeline.cuda.o"):
        if (binary.parent / name).exists():
            shutil.copy2(binary.parent / name, out / name)
    tool = shutil.which("cuobjdump")
    if tool is None:
        raise RuntimeError("cuobjdump unavailable; cannot retain the resource proof")
    res = subprocess.run([tool, "--dump-resource-usage", str(binary)], check=True,
                         capture_output=True, text=True).stdout
    sass = subprocess.run([tool, "--dump-sass", str(binary)], check=True,
                          capture_output=True, text=True).stdout
    (out / "cuobjdump-res-usage.txt").write_text(res)
    (out / "cuobjdump-sass.txt").write_text(sass)
    result = sass_gate(res_usage(res), sass)
    result["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    result["module"] = str(binary)
    (out / "sass_gate.json").write_text(json.dumps(result, indent=2))
    print("SASS-GATE", "PASS" if result["ok"] else f"FAIL {result['reason']}", flush=True)


def dry_run(reference):
    """Grade a CPU-built sm_90a cubin's dumps (res-usage, xz'd sass)."""
    import lzma

    res = Path(reference[0]).read_text()
    sass = lzma.decompress(Path(reference[1]).read_bytes()).decode()
    result = sass_gate(res_usage(res), sass)
    assert result["ok"], result["reason"]
    bad = sass.replace("HMMA", "LDGSTS", 1)
    assert not sass_gate(res_usage(res), bad)["ok"]
    assert not sass_gate(res_usage(res.replace("REG:152", "REG:168", 1)), sass)["ok"]
    print("capture_build dry_run PASS on the CPU reference cubin; mutated dumps fail")


if __name__ == "__main__":
    if sys.argv[1] == "--dry-run":
        dry_run(sys.argv[2:4])
    else:
        main()
