# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the serving flags' defaults (vllm/superinfer_flags.py) where vLLM reads them.

Run inside the pinned image with this checkout's vLLM files overlaid. Each case
imports vLLM's own modules in a fresh ``python -I`` with the device capability
patched and a chosen ``SUPERINFER_*`` env, and reads the module-level switches:

- SM90 with superinfer importable, env unset: exactly SHARE_MLA_PLAN, MOE_GEMM
  and MHC_SM90 are on; ATTN_LAYER, ATTN_MHC_STATS and ATTN_BACK_HALF stay off;
- each ``X=0`` on top turns off X and nothing else, and each opt-in ``X=1``
  turns on X and nothing else;
- SM89, env unset: all off; SM89 with ``X=1``: all on (the opt-in still works);
- SM90 without superinfer: MOE_GEMM, which needs it, is off, with a log line.

Mutant ``default_off`` makes an unset flag off (the code before this change) and
must fail.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2])
SWITCHES = {
    "SUPERINFER_ATTN_LAYER": ("vllm.models.deepseek_v41.nvidia.flashmla", "_LAYER"),
    "SUPERINFER_ATTN_BACK_HALF": (
        "vllm.models.deepseek_v41.nvidia.flashmla",
        "_BACK_HALF",
    ),
    "SUPERINFER_SHARE_MLA_PLAN": (
        "vllm.v1.attention.backends.mla.sparse_swa",
        "_SHARE_MLA_PLAN",
    ),
    "SUPERINFER_MOE_GEMM": (
        "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe",
        "_SUPERINFER_MOE_GEMM",
    ),
    "SUPERINFER_MHC_SM90": ("vllm.models.deepseek_v41.nvidia.ops.mhc", "_MHC_SM90"),
    "SUPERINFER_ATTN_MHC_STATS": (
        "vllm.models.deepseek_v41.nvidia.flashmla",
        "_MHC_STATS",
    ),
}
STACK = {
    "SUPERINFER_SHARE_MLA_PLAN",
    "SUPERINFER_MOE_GEMM",
    "SUPERINFER_MHC_SM90",
}
OPT_IN = set(SWITCHES) - STACK
NEEDS_SUPERINFER = {"SUPERINFER_MOE_GEMM"}

CHILD = """
import importlib, json, os, sys
cap, root, mutant, switches = sys.argv[1:5]
if root:
    sys.path.insert(0, root)
from vllm.config.logging import LoggingConfig
from vllm.logger import configure_logging
configure_logging(LoggingConfig())  # as vllm serve does, so the log line shows
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
capability = DeviceCapability(*divmod(int(cap), 10))
type(current_platform).get_device_capability = classmethod(
    lambda cls, device_id=0: capability
)
if mutant == "default_off":
    import vllm.superinfer_flags as flags
    stock = flags.flag
    flags.flag = lambda name, *a, **k: name in os.environ and stock(name, *a, **k)
on = {
    name: bool(getattr(importlib.import_module(module), attr))
    for name, (module, attr) in json.loads(switches).items()
}
print("FLAGS " + json.dumps(sorted(name for name, v in on.items() if v)))
"""


def effective(cap: int, env: dict[str, str], superinfer: bool, mutant: str):
    child_env = {k: v for k, v in os.environ.items() if not k.startswith("SUPERINFER_")}
    child_env.update(env)
    out = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            CHILD,
            str(cap),
            ROOT if superinfer else "",
            mutant,
            json.dumps(SWITCHES),
        ],
        env=child_env,
        capture_output=True,
        text=True,
    )
    lines = [x for x in out.stdout.splitlines() if x.startswith("FLAGS ")]
    if out.returncode or not lines:
        sys.exit(f"child failed ({out.returncode}):\n{out.stderr[-3000:]}")
    return set(json.loads(lines[-1][6:])), out.stdout + out.stderr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=["none", "default_off"], default="none")
    mutant = ap.parse_args().mutant
    cases = [("SM90 defaults", 90, {}, True, STACK)]
    cases += [(f"SM90 {x}=0", 90, {x: "0"}, True, STACK - {x}) for x in sorted(STACK)]
    cases += [(f"SM90 {x}=1", 90, {x: "1"}, True, STACK | {x}) for x in sorted(OPT_IN)]
    cases += [
        ("SM89 defaults", 89, {}, True, set()),
        ("SM89 all =1", 89, {x: "1" for x in SWITCHES}, True, set(SWITCHES)),
        ("SM90 no superinfer", 90, {}, False, STACK - NEEDS_SUPERINFER),
    ]
    ok = True
    for label, cap, env, superinfer, want in cases:
        got, log = effective(cap, env, superinfer, mutant)
        good = got == want
        if not superinfer:
            good &= all(
                f"{x} off: the superinfer package is not importable" in log
                for x in NEEDS_SUPERINFER
            )
        ok &= good
        print(f"{'ok  ' if good else 'BAD '} {label}: on {sorted(got)}")
    print(f"FLAGS-CHECK {'PASS' if ok else 'FAIL'} (mutant {mutant})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
