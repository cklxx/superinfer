"""Compile every MPK *_device_harness.cu without querying or running a CUDA device.

Uses the device checkers' own build recipes and release shapes (sm_89 by default).
Missing nvcc, an unknown harness, or any compile failure is FAIL, never SKIP.
The build helpers load the shared libraries, so their host runtime dependencies
must be installed even without a GPU. sm_89 does not cover Hopper-only branches;
use --arch 90a for those (the standalone NVSHMEM gate already builds for sm_90a).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MPK = HERE.parents[1]
RELEASE = HERE.parents[3] / "tests/server/models/checkpoints/deepseek_v4_1/config.json"
RECIPES = frozenset(
    (
        "ar",
        "argmax",
        "attn",
        "engram",
        "gate",
        "hc",
        "kstore",
        "logits",
        "moe",
        "norm",
        "prenorm",
        "qprep",
        "router",
        "split",
        "swa",
        "topk",
    )
)


def positive(raw: str) -> int:
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return value


def compiler_path(explicit: str | None) -> str | None:
    if explicit:
        return shutil.which(explicit)
    candidates = []
    if os.environ.get("CUDA_HOME"):
        candidates.append(str(Path(os.environ["CUDA_HOME"]) / "bin/nvcc"))
    candidates.extend(("nvcc", str(Path.home() / ".cache/superinfer/cuda-12.8/bin/nvcc")))
    return next((found for item in candidates if (found := shutil.which(item))), None)


def build_one(name: str, compiler: str, arch: str, out: Path, cfg: dict[str, Any]) -> float:
    start = time.monotonic()
    module = importlib.import_module(f"superinfer.mpk.adapters.mirage.{name}_device_check")
    so = out / f"{name}.so"
    args: list[Any] = [compiler, arch]
    kwargs: dict[str, Any] = {}
    if name == "argmax":
        args += [module.builds(RELEASE)["release"], so]
    elif name == "topk":
        args += [module.BUILDS["C2"], cfg["index_topk"], so]
    elif name == "attn":
        args += [so]
        kwargs = dict(
            heads=cfg["num_attention_heads"],
            head_dim=cfg["head_dim"],
            window=cfg["sliding_window"],
            topk=cfg["index_topk"],
            rotary=cfg["qk_rope_head_dim"],
            index_heads=cfg["index_n_heads"],
            index_dim=cfg["index_head_dim"],
        )
    elif name == "hc":
        args += [so]
        kwargs = dict(batch=6, hc=cfg["hc_mult"], hidden=cfg["hidden_size"], iters=cfg["hc_sinkhorn_iters"])
    elif name == "kstore":
        args += [2, so]
    elif name == "logits":
        args += [cfg["index_n_heads"], cfg["index_head_dim"], so]
    elif name == "norm":
        args += [so, 8, cfg["q_lora_rank"], cfg["q_lora_rank"] + cfg["head_dim"]]
    elif name == "ar":
        # Every ar_device_check case, with the put and the LL (-DMPK_AR_LL, 0056) exchange. The harness includes
        # NVSHMEM's types, so missing headers FAIL here (ar_device_check itself SKIPs without them).
        inc = module.nvshmem_include()
        if inc is None:
            raise RuntimeError("no NVSHMEM headers (MPK_NVSHMEM_INC, compile_paths)")
        for case in module.CASES:
            for ll in (False, True):
                so = out / f"ar-{case.batch}-{int(case.hc_post)}-{int(ll)}.so"
                module.build(compiler, arch, so, HERE / "runtime/tasks", inc, case, ll)
        return time.monotonic() - start
    elif name == "prenorm":
        # Both shipped q_b grids (including R8 wide80), plus replicated index_q's 32-row tile.
        for wide in (48, 96):
            module.build(compiler, arch, out / f"prenorm-wide{wide}.so", wide_tasks=wide)
        module.build(compiler, arch, out / "prenorm-index.so", n=4096, tile=32)
        return time.monotonic() - start
    elif name == "split":
        args += [cfg["num_attention_heads"], 64, so]
    else:
        args += [so]
    # These build functions compile and load the shared library only; no device_arch/run/check call.
    module.build(*args, **kwargs)
    return time.monotonic() - start


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=positive, default=os.environ.get("GATE_JOBS", "6"))
    parser.add_argument("--arch", choices=("89", "90a"), default="89")
    parser.add_argument("--nvcc", help="compiler override; a missing explicit compiler is a failure")
    parser.add_argument("--only", choices=sorted(RECIPES), help="developer-only subset; gate omits this")
    args = parser.parse_args()
    compiler = compiler_path(args.nvcc)
    if compiler is None:
        print("HARNESS-BUILD: FAIL nvcc missing")
        return 1
    sources = sorted(MPK.rglob("*_device_harness.cu"))
    names = []
    for path in sources:
        name = path.name.removesuffix("_device_harness.cu")
        if path.parent != HERE or name not in RECIPES:
            print(f"HARNESS-BUILD: FAIL no build recipe for {path.relative_to(MPK)}")
            return 1
        names.append(name)
    missing = RECIPES - set(names)
    if missing:
        print(f"HARNESS-BUILD: FAIL recipes without sources: {', '.join(sorted(missing))}")
        return 1
    if args.only:
        names = [name for name in names if name == args.only]
    if not names:
        print("HARNESS-BUILD: FAIL no harnesses selected")
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(RELEASE.read_text())
    cfg = cfg.get("text_config", cfg)
    start, failures = time.monotonic(), 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pending = {pool.submit(build_one, name, compiler, args.arch, args.out, cfg): name for name in names}
        for future in as_completed(pending):
            name = pending[future]
            try:
                elapsed = future.result()
                print(f"HARNESS-BUILD {name}: PASS sm_{args.arch} ({elapsed:.1f} s)", flush=True)
            except Exception as exc:
                failures += 1
                detail = exc.stderr if isinstance(exc, subprocess.CalledProcessError) else str(exc)
                (args.out / f"{name}.log").write_text(detail or repr(exc))
                print(f"HARNESS-BUILD {name}: FAIL {type(exc).__name__}: {detail}", flush=True)
    elapsed = time.monotonic() - start
    print(
        f"HARNESS-BUILD: {'FAIL' if failures else 'PASS'} {len(names)} sources, {failures} failed, sm_{args.arch}, jobs {args.jobs}, {elapsed:.1f} s"
    )
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
