# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Default-build identity of the stamped Lamport mHC kernels (CLAIMS.md).

    python superinfer/kernels/boundary_wait/compile_check.py BASE_DIR CAND_DIR

Each directory holds a copy of ``ops/cute_dsl`` (``all_reduce_mhc.py`` and
``primitives.py``); BASE_DIR from main, CAND_DIR from this branch. Compiles
the shared-only publisher, the finalize publisher and the collector for
sm_90a with AllReduceMHC's arguments, stamps off, from both, and compares the
PTX and the SASS (``cuobjdump -sass``). Then compiles the candidate with
stamps on, which must differ, and counts its ``%globaltimer`` reads. Exit 0
on STAMPS-OFF IDENTICAL.
"""

import glob
import importlib.util
import os
import subprocess
import sys
import tempfile

import regex as re
import torch

KERNELS = ("publish", "finalize_publish", "collector")


def load(directory: str, name: str):
    spec = importlib.util.spec_from_file_location(
        name,
        os.path.join(directory, "all_reduce_mhc.py"),
        submodule_search_locations=[directory],
    )
    module = importlib.util.module_from_spec(spec)
    module.__package__ = name
    sys.modules[name] = module
    primitives = importlib.util.spec_from_file_location(
        f"{name}.primitives", os.path.join(directory, "primitives.py")
    )
    prim = importlib.util.module_from_spec(primitives)
    sys.modules[f"{name}.primitives"] = prim
    primitives.loader.exec_module(prim)
    spec.loader.exec_module(module)
    return module


def compile_all(m, dump_dir: str, stamps: bool) -> dict[str, tuple[str, str]]:
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64

    hidden, hc, tp, capacity, top_k = 5120, 4, 4, 16, 6
    fake = m.make_fake_compact_tensor
    dyn = m.make_fake_dynamic_compact_tensor
    stream = m.current_cu_stream()
    rings = [None] * 3
    if stamps:
        enable = torch.zeros(1, dtype=torch.int32, device="cuda")
        rings = [
            m._StampRing(m.STAMP_TOKENS * 5, enable),
            m._StampRing(m.STAMP_TOKENS * 10, enable),
            m._StampRing(m.STAMP_TOKENS * 5, enable),
        ]
    extra = [{"stamps": ring} if stamps else {} for ring in rings]
    builds = {
        "publish": (
            m._SharedOnlyPublishDeviceKernel(
                hidden=hidden,
                tp=tp,
                rank=0,
                capacity_m=capacity,
                elements_per_thread=m.VEC_BF16,
                threads=128,
                release_before_store=False,
                enable_pdl=True,
                **extra[0],
            ),
            dyn(BFloat16, alignment=16, divisibility=hidden),
            fake(Int32, (2,), assumed_align=4),
            Int64(0),
            Int32(capacity),
            stream,
        ),
        "finalize_publish": (
            m._QuadFinalizePublishDeviceKernel(
                hidden=hidden,
                top_k=top_k,
                tp=tp,
                rank=0,
                capacity_m=capacity,
                threads=128,
                routed_scaling_factor=1.0,
                include_shared_expert=True,
                load_shared_expert_before_pdl=False,
                enable_pdl=True,
                prefetch_group=top_k,
                fp32_weights=True,
                **extra[1],
            ),
            dyn(BFloat16, alignment=16, divisibility=hidden),
            dyn(Float32, alignment=4, divisibility=top_k),
            dyn(Int32, alignment=4, divisibility=top_k),
            dyn(BFloat16, alignment=16, divisibility=hidden),
            fake(Int32, (2,), assumed_align=4),
            Int64(0),
            Int32(capacity),
            stream,
        ),
        "collector": (
            m._LamportMHCDeviceKernel(
                hidden=hidden,
                hc=hc,
                tp=tp,
                capacity_m=capacity,
                cluster_size=5,
                rank_lanes=1,
                threads=128,
                enable_pdl=True,
                **extra[2],
            ),
            fake(
                BFloat16,
                (m.LAMPORT_GENERATIONS * tp * capacity * hidden,),
                assumed_align=16,
            ),
            dyn(BFloat16, alignment=16, divisibility=hc * hidden),
            dyn(Float32, alignment=4, divisibility=hc),
            dyn(Float32, alignment=4, divisibility=hc * hc),
            dyn(Float32, alignment=4, divisibility=hc),
            fake(BFloat16, (hidden,), assumed_align=16),
            dyn(BFloat16, alignment=16, divisibility=hc * hidden),
            dyn(BFloat16, alignment=16, divisibility=hidden),
            fake(Int32, (2,), assumed_align=4),
            Float32(0.0),
            Int32(capacity),
            stream,
        ),
    }
    out = {}
    for name, args in builds.items():
        sub = os.path.join(dump_dir, name)
        os.makedirs(sub, exist_ok=True)
        cute.compile(*args)
        # CuTe reads CUTE_DSL_DUMP_DIR once; move this compile's artifacts.
        for path in glob.glob(os.path.join(os.environ["CUTE_DSL_DUMP_DIR"], "*")):
            os.replace(path, os.path.join(sub, os.path.basename(path)))
        ptx = sorted(glob.glob(os.path.join(sub, "*.ptx")))
        cubin = sorted(glob.glob(os.path.join(sub, "*.cubin")))
        assert len(ptx) == 1 and len(cubin) == 1, (name, ptx, cubin)
        sass = subprocess.run(
            ["cuobjdump", "-sass", cubin[0]], capture_output=True, text=True, check=True
        ).stdout
        with open(ptx[0]) as f:
            out[name] = (f.read(), sass)
    return out


def normalize(text: str) -> str:
    """Drop comments, file names and the mangled kernel-name hashes."""
    text = re.sub(r"//.*", "", text)
    text = re.sub(r"\.file\s.*", "", text)
    text = re.sub(r"Function : \S+", "Function :", text)
    text = re.sub(r"kernel_\w+", "kernel", text)
    return "\n".join(line.rstrip() for line in text.splitlines() if line.strip())


def main():
    base_dir, cand_dir = sys.argv[1:3]
    os.environ.setdefault("CUTE_DSL_ARCH", "sm_90a")
    os.environ["CUTE_DSL_KEEP"] = "ptx,cubin"
    os.environ["CUTE_DSL_NO_CACHE"] = "1"
    os.environ.pop("SUPERINFER_MHC_STAMPS", None)
    work = tempfile.mkdtemp(prefix="bw-compile-")
    os.environ["CUTE_DSL_DUMP_DIR"] = os.path.join(work, "raw")
    os.makedirs(os.environ["CUTE_DSL_DUMP_DIR"])
    base = compile_all(load(base_dir, "bw_base"), os.path.join(work, "base"), False)
    cand_module = load(cand_dir, "bw_cand")
    cand = compile_all(cand_module, os.path.join(work, "off"), False)
    stamped = compile_all(cand_module, os.path.join(work, "on"), True)
    same = True
    for name in KERNELS:
        ptx_same = normalize(base[name][0]) == normalize(cand[name][0])
        sass_same = normalize(base[name][1]) == normalize(cand[name][1])
        # The comparison must see the stamped build as different.
        stamped_differs = normalize(base[name][1]) != normalize(stamped[name][1])
        same &= ptx_same and sass_same and stamped_differs
        reads = stamped[name][0].count("%globaltimer")
        lines = [len(normalize(x[name][1]).splitlines()) for x in (cand, stamped)]
        print(
            f"{name}: stamps off vs main PTX {'identical' if ptx_same else 'DIFFER'}, "
            f"SASS {'identical' if sass_same else 'DIFFER'} ({lines[0]} lines); "
            f"stamps on: {reads} %globaltimer reads in PTX, {lines[1]} SASS lines, "
            f"{'differs' if stamped_differs else 'SAME (comparison blind)'}"
        )
    print(f"dumps in {work}")
    print(f"STAMPS-OFF {'IDENTICAL' if same else 'DIFFER'}")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
