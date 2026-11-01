# SPDX-License-Identifier: Apache-2.0
"""Deadline-bounded private-runtime adapter for run31. No rental actions."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

H = Path(__file__).resolve().parent


def manifest(root):
    rows = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "PULL_SHA256SUMS":
            rows.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(root)}\n")
    (root / "PULL_SHA256SUMS").write_text("".join(rows))


def remaining(deadline):
    return max(0., deadline-time.monotonic())


def child(cmd, log, deadline, env=None, cwd=None):
    seconds = remaining(deadline)
    if seconds <= 0:
        raise TimeoutError("global deadline exhausted before subprocess")
    with Path(log).open("w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env,
                             cwd=cwd, start_new_session=True)
        try:
            return p.wait(timeout=seconds)
        except (subprocess.TimeoutExpired, BaseException):
            # Only the process group created above, never a machine-wide pattern.
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            raise


def dry_run():
    import ast
    for name in ("launch.py", "shared_probe.py", "context_probe.py", "raw_capture.py", "capture_build.py"):
        ast.parse((H/name).read_text(), filename=name)
    for name in ("shared_probe.py", "context_probe.py"):
        subprocess.run([sys.executable, str(H/name), "--dry-run"], check=True)
    routes = json.loads((H/"routes-d22.json").read_text())
    assert len(routes["rows"]) == 40
    for r in routes["rows"]:
        assert len(r["ids"]) == 36 and len(set(r["ids"])) == 22
        assert all(len(set(r["ids"][i:i+6])) == 6 for i in range(0,36,6))
        assert all(0 <= x < 64 for x in r["ids"])
        assert [r["original_ids"].count(x) for x in dict.fromkeys(r["original_ids"])] == [r["ids"].count(x) for x in dict.fromkeys(r["ids"])]
    with tempfile.TemporaryDirectory(prefix="r31-cpu-", dir="/data/tmp") as d:
        d = Path(d)
        (d/"run.log").write_text("VERDICT DEADLINE INVALID: partial output retained\n")
        (d/"partial.json").write_text('{}\n')
        try:
            child([sys.executable, "-c", "import time; time.sleep(30)"], d/"timeout.log", time.monotonic()+.1)
        except subprocess.TimeoutExpired:
            pass
        else:
            raise AssertionError("deadline not enforced")
        manifest(d)
        for line in (d/"PULL_SHA256SUMS").read_text().splitlines():
            sha, name = line.split("  ",1)
            assert hashlib.sha256((d/name).read_bytes()).hexdigest() == sha
    print("DRY R31 PASS: syntax, parsers, grades, route multiplicities, deadline child cleanup, partial-output manifest; GPU untouched")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.dry_run:
        return dry_run()
    started = time.monotonic()
    # These deadlines are never extended by retries or child boundaries.
    a_deadline, deadline = started+180., started+300.
    out = Path(os.environ.get("R31_OUT", "/workspace/out/r31"))
    work = Path(os.environ.get("R31_WORK", "/workspace/r31-work"))
    if out.exists() or work.exists():
        raise SystemExit("VERDICT R31 INVALID: output/work directory already exists; use new paths")
    out.mkdir(parents=True)
    def log(msg):
        text = f"{time.monotonic()-started:.3f}s {msg}"
        print(text, flush=True)
        with (out/"run.log").open("a") as f:
            f.write(text+"\n")
    env = os.environ.copy()
    rc = 1
    try:
        def checked(cmd, name, cap=a_deadline, e=env, cwd=None):
            r = child(cmd, out/name, cap, env=e, cwd=cwd)
            if r:
                raise RuntimeError(f"{name} rc={r}")
        checked(["sha256sum", "--quiet", "-c", str(H/"SHA256SUMS")], "source-check.log", cwd=H)
        gpu = env.get("R31_GPU", "0")
        checked(["nvidia-smi", "-i", gpu, "--query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem", "--format=csv,noheader"], "device.log")
        dev = (out/"device.log").read_text().strip()
        uuid = dev.split(",")[1].strip()
        local = env.get("R31_LOCAL_PLUMBING") == "1"
        if local and "H200" in dev:
            raise ValueError("local plumbing override forbidden on H200")
        checked(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], "gpu-processes.log")
        busy = [r for r in (out/"gpu-processes.log").read_text().splitlines() if uuid in r]
        if busy and not (local and env.get("R31_ALLOW_BUSY") == "1"):
            raise RuntimeError("GPU has existing compute processes; refusing")
        if not local and any(k in env for k in ("SI_MOE_STAGES", "SI_MOE_STAGES2", "SI_MOE_GRID13", "SI_MOE_GRID2", "SI_MOE_SMS", "SI_MOE_MINB", "ALIGN_SKIP_PACKAGES")):
            raise ValueError("node launch knobs/alignment override present")
        src = Path(env.get("R31_VLLM", "/workspace/vllm-orig"))
        srcd = Path(env.get("R31_VLLM_DIST", "/workspace/vllm-dist-orig"))
        if not src.is_dir():
            checked([sys.executable,"-c",'import json,pathlib,vllm; from importlib.metadata import distribution; print(json.dumps([str(pathlib.Path(vllm.__file__).parent),str(distribution("vllm")._path)]))'], "runtime-source.log", cwd=H)
            src_s, srcd_s = json.loads((out/"runtime-source.log").read_text().splitlines()[-1])
            src, srcd = Path(src_s), Path(srcd_s)
        # Name the private dist-info according to METADATA, not backup dir basename.
        metadata = (srcd/"METADATA").read_text()
        version = next(r.split(": ",1)[1] for r in metadata.splitlines() if r.startswith("Version: "))
        sp, pack = work/"sp", work/"pack"
        sp.mkdir(parents=True)
        pack.mkdir()
        checked(["cp","-a",str(src),str(sp/"vllm")], "copy-vllm.log")
        checked(["cp","-a",str(srcd),str(sp/f"vllm-{version}.dist-info")], "copy-dist.log")
        checked(["tar","-xzf",str(H/"default-stack.tgz"),"-C",str(pack)], "extract.log")
        tmp = work/"tmp"
        tmp.mkdir()
        env.update(CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID", TMPDIR=str(tmp),
                   MAX_JOBS=env.get("MAX_JOBS","4"), TORCH_EXTENSIONS_DIR=str(work/"ext"),
                   SI_MOE_GEMM_DIR=str(pack/"superinfer/kernels/moe_gemm"), SI_MOE_DIAG="SI_STAMPS")
        env["PYTHONPATH"] = ":".join([str(sp),str(pack),str(pack/"superinfer/kernels/moe_gemm"),str(pack/"superinfer/bench"),env.get("PYTHONPATH","")])
        env["SITE_PACKAGES"] = str(sp)
        checked(["bash","superinfer/align/node_check.sh","--overlay"],"node_check.log",cwd=pack)
        if "ALIGN-NODE PASS" not in (out/"node_check.log").read_text():
            raise RuntimeError(f"alignment failed for private {sp}, copied from {src}/{srcd}; prior reinstall/modified fallback source possible; use pristine image")
        env["SI_ALIGNMENT_FILE"] = str(out/"node_check.log")
        env["SI_ALIGNMENT_RESULT"] = "ALIGN-NODE PASS" if not local else "LOCAL PLUMBING alignment; not H200 validation"
        checked([sys.executable,"-c",'import sys,vllm,moe_gemm; print(vllm.__file__); print(moe_gemm.__file__); assert vllm.__file__.startswith(sys.argv[1]+"/"); assert moe_gemm.__file__.startswith(sys.argv[2]+"/")',str(sp),str(pack)],"imports.log",cwd=work)
        (out/"config.json").write_text(json.dumps({"started_monotonic":started,"deadline_a":a_deadline,"deadline_total":deadline,
            "device":dev,"private_sp":str(sp),"source":str(src),"source_dist":str(srcd),"local_plumbing":local,
            "source_manifest":(H/"SHA256SUMS").read_text(),
            "env":{k:env[k] for k in sorted(env) if k.startswith(("SI_MOE_","R31_","CUDA_","TORCH_EXTENSIONS")) or k in ("MAX_JOBS","PYTHONPATH","TMPDIR")}},indent=2))
        log("R31 START private runtime aligned")
        checked([sys.executable,str(H/"capture_build.py"),str(out/"build-evidence")],"build.log",cwd=work)
        log("R31 BUILD DONE; partA deadline unchanged")
        if local:
            r_a = child([sys.executable,str(H/"shared_probe.py"),"--out",str(out/"shared"),"--deadline",str(a_deadline)],out/"shared.log",a_deadline,env,work)
            log(f"R31 SHARED diagnostic-only rc={r_a}")
        else:
            (out/"shared.log").write_text("VERDICT R31-SHARED INVALID/BLOCKED: skipped; common-clock overlap gate unresolved; see ADDENDUM.md\n")
            r_a = 1
            log("R31 SHARED skipped: INVALID/BLOCKED, no H200 budget for A")
        # B is independent; A cannot grade S7 or reopen any family.
        r_b = child([sys.executable,str(H/"context_probe.py"),"--out",str(out/"context"),"--deadline",str(deadline-3.)],out/"context.log",deadline-3.,env,work)
        log(f"R31 CONTEXT rc={r_b}")
        rc = 0 if r_a==0 and r_b==0 else 1
        log(f"VERDICT R31 EXECUTION rc={rc}; scientific verdicts in part logs; no speed claim")
    except BaseException as exc:
        log(f"VERDICT R31 INVALID: {type(exc).__name__}: {exc}; partial artifacts retained")
        rc = 1
    finally:
        # All child process groups have exited before this final producer stops.
        log(f"R31 DONE rc={rc}; elapsed={time.monotonic()-started:.3f}s; output={out}")
        manifest(out)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
