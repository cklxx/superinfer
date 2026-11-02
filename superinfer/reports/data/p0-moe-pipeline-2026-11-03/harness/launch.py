# SPDX-License-Identifier: Apache-2.0
"""Deadline-bounded private-runtime launcher for P0 (run 31's). No rental actions."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

H = Path(__file__).resolve().parent
BUILD_S, TOTAL_S = 420.0, 900.0
PY_FILES = ("launch.py", "p0_probe.py", "grade.py", "capture_build.py")
NODE_KNOBS = ("SI_MOE_STAGES", "SI_MOE_STAGES2", "SI_MOE_GRID13", "SI_MOE_GRID2",
              "SI_MOE_SMS", "SI_MOE_MINB", "SI_PIPE_MUTANT", "ALIGN_SKIP_PACKAGES")


def manifest(root):
    rows = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "PULL_SHA256SUMS":
            rows.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(root)}\n")
    (root / "PULL_SHA256SUMS").write_text("".join(rows))


def child(cmd, log, deadline, env=None, cwd=None):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("global deadline exhausted before subprocess")
    with Path(log).open("w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env,
                             cwd=cwd, start_new_session=True)
        try:
            return p.wait(timeout=seconds)
        except BaseException:
            # Only the process group created above, never a machine-wide pattern.
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            raise


def dry_run():
    for name in PY_FILES:
        ast.parse((H / name).read_text(), filename=name)
    subprocess.run([sys.executable, str(H / "p0_probe.py"), "--dry-run"], check=True)
    ref = H / "resource-reference"
    subprocess.run([sys.executable, str(H / "capture_build.py"), "--dry-run",
                    str(ref / "cuobjdump-res-usage-sm90a.txt"),
                    str(ref / "cuobjdump-sass-sm90a.txt.xz")], check=True)
    with tempfile.TemporaryDirectory(prefix="p0-cpu-", dir="/data/tmp") as d:
        d = Path(d)
        (d / "run.log").write_text("VERDICT P0 INVALID: partial output retained\n")
        try:
            child([sys.executable, "-c", "import time; time.sleep(30)"], d / "t.log",
                  time.monotonic() + 0.1)
        except subprocess.TimeoutExpired:
            pass
        else:
            raise AssertionError("deadline not enforced")
        manifest(d)
        for line in (d / "PULL_SHA256SUMS").read_text().splitlines():
            sha, name = line.split("  ", 1)
            assert hashlib.sha256((d / name).read_bytes()).hexdigest() == sha
    print("DRY P0 PASS: syntax, grades, SASS gate on the reference cubin, deadline "
          "child cleanup, partial-output manifest; GPU untouched")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    if p.parse_args().dry_run:
        return dry_run()
    started = time.monotonic()
    build_deadline, deadline = started + BUILD_S, started + TOTAL_S
    out = Path(os.environ.get("P0_OUT", "/workspace/out/p0"))
    work = Path(os.environ.get("P0_WORK", "/workspace/p0-work"))
    if out.exists() or work.exists():
        raise SystemExit("VERDICT P0 INVALID: output/work directory already exists; use new paths")
    out.mkdir(parents=True)

    def log(msg):
        text = f"{time.monotonic() - started:.3f}s {msg}"
        print(text, flush=True)
        with (out / "run.log").open("a") as f:
            f.write(text + "\n")

    env = os.environ.copy()
    rc = 1
    try:
        def checked(cmd, name, cap=build_deadline, e=env, cwd=None):
            r = child(cmd, out / name, cap, env=e, cwd=cwd)
            if r:
                raise RuntimeError(f"{name} rc={r}")

        checked(["sha256sum", "--quiet", "-c", str(H / "SHA256SUMS")], "source-check.log", cwd=H)
        gpu = env.get("P0_GPU", "0")
        checked(["nvidia-smi", "-i", gpu, "--query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem",
                 "--format=csv,noheader"], "device.log")
        dev = (out / "device.log").read_text().strip()
        uuid = dev.split(",")[1].strip()
        local = env.get("P0_LOCAL_PLUMBING") == "1"
        if local and "H200" in dev:
            raise ValueError("local plumbing override forbidden on H200")
        checked(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                "gpu-processes.log")
        busy = [r for r in (out / "gpu-processes.log").read_text().splitlines() if uuid in r]
        if busy and not (local and env.get("P0_ALLOW_BUSY") == "1"):
            raise RuntimeError("GPU has existing compute processes; refusing")
        if not local and any(k in env for k in NODE_KNOBS):
            raise ValueError("node launch knobs/alignment override present")
        src = Path(env.get("P0_VLLM", "/workspace/vllm-orig"))
        srcd = Path(env.get("P0_VLLM_DIST", "/workspace/vllm-dist-orig"))
        if not src.is_dir():
            checked([sys.executable, "-c", 'import json,pathlib,vllm; from importlib.metadata import distribution; '
                     'print(json.dumps([str(pathlib.Path(vllm.__file__).parent),str(distribution("vllm")._path)]))'],
                    "runtime-source.log", cwd=H)
            src_s, srcd_s = json.loads((out / "runtime-source.log").read_text().splitlines()[-1])
            src, srcd = Path(src_s), Path(srcd_s)
        version = next(r.split(": ", 1)[1] for r in (srcd / "METADATA").read_text().splitlines()
                       if r.startswith("Version: "))
        sp, pack, tmp = work / "sp", work / "pack", work / "tmp"
        sp.mkdir(parents=True)
        pack.mkdir()
        tmp.mkdir()
        checked(["cp", "-a", str(src), str(sp / "vllm")], "copy-vllm.log")
        checked(["cp", "-a", str(srcd), str(sp / f"vllm-{version}.dist-info")], "copy-dist.log")
        checked(["tar", "-xzf", str(H / "default-stack.tgz"), "-C", str(pack)], "extract.log")
        moe = pack / "superinfer/kernels/moe_gemm"
        env.update(CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID", TMPDIR=str(tmp),
                   MAX_JOBS=env.get("MAX_JOBS", "4"), TORCH_EXTENSIONS_DIR=str(work / "ext"),
                   SI_MOE_GEMM_DIR=str(moe))
        env["PYTHONPATH"] = ":".join([str(sp), str(pack), str(moe), str(pack / "superinfer/bench"),
                                      str(H), env.get("PYTHONPATH", "")])
        env["SITE_PACKAGES"] = str(sp)
        checked(["bash", "superinfer/align/node_check.sh", "--overlay"], "node_check.log", cwd=pack)
        if "ALIGN-NODE PASS" not in (out / "node_check.log").read_text():
            raise RuntimeError(f"alignment failed for private {sp}, copied from {src}/{srcd}; use a pristine image")
        checked([sys.executable, "-c", 'import sys,vllm,pipeline; print(vllm.__file__); print(pipeline.__file__); '
                 'assert vllm.__file__.startswith(sys.argv[1]+"/"); assert pipeline.__file__.startswith(sys.argv[2]+"/")',
                 str(sp), str(pack)], "imports.log", cwd=work)
        (out / "config.json").write_text(json.dumps({
            "started_monotonic": started, "deadline_build": build_deadline, "deadline_total": deadline,
            "device": dev, "private_sp": str(sp), "source": str(src), "source_dist": str(srcd),
            "local_plumbing": local, "source_manifest": (H / "SHA256SUMS").read_text(),
            "env": {k: env[k] for k in sorted(env) if k.startswith(("SI_", "P0_", "CUDA_", "TORCH_EXTENSIONS"))
                    or k in ("MAX_JOBS", "PYTHONPATH", "TMPDIR")}}, indent=2))
        log("P0 START private runtime aligned")
        checked([sys.executable, str(H / "capture_build.py"), str(out / "build-evidence")], "build.log", cwd=work)
        log("P0 BUILD DONE: " + (out / "build.log").read_text().strip().splitlines()[-1])
        cmd = [sys.executable, str(H / "p0_probe.py"), "--out", str(out / "p0"), "--deadline", str(deadline - 5.0),
               "--build-evidence", str(out / "build-evidence")] + (["--local"] if local else [])
        rc = child(cmd, out / "p0.log", deadline - 3.0, env, work)
        child(["nvidia-smi", "-i", gpu, "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,"
               "clocks_throttle_reasons.active", "--format=csv"], out / "device-after.log", deadline - 2.0)
        verdict = [r for r in (out / "p0.log").read_text().splitlines() if r.startswith("VERDICT P0")]
        log(f"P0 PROBE rc={rc}: {verdict[-1] if verdict else 'no verdict line'}")
    except BaseException as exc:
        log(f"VERDICT P0 INVALID: {type(exc).__name__}: {exc}; partial artifacts retained")
        rc = 1
    finally:
        # Every child process group has exited before this final producer stops.
        log(f"P0 DONE rc={rc}; elapsed={time.monotonic() - started:.3f}s; output={out}")
        manifest(out)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
