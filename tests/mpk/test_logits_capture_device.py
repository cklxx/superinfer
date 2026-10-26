"""Check CUDA tasks directly, including with CPU-only PyTorch.

Cache reset executes on SM80+. Argmax/capture compiles for SM90a, and executes
only on SM90 (CUTLASS's NamedBarrier refuses SM89). No architecture is spoofed.
These are task tests, not full-model inference or determinism acceptance.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "superinfer/mpk/adapters/mirage/runtime"


def _device_cc():
    if os.environ.get("SUPERINFER_RUN_GPU") != "1":
        pytest.skip("needs a device: SUPERINFER_RUN_GPU=1 and a local CUDA device/SDK")
    return subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                          check=True, capture_output=True, text=True).stdout.splitlines()[0].replace(".", "")


def _build(tmp_path, cc, *, capture=False, cache_only=False):
    nvcc = Path(os.environ["CUDA_HOME"]) / "bin/nvcc" if "CUDA_HOME" in os.environ else Path(shutil.which("nvcc") or "nvcc")
    executable = tmp_path / "capture"
    deps = Path(os.environ["MIRAGE_SRC"]) / "deps" if "MIRAGE_SRC" in os.environ else RUNTIME / "deps"
    includes = [RUNTIME, RUNTIME / "include", RUNTIME / "tasks/common", RUNTIME / "include/mirage/persistent_kernel",
                deps / "cutlass/include"]
    command = [str(nvcc), "-O2", "-std=c++17", "--expt-relaxed-constexpr", f"-arch=sm_{cc}", "-DMIRAGE_BACKEND_USE_CUDA",
               *[f"-I{p}" for p in includes],
               str(Path(__file__).with_name("_logits_capture.cu")), "-o", str(executable)]
    if capture:
        command += ["-DMPK_CAPTURE_LOGITS", "-DMPK_CAPTURE_LOGITS_START=2048", "-DMPK_CAPTURE_LOGITS_ROWS=256",
                    "-DMPK_CAPTURE_LOGITS_COLS=512"]
    if cache_only:
        command.append("-DMPK_CACHE_ONLY")
    if os.environ.get("HOST_CXX"):
        command[1:1] = ["-ccbin", os.environ["HOST_CXX"]]
    built = subprocess.run(command, capture_output=True, text=True, timeout=180)
    assert built.returncode == 0, built.stdout + built.stderr
    return executable


def test_stale_cache_changes_attention_rows_and_reset_restores_them(tmp_path):
    cc = _device_cc()
    executable = _build(tmp_path, cc, cache_only=True)
    done = subprocess.run([str(executable)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "request reset restores fresh rows bit for bit" in done.stdout
    print(f"real SM{cc}: {done.stdout.strip()}")


@pytest.mark.parametrize("capture", [False, True])
def test_argmax_capture_compiles_sm90_and_runs_when_supported(tmp_path, capture):
    cc = _device_cc()
    executable = _build(tmp_path, "90a", capture=capture)
    if cc != "90":
        print(f"capture={capture}: compiled SM90a; not executed on real SM{cc}")
        return
    done = subprocess.run([str(executable)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.count("0/256 differing ids") == 4
    print(f"capture={capture}, SM{cc}:\n{done.stdout.strip()}")


def test_native_sm90_launcher_with_capture_binding_compiles(tmp_path):
    _device_cc()  # explicit SDK/device test opt-in; the launcher is compiled only
    import torch

    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm

    params = pkm.PersistentKernel.get_default_init_parameters()
    meta = wire._meta_tensors(torch, 2304, 36, "cpu")
    params.update(target_cc=90, num_workers=4, num_local_schedulers=4, max_seq_length=2304,
                  max_num_pages=36, page_size=64, max_num_batched_requests=1, max_num_batched_tokens=1,
                  meta_tensors=meta)
    pk = pkm.PersistentKernel(**params)
    logits = pk.attach_input(torch.empty((1, 512), dtype=torch.bfloat16, device="meta"), "logits")
    value = pk.new_tensor(dims=(1, 128), dtype=pkm.bfloat16, name="value")
    index = pk.new_tensor(dims=(1, 128), dtype=pkm.int64, name="index")
    pk.argmax_partial_layer(input=logits, output=(value, index), grid_dim=(128, 1, 1),
                            block_dim=(256, 1, 1), vocab_size=512)
    pk.argmax_reduce_layer(input=(value, index), output=pk.attach_input(meta["output_tokens"], "output"),
                           grid_dim=(1, 1, 1), block_dim=(256, 1, 1))
    emitted = pk.kn_graph.generate_task_graph(1, 0)
    source = tmp_path / "launcher.cu"
    source.write_text(emitted["cuda_code"] + pkm.HARD_CODE)
    deps = Path(os.environ["MIRAGE_SRC"]) / "deps" if "MIRAGE_SRC" in os.environ else RUNTIME / "deps"
    nvcc = Path(os.environ["CUDA_HOME"]) / "bin/nvcc" if "CUDA_HOME" in os.environ else Path(shutil.which("nvcc") or "nvcc")
    command = pkm.get_compile_command(
        pk, 90, str(nvcc), str(source), sysconfig.get_path("include"), str(RUNTIME), str(RUNTIME / "include"),
        str(deps), None, None, None, None, str(tmp_path / "launcher.so"), False, False,
        num_workers=4, num_local_schedulers=4, num_remote_schedulers=0)
    command += ["-DMPK_CAPTURE_LOGITS", "-DMPK_CAPTURE_LOGITS_START=2048", "-DMPK_CAPTURE_LOGITS_ROWS=256",
                "-DMPK_CAPTURE_LOGITS_COLS=512", f"-I{deps / 'json/single_include'}"]
    if os.environ.get("HOST_CXX"):
        command[1:1] = ["-ccbin", os.environ["HOST_CXX"]]
    built = subprocess.run(command, capture_output=True, text=True, timeout=180)
    assert built.returncode == 0, built.stdout + built.stderr
    print("real native SM90a launcher + capture init binding: compiled, not executed")
