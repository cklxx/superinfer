"""Host check of the vendored router's accumulator bounds, without CUDA."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "third_party/mirage_mpk/include/mirage/persistent_kernel/tasks"


def test_swapab_initializes_only_its_accumulator_fragment(tmp_path: Path) -> None:
    """Execute the actual initialization with guards for both MMA row sizes.

    The original batch <= 8 path called an eight-float clear on four floats.
    Guards expose that overwrite even though the native CUDA build is absent.
    Only the accumulator declaration/initialization is exercised on the host;
    this does not establish correctness of the complete CUDA kernel.
    """
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("The CPU accumulator-bounds check requires a host C++ compiler")
    header = (TASKS / "hopper/linear_swapAB_hopper.cuh").read_text()
    declaration = re.search(r"float s_frag\[([^\]]+)\];", header)
    assert declaration is not None
    end = header.index("wg_sync<THREADS_PER_WARPGROUP * CONSUMER_WARPGROUPS>(1);", declaration.end())
    initialization = header[declaration.end() : end]
    # Keep the header's padding decision as well as its fragment dimensions.
    rows = re.search(r"constexpr int SMEM_M_SIZE = [^;]+;", header)
    assert rows is not None
    # Include the actual helper to make a return to the old implementation
    # compile and fail on the guards rather than fail on an undefined symbol.
    utilities = (TASKS / "common/utils.cuh").read_text()
    clear = re.search(r"static __device__ __forceinline__ void clear_8_floats\(float \*buffer\) \{.*?\n\}", utilities, re.S)
    assert clear is not None
    host_clear = clear.group().replace("__device__", "").replace("__forceinline__", "inline")
    source = tmp_path / "swapab_fragment.cpp"
    executable = tmp_path / "swapab_fragment"
    source.write_text(
        "#include <cstdio>\n"
        + host_clear
        + "\ntemplate<int BATCH_SIZE> bool check_fragment() {\n"
        + rows.group()
        + "\nconstexpr int NUM_ITER_N = 2;\n"
        + "struct alignas(16) GuardedFragment {\n"
        + "  float before[4];\n"
        + f"  float values[{declaration.group(1)}];\n"
        + "  float after[4];\n"
        + "} storage;\n"
        + "for (float &value : storage.before) value = 9173.0f;\n"
        + "for (float &value : storage.values) value = -17.0f;\n"
        + "for (float &value : storage.after) value = 9173.0f;\n"
        + "auto &s_frag = storage.values;\n"
        + initialization
        + "\n}\n"  # Close the output-atom loop opened by the header.
        + "for (float value : storage.before) if (value != 9173.0f) return false;\n"
        + "for (float value : storage.values) if (value != 0.0f) return false;\n"
        + "for (float value : storage.after) if (value != 9173.0f) return false;\n"
        + "return true;\n}\n"
        + "int main() {\n"
        + "  bool ok = check_fragment<1>() && check_fragment<8>()\n"
        + "         && check_fragment<9>() && check_fragment<16>();\n"
        + '  if (!ok) std::fputs("Accumulator initialization overwrote guards or left values uncleared\\n", stderr);\n'
        + "  return ok ? 0 : 1;\n}\n"
    )
    compiled = subprocess.run(
        [compiler, "-std=c++17", "-O0", str(source), "-o", str(executable)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    executed = subprocess.run([str(executable)], capture_output=True, text=True, check=False)
    assert executed.returncode == 0, executed.stdout + executed.stderr
