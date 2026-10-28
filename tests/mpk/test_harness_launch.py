"""Black-box C6 source gate: checked launches pass; deleting the check must fail at file:line."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/harness_launch.py"


def scan(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), "--root", str(root)], capture_output=True, text=True, timeout=20)


def test_checked_launch_and_removed_check(tmp_path: Path) -> None:
    source = tmp_path / "superinfer/mpk/example/one_harness.cu"
    source.parent.mkdir(parents=True)
    text = """#include "harness_launch.cuh"
// unused<<<1, 1>>>();
char const *message = R"tag(unused<<<1, 1>>>();)tag";
void run() {
  if (enabled) SI_CUDA_LAUNCH(kernel<int, 2><<<grid, threads>>>(x,
      y));
  else SI_CUDA_LAUNCH(other<<<1, 32>>>());
}
"""
    source.write_text(text)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "probe.cu").write_text('#include "../harness_launch.cuh"\n#define RUN(P) \\\n  SI_CUDA_LAUNCH(kernel<P, 2><<<1, 32>>>());\n')
    good = scan(tmp_path)
    assert good.returncode == 0, good.stdout + good.stderr
    assert "HARNESS-LAUNCH: PASS 3 checked launches in 2 sources" in good.stdout
    # Preserve the launch, remove only its checked wrapper: this must not become a PASS.
    source.write_text(text.replace("SI_CUDA_LAUNCH(other<<<1, 32>>>());", "other<<<1, 32>>>();"))
    bad = scan(tmp_path)
    assert bad.returncode == 1, bad.stdout + bad.stderr
    assert "HARNESS-LAUNCH: FAIL superinfer/mpk/example/one_harness.cu:7:" in bad.stdout
    assert "HARNESS-LAUNCH: PASS" not in bad.stdout


def test_empty_or_delayed_check_fails(tmp_path: Path) -> None:
    empty = scan(tmp_path)
    assert empty.returncode == 1 and "no CUDA launches found" in empty.stdout
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    path = scripts / "probe.cu"
    for statement in (
        "first<<<1, 32>>>(); second<<<1, 32>>>(); cudaGetLastError();",
        "SI_CUDA_LAUNCH(first<<<1, 32>>>(); second<<<1, 32>>>());",
    ):
        path.write_text('#include "harness_launch.cuh"\nvoid run() { ' + statement + " }\n")
        bad = scan(tmp_path)
        assert bad.returncode == 1, bad.stdout + bad.stderr
        assert "HARNESS-LAUNCH: FAIL scripts/probe.cu:2:" in bad.stdout
        assert "HARNESS-LAUNCH: PASS" not in bad.stdout
