"""PREFILL-CHECK (superinfer/mpk/adapters/cpu/prefill_check.py): on the CPU runtime, a prompt prefilled in 8-row
passes (chunked prefill, O3) decodes the same ids as the prompt prefilled one token per pass, through two dense and
two compressed layers with an indexer. No GPU."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_a_prompt_in_8_row_passes_decodes_like_one_token_per_pass(tmp_path):
    done = subprocess.run([sys.executable, "-m", "superinfer.mpk.adapters.cpu.prefill_check", "--root",
                           str(tmp_path / "tiny"), "--prompt", "21", "--steps", "2"], cwd=ROOT, capture_output=True,
                          text=True, timeout=600)
    last = done.stdout.strip().splitlines()[-1]
    assert done.returncode == 0, done.stdout + done.stderr
    assert last.startswith("PREFILL-CHECK: PASS rows 8, 21-token prompt: ids equal over prefill + 2 decode steps"), last
    assert "compress ratios [0, 0, 2, 2]" in done.stdout
