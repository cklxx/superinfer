"""Public emitted-artifact checker refuses changes beyond the row pointer."""

import json
import subprocess
import sys


SOURCE = """void _execute_task(TaskDesc const* task_desc, RuntimeConfig const &runtime_config) {
  if (task_desc->task_type == TASK_HC && task_desc->variant_id == 0) {
    apply(runtime_config.qo_indptr_buffer, 5120);
  }
}
void _prefetch_task(TaskDesc const* task_desc) {}
"""
META = """__device__ unsigned int mpk_draft_row_bits[1] = {2};
__device__ int mpk_draft_qo_indptr[2] = {0,5};
"""


def test_emission_cli_normalizes_only_pointer_and_rejects_mutants(tmp_path):
    baseline, fixed = tmp_path / "baseline", tmp_path / "fixed"
    graph = json.dumps({"all_tasks": [{"outputs": []}, {"outputs": [{"base_ptr": "p2_op1_embedding_x", "dims": [5, 5120]}]}]})
    for folder in (baseline, fixed):
        folder.mkdir()
        (folder / "task_graph_rank0.json").write_text(graph)
    (baseline / "test_rank0.cu").write_text(SOURCE)
    correct = SOURCE.replace("runtime_config.qo_indptr_buffer", "task_qo_indptr") + META
    command = [sys.executable, "-m", "superinfer.mpk.adapters.mirage.draft_rows_check",
               str(fixed), "--baseline", str(baseline)]
    cases = [
        (correct, True, "DRAFT-ROWS: PASS"),
        (correct.replace("5120", "5121"), False, "non-pointer task body change"),
        (correct.replace("{2}", "{3}"), False, "does not select exactly"),
        (correct.replace("{0,5}", "{0,4}"), False, "disagree with draft embedding"),
        (correct.replace("task_qo_indptr", "runtime_config.qo_indptr_buffer"), False, "does not consume"),
    ]
    for source, passes, marker in cases:
        (fixed / "test_rank0.cu").write_text(source)
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert (result.returncode == 0) == passes, result.stdout + result.stderr
        assert marker in result.stdout
    (fixed / "test_rank0.cu").write_text(SOURCE)
    result = subprocess.run(command + ["--non-dspark"], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    (fixed / "test_rank0.cu").write_text(SOURCE + "\n")
    result = subprocess.run(command + ["--non-dspark"], capture_output=True, text=True, timeout=60)
    assert result.returncode == 1 and "non-DSpark emission changed" in result.stdout
