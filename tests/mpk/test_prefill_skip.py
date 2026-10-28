"""wire.prefill_skip over a stand-in DSpark step graph task graph (task_graph_rank<r>.json's all_tasks): the draft and
back parts' tasks and the draft block's token row skip in a prefill pass before the prompt's last, the target, the
front and eagle3_commit run, and a running task that reads a skipped output is refused by name, as is a skipped task
that reads what a later skipped task writes (prefill_skip_check runs both on a graph); the bit table the compile
appends for them."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.adapters.mirage.runtime.persistent_kernel import prefill_skip_code
from superinfer.mpk.port import WiringError


def task(outputs: list[str], inputs: list[str] = (), task_type: int = 1) -> dict:
    return {"task_type": task_type, "outputs": [{"base_ptr": n} for n in outputs],
            "inputs": [{"base_ptr": n} for n in inputs]}


GRAPH = [
    task([], task_type=10),  # begin task graph
    task(["op1300_lm_head_logits"]),  # target
    task(["output_token"], ["op1300_lm_head_logits"]),
    task(["p1_op0_dspark_accept_dspark_accepted", "p1_op0_dspark_accept_dspark_golden"], ["output_token"]),  # front
    task(["p1_op5_swa_kv_store_dspark_swa_l40"], ["p1_op0_dspark_accept_dspark_golden"]),
    task(["dspark_block_tokens"], ["p1_op0_dspark_accept_dspark_golden"], task_type=273),
    task(["p2_op1_embedding_x"], ["dspark_block_tokens"], task_type=101),  # draft
    task(["p2_op98_lm_head_logits"], ["p2_op1_embedding_x", "p1_op5_swa_kv_store_dspark_swa_l40"]),
    task(["p3_op1_dspark_markov_head_dspark_markov_logits_0"], ["p2_op98_lm_head_logits"]),  # back
    task(["p3_op20_dspark_collect_dspark_drafts"], ["p3_op1_dspark_markov_head_dspark_markov_logits_0"]),
    task(["meta_num_new_tokens", "dspark_prev_drafts"],  # eagle3_commit
         ["output_token", "p3_op20_dspark_collect_dspark_drafts", "p1_op0_dspark_accept_dspark_accepted"], 236),
]


def test_the_draft_and_back_parts_skip_and_the_commit_runs():
    said = []
    assert wire.prefill_skip({"all_tasks": GRAPH}, say=said.append) == [5, 6, 7, 8, 9]
    assert said == ["PREFILL-SKIP: 5 of 11 tasks skip in a prefill pass before the prompt's last (draft 2, back 2, "
                    "block tokens 1); the target, the front and eagle3_commit run"]


def test_a_running_task_that_reads_a_skipped_output_is_refused():
    graph = [*GRAPH, task(["op1301_argmax_partial_partial_value"], ["p2_op98_lm_head_logits"], 259)]
    with pytest.raises(WiringError, match=r"task 11 \(type 259, writes op1301_argmax_partial_partial_value\) runs and "
                                          r"reads p2_op98_lm_head_logits, which a skipped task writes"):
        wire.prefill_skip({"all_tasks": graph}, say=lambda _: None)


def test_the_bit_table_holds_one_bit_a_skipped_position():
    assert prefill_skip_code([0, 33, 65, 95]) == "\n__device__ unsigned int mpk_prefill_skip_bits[3] = {1,2,2147483650};\n"


def view(name: str, offset: int, rows: int = 2, cols: int = 4, stride: int = 8) -> dict:
    return {"base_ptr": name, "dims": [rows, cols], "strides": [stride, 1], "offset": offset}


def test_a_skipped_read_of_a_later_skipped_write_is_refused_and_disjoint_columns_are_not():
    # draft task 6 reads columns 4..7 of p2_op2_x, which draft task 12 (later in the pass) writes: with the skip, the
    # last prefill pass would read an older pass's columns; the same read of columns 0..3, which no later task writes,
    # is the pass's own
    def graph(offset: int) -> dict:
        tasks = [dict(t) for t in GRAPH]
        tasks[6] = {**tasks[6], "inputs": [*tasks[6]["inputs"], view("p2_op2_x", offset)]}
        return {"all_tasks": [*tasks, {"task_type": 1, "outputs": [view("p2_op2_x", 4)], "inputs": []}]}

    assert wire.prefill_skip(graph(0), say=lambda _: None) == [5, 6, 7, 8, 9, 11]
    with pytest.raises(WiringError, match=r"task 6 \(type 101\) reads p2_op2_x before task 11, skipped too, writes it "
                                          r"in the pass: the skip would leave it an older pass's value"):
        wire.prefill_skip(graph(4), say=lambda _: None)


def test_the_check_passes_a_step_graph_and_names_a_refused_one(tmp_path):
    good, bad = tmp_path / "task_graph_rank0.json", tmp_path / "task_graph_rank1.json"
    good.write_text(json.dumps({"all_tasks": GRAPH}))
    bad.write_text(json.dumps({"all_tasks": [*GRAPH, task(["op1301_x"], ["p2_op98_lm_head_logits"], 259)]}))
    done = subprocess.run([sys.executable, "-m", "superinfer.mpk.adapters.mirage.prefill_skip_check", str(good)],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.splitlines()[-1] == "PREFILL-SKIP-CHECK: PASS 1 of 1 graphs"
    done = subprocess.run([sys.executable, "-m", "superinfer.mpk.adapters.mirage.prefill_skip_check", str(good),
                           str(bad)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 1 and done.stdout.splitlines()[-1] == "PREFILL-SKIP-CHECK: FAIL 1 of 2 graphs"
    assert f"PREFILL-SKIP-CHECK FAIL {bad}: MPK wiring: prefill skip: task 11" in done.stdout
