"""mpk_profile on a hand-written profile: two workers, a two-link Markov chain (embed, head), four iterations (the
last has no wall time: three are read). Each kind (the per-op prefixes and the chain index dropped) gets one line of
medians over those iterations."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INVALID = 0x7FFFFFFFFFFFFFFE


def task(ty: int, out: str) -> dict:
    return {"task_type": ty, "inputs": [], "outputs": [{"base_ptr": out, "dims": [1, 8]}],
            "trigger_event": INVALID, "dependent_event": INVALID}


def test_every_kind_gets_its_medians_over_the_iterations(tmp_path):
    workers, embed, head = 2, 101, 156
    tasks = [task(0, "-"), task(embed, "p3_op0_dspark_markov_embed_dspark_e_0"),
             task(head, "p3_op1_dspark_markov_head_dspark_markov_logits_0"),
             task(embed, "p3_op7_dspark_markov_embed_dspark_e_1"),
             task(head, "p3_op8_dspark_markov_head_dspark_markov_logits_1")]
    events = [{"event_type": 903, "first_task_id": 1, "last_task_id": 5, "num_triggers": 0}]
    (tmp_path / "task_graph_rank0.json").write_text(json.dumps({"all_tasks": tasks, "all_events": events}))
    # worker 0 runs tasks 1, 3 (the embeds, 1 us), worker 1 tasks 2, 4 (the heads, 5 us); begin_task_graph on worker 0
    buf = np.zeros(1 + 2 * workers * 32, dtype=np.uint64)
    n = [0, 0]

    def rec(w: int, ty: int, start: int, end: int) -> None:
        for kind, at in ((0, start), (1, end)):
            buf[1 + 2 * w + 2 * workers * n[w]] = np.uint64((at << 32) | (ty << 2) | kind)
            n[w] += 1

    for i in range(4):
        t0 = 100_000 * (i + 1)
        rec(0, 10, t0, t0 + 100)
        rec(0, embed, t0 + 200, t0 + 1200)
        rec(0, embed, t0 + 1300, t0 + 2300)
        rec(1, head, t0 + 200, t0 + 5200)
        rec(1, head, t0 + 5300, t0 + 10300)
    buf.tofile(tmp_path / "profile_rank0.bin")
    done = subprocess.run([sys.executable, "-m", "superinfer.mpk.adapters.mirage.mpk_profile", str(tmp_path),
                           "--workers", str(workers)], cwd=ROOT, capture_output=True, text=True, timeout=120)
    lines = done.stdout.splitlines()
    assert lines[-1] == "MPK-PROFILE: PASS 1 rank profile(s) decoded", done.stdout + done.stderr
    kinds = [line for line in lines if ": kind " in line]
    assert kinds[0].startswith("MPK-PROFILE rank 0: kind type 156 -> dspark_markov_head_dspark_markov_logits x2: "
                               "exec per task median 5.00 us (p90 5.00), 0.010 ms per iteration; critical path 0.010 ms (exec "
                               "0.005, holding its queue 0.005, latency 0.000)"), lines
    assert kinds[1].startswith("MPK-PROFILE rank 0: kind embedding -> dspark_markov_embed_dspark_e x2: exec per task "
                               "median 1.00 us (p90 1.00), 0.002 ms per iteration; "), lines
    assert len(kinds) == 2 and all(k.endswith("medians over 3 iterations") for k in kinds)
