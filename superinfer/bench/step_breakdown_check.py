# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check CLI accounting for a third graph, process alias, and late submission.

CPU-only, stdlib. --mutant restores the omitted-graph bug and must fail.
The small SQLite fixture retains target/draft spans, a third graph in a gap,
overlapping runtime correlation IDs across processes, and a device memset.
"""

import argparse
import csv
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mutant", action="store_true")
    args = parser.parse_args()
    script = Path(__file__).with_name("step_breakdown.py")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db = sqlite3.connect(root / "trace.sqlite")
        db.executescript("""
            CREATE TABLE StringIds(id,value);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(
                globalTid,correlationId,nameId,start,end);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                start,end,correlationId,shortName,globalPid,contextId,deviceId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start,end,deviceId);
        """)
        db.executemany(
            "INSERT INTO StringIds VALUES(?,?)",
            [
                (1, "cudaGraphLaunch"),
                (2, "cudaLaunchKernel"),
                (3, "back_half_kernel"),
                (4, "humming"),
            ],
        )
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?,?,?,?,?)",
            [
                (1 << 24, 10, 1, 10, 20),
                (1 << 24, 11, 1, 295, 296),
                (1 << 24, 12, 1, 180, 190),
                (1 << 24, 13, 1, 240, 245),
                (1 << 24, 14, 2, 270, 275),
                ((2 << 24) + 5, 10, 2, 999, 1000),
            ],
        )
        kernels = [
            (100, 120, 10, 3),
            (130, 140, 10, 4),
            (145, 150, 10, 4),
            (300, 320, 11, 3),
            (330, 340, 11, 4),
            (345, 350, 11, 4),
            (200, 210, 12, 4),
            (220, 230, 12, 4),
            (250, 260, 13, 4),
            (280, 290, 14, 4),
        ]
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,?,?,?,?)",
            [(s * 1000, e * 1000, c, n, 1 << 24, 1, 0) for s, e, c, n in kernels],
        )
        db.execute(
            "UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET start=start*1000,end=end*1000"
        )
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES(160000,170000,0)")
        db.commit()
        db.close()
        if args.mutant:
            source = script.read_text()
            old = "all_busy = sum(union_in(kernel_iv, g0, g1) for g0, g1 in gaps)"
            assert source.count(old) == 1
            script = root / "mutant.py"
            script.write_text(source.replace(old, "all_busy = busy"))
        subprocess.run(
            [
                sys.executable,
                "-I",
                str(script),
                str(root / "trace.sqlite"),
                "--steps-csv",
                str(root / "steps.csv"),
                "--launches-csv",
                str(root / "launches.csv"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        with (root / "steps.csv").open() as f:
            step = next(csv.DictReader(f))
        with (root / "launches.csv").open() as f:
            launches = list(csv.DictReader(f))
        launch = next(r for r in launches if r["correlation"] == "10")
        assert float(launch["lead_from_start_us"]) == 90
        assert float(launch["lead_from_end_us"]) == 80
        assert float(step["other_graph_us"]) == 10, step
        assert float(step["device_idle_before_next_api_us"]) == 35, step
        assert float(step["device_idle_us"]) == 115, step
        assert float(step["device_idle_unresolved_us"]) == 10, step
    print("STEP-BREAKDOWN-CHECK PASS")


if __name__ == "__main__":
    main()
