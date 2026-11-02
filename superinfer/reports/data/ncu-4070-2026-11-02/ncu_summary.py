# SPDX-License-Identifier: Apache-2.0
"""Per-kernel NCU summary from .ncu-repz files (needs `ncu` on PATH).

    python ncu_summary.py pipeline.ncu-repz ring.ncu-repz > kernels.md
"""

import csv
import io
import subprocess
import sys

STALLS = ("long_scoreboard", "short_scoreboard", "mio_throttle", "barrier", "wait",
          "math_pipe_throttle", "sleeping", "branch_resolving", "not_selected",
          "selected", "membar", "lg_throttle", "dispatch_stall", "no_instructions",
          "drain", "imc_miss", "misc", "tex_throttle")
PLAIN = {
    "duration_us": "gpu__time_duration.sum",
    "regs": "launch__registers_per_thread",
    "block": "launch__block_size",
    "grid": "launch__grid_size",
    "occupancy_theor_pct": "sm__maximum_warps_per_active_cycle_pct",
    "occupancy_achieved_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "issue_active_pct": "sm__issue_active.avg.pct_of_peak_sustained_elapsed",
    "ipc_per_smsp": "smsp__issue_active.avg.per_cycle_active",
    "inst": "smsp__inst_executed.sum",
    "dram_read_pct": "dram__bytes_read.sum.pct_of_peak_sustained_elapsed",
    "dram_read_bytes": "dram__bytes_read.sum",
    "smem_ld_req": "smsp__sass_inst_executed_op_shared_ld.sum",
    "smem_st_req": "smsp__sass_inst_executed_op_shared_st.sum",
    "smem_ld_wavefronts": "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
    "smem_st_wavefronts": "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
    "smem_ld_conflicts": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "smem_st_conflicts": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
}


def num(v):
    try:
        return float(v.replace(",", ""))
    except ValueError:
        return None


def rows(report):
    text = subprocess.run(["ncu", "--import", report, "--page", "raw", "--csv"],
                          check=True, capture_output=True, text=True).stdout
    table = list(csv.reader(io.StringIO(text)))
    head = table[0]
    return [dict(zip(head, r)) for r in table[2:]]  # row 1 holds units


def summarize(r):
    out = {"kernel": r["Kernel Name"].split("(")[0].split("<")[0].split("::")[-1]}
    for k, m in PLAIN.items():
        out[k] = num(r.get(m, "")) if m in r else None
    samples = {s: num(r.get(f"smsp__pcsamp_warps_issue_stalled_{s}", "0")) or 0 for s in STALLS}
    total = sum(samples.values()) or 1
    out["stall_share"] = {s: samples[s] / total for s in STALLS if samples[s] / total >= 0.01}
    for kind in ("ld", "st"):
        req, conf = out[f"smem_{kind}_req"], out[f"smem_{kind}_conflicts"]
        out[f"smem_{kind}_conflicts_per_req"] = conf / req if req else None
    return out


def main():
    for report in sys.argv[1:]:
        for r in rows(report):
            s = summarize(r)
            print(f"\n## {s.pop('kernel')} ({report})")
            shares = s.pop("stall_share")
            for k, v in s.items():
                print(f"- {k}: {v:.4g}" if isinstance(v, float) else f"- {k}: {v}")
            print("- stall share of sampled warps: " + ", ".join(
                f"{k} {v:.1%}" for k, v in sorted(shares.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
