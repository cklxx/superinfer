# STATUS — MPK V4.1 gates

Measured on `main` at `5cd0008` (lead3 merged in the 05:00-06:30 window), 2026-10-26 06:45 CST.
Every number came from the command in the threshold column on the desktop box.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | ops 901, wired 589 by REGISTRARS plus 312 glue by GLUE_KERNELS, `plan_gaps 0`, `UNWIRED_GLUE {}`, `resolve` returns 901 of 901 steps | every plan op mapped, no gap, full plan resolves | PASS | 5cd0008 | 06:24 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | 5cd0008 | 06:30 |
| G3 wall | `0` outside `adapters/mirage/`, `84` inside | hits only under `adapters/mirage/` | PASS | 5cd0008 | 06:30 |
| G4 two real adapters | `fake 0`; portable `36 passed, 146 deselected` in 17.3 s | fake count 0 and `pytest -q -m portable` green | PASS | 5cd0008 | 06:31 |
| G5 build env | `exit 1`, 3 REFUSED lines: CUDA 13.4 `dim3` redefined, gcc 16.2.1 `target_compile_features`, ENV REFUSED summary | refuses on CUDA 13.x and gcc > 14 with the measured reason | PASS | 5cd0008 | 06:31 |
| G6 CPU path | serve path `2 passed`, ids match `Greedy` and differ by prompt; `--dry-run` exit 0; `run.jsonl` 2895 lines | one HTTP request returns real prompt-dependent ids and writes `lab/runs/*/run.jsonl` | PASS | 5cd0008 | 06:39 |
| G7 device smoke | not measured | tokens return and `metrics()["runtime"] == "mirage"` | BLOCKED: needs device | 5cd0008 | 06:39 |
| G8 measured run | not measured | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs device | 5cd0008 | 06:39 |

## Notes that change a decision

- G1 has no code work left: the 78 missing producers (40 `attend_split`, 38 `index_logits`) got real ones, and the five front-end glue kinds now have SM90 tasks (`v41_swa_kv_store_hopper.cuh`, `v41_kv_gather_hopper.cuh`, `v41_index_q_prep_hopper.cuh`, `v41_index_k_store_hopper.cuh`, `v41_kv_compress_hopper.cuh`). `resolve` accepts the full 901-op plan.
- Both worker branches are merged (glue6-kv `af5c858`, glue6-fe `f43ed85` via lead3 `8e63477`). No branch is ahead of `main`, so review debt is zero.
- The 8-card blockers left are launch and weight format, not kernels: MPK drives one device (`superinfer/server/launch.py:161`) and BF16 materialisation is 1102.93 GB, which is 137.87 GB per card split 8 ways.
- The five new front-end kernels were device-tested on SM89 only (26 pass). Nothing has run on SM90 yet; T6 is that test.
- ckl (RTX 4070) stays an environment verdict: CUDA 13.4 and gcc 16.2.1 are the two mismatches G5 refuses by name.
