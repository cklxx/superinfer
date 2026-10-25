# STATUS — MPK V4.1 gates

Measured on `lead3` at `1802bdc` (lead merged packed-w, launch-n and v41-plan into lead3; the 05:00-06:30 window is
closed, so `main` stays at `776daba`), 2026-10-26 07:43 CST. All times are the desktop clock.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `{"ops": 901, "wired": 901, "unwired": {}, "plan_gaps": {}, "refused": null}` | every plan op mapped, no gap, full plan resolves | PASS | 1802bdc | 07:41 |
| G1b registration | worker-measured `REGISTER-ONLY PASS: 901 of 901 ops registered`, then `98 of 98` on a 4-layer synthetic dir | full plan registers on the native core | PASS (worker-measured, see note) | 1802bdc | 07:20 |
| G2 launch path | `2` — line 13 a docstring, line 139 the shard guard from `4405a05` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | FAIL | 1802bdc | 07:40 |
| G3 wall | `0` outside `adapters/mirage/` | hits only under `adapters/mirage/` | PASS | 1802bdc | 07:40 |
| G4 two real adapters | `fake 0`; portable `55 passed, 155 deselected` in 62.78 s | fake count 0 and `pytest -q -m portable` green | PASS | 1802bdc | 07:42 |
| G5 build env | `exit 1`, 3 REFUSED: CUDA 13.4 `dim3` redefined, gcc 16.2.1 `target_compile_features`, ENV REFUSED summary | refuses on CUDA 13.x and gcc > 14 with the measured reason | PASS | 1802bdc | 07:18 |
| G6 CPU path | serve path `2 passed`; `--dry-run` exit 0; `run.jsonl` 2895 lines in `lab/runs/mpk-20261025T231532Z-776daba` | one HTTP request returns real prompt-dependent ids and writes `lab/runs/*/run.jsonl` | PASS | 1802bdc | 07:25 |
| G7 device smoke | not measured | tokens return and `metrics()["runtime"] == "mirage"` | BLOCKED: needs device | 1802bdc | 07:43 |
| G8 measured run | not measured | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs device | 1802bdc | 07:43 |

`scripts/gate.sh` exit 0 at `ba3351c`: 6 smoke rows PASS, `itl_p50_ms` 4.38 serve and 1.39 at 5 draft tokens.

## Notes that change a decision

- Registration is closed. The two refusals were the linear grid (32768 columns had no 96- or 64-task grid, now 256
  columns a task, 128 tasks) and the RoPE tables (five readers now get fp32 tables from `plan.derived`). A third fix
  was native: `0003-linear-swapab-view-output.patch`, because `register_linear_swapAB_hopper_task` dereferenced a
  null owner on a `split` view and crashed in `register_task` at `wv_group#10`.
- I could not reproduce G1b in the `LEAD3` worktree: the native core is not built there
  (`libabstract_subexpr.so` missing). The worker command needs `CUDA_HOME=~/.cache/superinfer/cuda-12.8`,
  `PYTHONPATH=$PWD:/tmp/mpknative-z3` and patches 0001-0003. Treat G1b as one worker's measurement until a second
  box reproduces it; the rental setup step A builds exactly that.
- Weight budget on 8 ranks is measured, not argued: max HBM 38,320,153,600 B (38.32 GB) per pipeline rank against
  the 119.85 GB budget, and 38.27 GB versus 138.88 GB BF16 per shard. Blocker 3 and blocker 5 in
  `docs/boot-execution.md` are closed by that.
- `launch.py:161` is closed too: it no longer refuses `--mpk-ranks 8`; the refusal that remains is `bind.py:139`.
- G2 is red because of that same `bind.py:139` shard guard plus a docstring line. The gate text wants 0. The lead picks
  one of two: change the raise to a named refusal, or narrow the gate text. No test asserts the count. I did not touch
  either. My first reading today grepped `main` instead of `lead3`, which is where the earlier 0 came from.
- Blocker 6 is the one that blocks T7, not the rental for numbers: no key leaves `_UNMODELED_SPARSE`, because
  hyper-connections (`hc_mix`), Engram (`engram_gate`) and the candidate block mask (`candidate_block_max`) have no
  SM90 task. So the plan does not compute V4.1's arithmetic, and first-token equality with the offline path cannot
  hold even after all the other blockers fall.
- Found, not fixed: `adapters/cpu/runtime.py` `_inv_freq` applies YaRN at `rope_theta` on every layer, while DeepInfer's
  window layers use plain RoPE. The CPU equality tests still pass because both sides run the same CPU maths.
- ckl (RTX 4070) is an environment verdict only: CUDA 13.4 and gcc 16.2.1 are the two mismatches G5 refuses by name.
