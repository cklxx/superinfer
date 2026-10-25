# STATUS — MPK V4.1 gates

Measured on `lead3` at `ba3351c` (packed-w merged in; window closed at 06:30, `main` untouched), 2026-10-26 08:12 CST.
Every number came from the command in the threshold column, in the `LEAD3` worktree on the desktop box.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `{"ops": 901, "wired": 901, "unwired": {}, "plan_gaps": {}, "refused": null}` | every plan op mapped, no gap, full plan resolves | PASS | ba3351c | 08:05 |
| G2 launch path | `2` — line 13 a docstring, line 139 the shard guard added by `4405a05` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | FAIL | ba3351c | 08:04 |
| G3 wall | `0` outside `adapters/mirage/` | hits only under `adapters/mirage/` | PASS | ba3351c | 08:04 |
| G4 two real adapters | `fake 0`; portable `55 passed, 148 deselected` in 61.08 s | fake count 0 and `pytest -q -m portable` green | PASS | ba3351c | 08:00 |
| G5 build env | `exit 1`, 3 REFUSED: CUDA 13.4 `dim3` redefined, gcc 16.2.1 `target_compile_features`, ENV REFUSED summary | refuses on CUDA 13.x and gcc > 14 with the measured reason | PASS | ba3351c | 07:18 |
| G6 CPU path | serve path `2 passed`; `--dry-run` exit 0; `run.jsonl` 2895 lines in `lab/runs/mpk-20261025T231532Z-776daba` | one HTTP request returns real prompt-dependent ids and writes `lab/runs/*/run.jsonl` | PASS | ba3351c | 07:25 |
| G7 device smoke | not measured | tokens return and `metrics()["runtime"] == "mirage"` | BLOCKED: needs device | ba3351c | 08:12 |
| G8 measured run | not measured | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs device | ba3351c | 08:12 |

`scripts/gate.sh` exit 0 at `ba3351c`: 6 smoke rows PASS, `itl_p50_ms` 4.38 serve / 1.39 at 5 draft tokens.

## Notes that change a decision

- G2 is red for the first time, and it went red when `4405a05` (CPU runtime runs one pipeline rank) landed, not
  this cycle. My earlier readings today grepped `main` at `776daba` instead of `lead3`; that is where the 0 came from.
  The lead decides one of two things: change the raise at `bind.py:139` to a named refusal, or narrow the gate text to
  exclude the shard guard. I did not touch either, and no test asserts this count.
- packed-w is fully merged into `lead3` (`ba3351c`), 0 commits ahead. Per-rank weight cost is now 38.27 GB on the
  pipeline split and 45.51 GB on the expert split, against 138.9 GB BF16 per card. Blocker 3 in
  `docs/boot-execution.md` (`weights.py:283`) is closed by that branch.
- Blocker 6 is now staffed: cc-PLAN on `v41-plan`, 5 commits, values measured (`hc_mult 4`, Engram on layers 1 and 14,
  `index_topk 512`, 2048 candidate blocks of 8 from layer 20). It reports hyper-connections need a glue kind
  `hc_mix` that has no SM90 task, so `hc_mult` stays in `_UNMODELED_SPARSE` with that one-line reason.
- cc-GLUE6 owns the registration blocker: `resolve` takes 901/901, but registration stops at `q_b_proj` (32768 output
  columns) and then at cos/sin. Nothing committed there yet since `b60846b`.
- 1×H200 smoke stays GO at `ba3351c`: `bash scripts/run-v41-mpk.sh --smoke`, ≈2 GPU-min plus 15–20 min setup.
- 8×H200 stays NO-GO. Blockers left: registration, `launch.py:161`, `adapters/mirage/bind.py:47`, `deepseek_v4_1.py:262-280`.
- ckl (RTX 4070) is an environment verdict only: CUDA 13.4 and gcc 16.2.1 are the two mismatches G5 refuses by name.
