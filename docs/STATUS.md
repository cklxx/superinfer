# STATUS — MPK V4.1 gates

Measured on `lead3` at `9ece678` (window closed; nothing merged to `main` this cycle), 2026-10-26 07:33 CST.
Every number came from the command in the threshold column, on the desktop box.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `{"ops": 901, "wired": 901, "unwired": {}, "plan_gaps": {}, "refused": null}` | every plan op mapped, no gap, full plan resolves | PASS | 9ece678 | 07:31 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | 9ece678 | 07:14 |
| G3 wall | `0` outside `adapters/mirage/` | hits only under `adapters/mirage/` | PASS | 9ece678 | 07:14 |
| G4 two real adapters | `fake 0`; portable `36 passed, 146 deselected` in 17.35 s | fake count 0 and `pytest -q -m portable` green | PASS | 9ece678 | 07:22 |
| G5 build env | `exit 1`, 3 REFUSED: CUDA 13.4 `dim3` redefined, gcc 16.2.1 `target_compile_features`, ENV REFUSED summary | refuses on CUDA 13.x and gcc > 14 with the measured reason | PASS | 9ece678 | 07:18 |
| G6 CPU path | serve path `2 passed`; `--dry-run` exit 0; `run.jsonl` 2895 lines in `lab/runs/mpk-20261025T231532Z-776daba` | one HTTP request returns real prompt-dependent ids and writes `lab/runs/*/run.jsonl` | PASS | 9ece678 | 07:25 |
| G7 device smoke | not measured | tokens return and `metrics()["runtime"] == "mirage"` | BLOCKED: needs device | 9ece678 | 07:33 |
| G8 measured run | not measured | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs device | 9ece678 | 07:33 |

## Notes that change a decision

- G1 is unchanged since `5cd0008`: 901 of 901 wired, zero plan gaps, nothing refused. The canonical command is
  `PYTHONPATH=. .venv/bin/python -m superinfer.mpk.adapters.mirage.wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json`.
- Resolving is not registering. `resolve` accepts 901/901, but registration stalls at `q_b_proj` (32768 output columns) and
  then at cos/sin, so the full plan cannot compile for a card yet. This is the top 8-card blocker and cc-GLUE6 owns it.
- `packed-w` holds 5 commits that cut per-rank weight cost: 45.51 GB expert-parallel, 38.27 GB pipeline, against 138.9 GB
  BF16 per card. cc-NOFAKE is merging `lead3` into it now to keep one multi-rank design; review debt is 5 commits until then.
- 8-card rental stays NO-GO. `docs/boot-execution.md` names five blockers: registration, `weights.py:283`,
  `launch.py:161`, `adapters/mirage/bind.py:47`, `deepseek_v4_1.py:262-280`.
- 1×H200 smoke stays GO at `9ece678` or later: `bash scripts/run-v41-mpk.sh --smoke`, ≈2 GPU-min plus 15–20 min setup.
- ckl (RTX 4070) is an environment verdict only: CUDA 13.4 and gcc 16.2.1 are the two mismatches G5 refuses by name.
