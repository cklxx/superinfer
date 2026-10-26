# STATUS — MPK V4.1 gates

Measured on `lead3` at `fea7f88` (wcheck + preflight + main merged), 2026-10-26 10:25 CST.
Every number came from the command in the threshold column, run in this worktree.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | ops 901, wired 901, `plan_gaps {}`, `refused null` | every plan op mapped or named, full plan resolves | PASS | fea7f88 | 10:23 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | fea7f88 | 10:23 |
| G3 wall | `0` outside `adapters/mirage/`, `87` inside | hits only under `adapters/mirage/` | PASS | fea7f88 | 10:23 |
| G4 two real adapters | `fake 0`; portable `58 passed, 189 deselected` in 43.6 s; full `174 passed, 73 skipped, 0 failed` | fake count 0 and `pytest -q -m portable` green | PASS | fea7f88 | 10:24 |
| G5 build env | exit `1`, 4 REFUSED lines (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no py3.12 at /workspace, no `libz3.so`) | refuses on the measured mismatch | PASS | fea7f88 | 10:24 |
| G6 CPU path | `tests/mpk/test_serve_path.py` 2 passed | one HTTP request returns real prompt-dependent ids and writes a run log | PASS | fea7f88 | 10:24 |
| G7 device smoke | preflight: release config `0` violations (was 40), H200 fixture `0`; 8 tokens on the bf16 fixture on one H200 | tokens return and `metrics()["runtime"] == "mirage"` | PASS on the fixture; open for the real W4A8 weights | 021251e | 11:05 |
| G8 measured run | not measured | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs device | fea7f88 | 10:26 |

## The q_a_norm 1280 compile error is closed (lead3 `021251e`)

`rmsnorm_hopper.cuh:32-34` copies the whole row when the even split is under a 32-bit copy (1280 / 256 * 2 = 10
bytes). The fix is in the copied runtime header, which the JIT compiles against; `scripts/mirage-native-patches/`
patches only Mirage's own sources and would not reach it. nvcc 12.8 + g++-14 on this box: the `e89673f` header
fails the static_assert at 1280 for sm_90a, the new one compiles. Preflight is 0 on both configs and
`tests/mpk/test_preflight_graph.py` pins it.

## Notes that change a decision

- The weight path now has one RoPE table per layer: `wcheck` merged after a real conflict. Compressed layers
  rotate at `compress_rope_theta` with yarn, window and MTP layers at `rope_theta` without; the single-theta
  table was off by 0.605 on window layers and 2.0 on compressed layers (GLUE6's measurement). This is the
  first numerics fault found on the path G7 would measure, and it is now closed on both adapters.
- `fix/tma-align` in the GLUE6 worktree is fully superseded: its tiling commit is byte-identical to lead3's
  `_linear_tasks`, and its other two commits are already in lead3's history. No merge was needed.
- main took `fix/tma-align` and then `fix/moe-grid` outside the 05:00-06:30 window; both are green and stay.
  Seven main commits (the 8-card brief, the runbook, the MoE grid split, H200 first tokens) are still
  unpushed: `origin/main` is `eddf3e8`, local main is `8b69b87`. They reach origin at the next window.
- lead3 is `fea7f88` with main inside it, so there is one forward path again.
- The 8-card design's scripts are tracked at `scripts/8card/mem.py` and `lat.py`; rerun from the repo they give
  509.32 GB stored, and for (8,8,8) 64.78 GB per card, 3.662 GB a token, 1.520 ms.
- Spend unchanged: $3.48 across three H200 rentals (`docs/cost-ledger.md`). No rental was made this cycle.

## 2026-10-26 — the single-card smoke is done, the W4A8 path is the next gate

- **Measured on one rented H200**: the V4.1 plan registers (`sm_cnt: 132`), the megakernel compiles and
  launches, `/v1/completions` returns 8 tokens (`backend: V41Backend`). Warm decode on the 4-layer
  fixture: 1529 / 2009 / 2372 tok/s, ITL p50 0.63 / 0.47 / 0.40 ms. The fixture is bf16 and random, so
  these numbers prove the path, not the model (docs/reports/h200-first-tokens.md).
- **Three real defects found and fixed on the way**: the plan declared RoPE `cos`/`sin` tables that
  nothing built (`4e41b80`); the narrow linear tiles handed TMA a 2-byte-aligned base (`5faa8fa`); the
  MoE grids split on the wrong axes, so experts were recomputed or skipped (`821baae`).
- **The real checkpoint cannot load yet**: it is MXFP8 (dense) + MXFP4 (experts) with E8M0 scales, and
  every owned SM90 task is bf16-only (docs/checkpoint-v41.md:90-96). `docs/checklist-w4a8-mpk.md` turns
  that into gates G0–G7: measure the storage map from shard headers, one conversion script, the plan's
  dtype policy, a decode-faithful fixture (40 layers, real shapes, one token per step), SM90 tasks that
  take W4A8, rehearsed pre-flight scripts, a fixed single-card protocol, and only then multi-card.
- **Branch hygiene**: main, `lead3` (the integration line) and `w4a8` (the checklist) are the only
  branches; 3 worktrees, 2 live leads, no rented instance, $5.76 spent today.
