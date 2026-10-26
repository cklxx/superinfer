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
| G7 device smoke | preflight: release config `40` violations, H200 fixture `0` | tokens return and `metrics()["runtime"] == "mirage"` | BLOCKED: q_a_norm 1280 | fea7f88 | 10:26 |
| G8 measured run | not measured | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs device | fea7f88 | 10:26 |

## The one thing that blocks the rental

`scripts/preflight-graph.py --config tests/server/models/checkpoints/deepseek_v4_1/config.json` reports 40
violations, one per layer: `q_a_norm#N task_type=154 (rmsnorm_hopper)` with width 1280, `BYTES_PER_THREAD=10`
against `rmsnorm_hopper.cuh:40`'s `static_assert(BYTES_PER_THREAD % 4 == 0)`. It is a compile error, not a
launch fault: `NUM_THREADS` is the template default 256 (`rmsnorm_hopper.cuh:19`), so 1280 / 256 * 2 = 10 bytes
per thread, and 10 % 16, 10 % 8 and 10 % 4 all fail. The fixture passed every earlier rental because its
`q_lora_rank` is not 1280; the release config's is. A rental now would die in the build, before the first token.

The fix has two shapes, and the cheap one is a header patch in the existing patch set: make `EVEN_SPLIT` false
when the even split leaves fewer than 4 bytes per thread, so the copy falls back to the whole row (2560 bytes,
128-bit copy-async, one short tile) instead of failing the assert. `scripts/mirage-native-patches/` is where
patched vendor files already live, and this box cannot compile CUDA (G5 refuses), so the proof is
`preflight-graph.py` at 0 violations on the release config and 0 on the fixture, plus a test that pins both.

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
