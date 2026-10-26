# STATUS — MPK V4.1 gates

Measured on `lead3` at `a1ece7f` (e27860d plus the cherry-picked `cdecdfb` CPU-shard guard), 2026-10-26 15:47-15:55 CST.
Every number came from the command in the threshold column, run in the `superinfer-wt/LEAD3` checkout.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | full plan `901` ops, `901` wired, `plan_gaps` `{}`, `refused` null | every plan op mapped or named | PASS | a1ece7f | 15:50 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | a1ece7f | 15:48 |
| G3 wall | `0` hits outside `adapters/mirage/` | hits only under `adapters/mirage/` | PASS | a1ece7f | 15:48 |
| G4 two real adapters | fake `0` in tracked `superinfer/` `.py`; portable `101 passed, 252 deselected` in 85.7 s; full `252 passed, 98 skipped, 0 failed` in 208.8 s | fake count 0 and portable green | PASS | a1ece7f | 15:54 |
| G5 build env | exit `1`, 4 REFUSED (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no python 3.12 at /workspace/v312, no `libz3.so`) | refuses on the measured mismatch | PASS | a1ece7f | 15:52 |
| G6 CPU path | `tests/mpk/test_serve_path.py` `2 passed` in 5.24 s; `scripts/smoke-w4a8.sh --dry-run` prints a full REPORT with ids | one HTTP request returns prompt-dependent ids and writes a run log | PASS | a1ece7f | 15:51 |
| G7 device smoke | pre-rental: `DRY-RUN PASS` exit `0`, ttft 571.894 ms, itl p50 33.551 / p95 38.16 ms, ids `[1491, 2516, 4737, 8004, 24938, 19968, 31464, 23220]`, deterministic. Device half: tokens returned on the 4-layer fixture, HTTP 200, 8 tokens, 0.26 tok/s cold and 427.57 tok/s warm. The 2048 + 256 fixture climbed 128 to 133.9 GB and OOM'd on launch 6 | tokens return and the peak stays inside 0.85 x 141 GB | TOKENS PASS AT 4 LAYERS, MEMORY UNPROVEN | a1ece7f | 15:51 |
| G8 measured run | the double-hold defect is fixed by `weights.FusedLoader` (`3f3fe97`; the merge of `lead3` into `main` keeps it and drops the duplicate `8ece217`): each checkpoint tensor is copied from the host into its range of one buffer per plan weight. `tests/mpk/_relaunch_memory_probe.py WORK --load-fixture N` prints the peak on a local card; it projects to 63.04 GB for the full fixture | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs a card | a1ece7f | 15:55 |

## Notes that change a decision

- G7's token half is proven on a card: `docs/reports/h200-first-tokens.md` serves 8 tokens over HTTP, 427.57 tok/s warm. What is unproven is the memory budget at the real fixture, not the launch.
- G8 moved from a code blocker to a device blocker. The second weight copy is gone: `weights.FusedLoader` (`3f3fe97`). On the local SM89 card (`tests/mpk/test_fused_load.py`, 2-expert G3 fixture at 2048 + 256), `memory_reserved` after fusion is 43.5 MB over the fused bytes, against a 64 MiB margin. At 8 and 32 experts the device bytes after compile grow 150.38 MB per expert, with a flat 1.27 GB overhead. That projects to 63.04 GB for the full fixture, against a 66 GB target (`docs/reports/g6-single-card-memory.md`). The relaunch leak is fixed at `80f89b3`. The next measurement needs an H200, not a patch.
- `lead3`'s `8ece217` (`PlanWeightBuffers`) fixed the same defect independently. Ruling at the `lead3` -> `main` merge: `main` keeps `FusedLoader`, and `8ece217`'s code and `tests/mpk/test_plan_weight_buffers.py` are dropped.
- `main` was merged three times at 15:11:58 (`fbd16da`, `cb57cc0`, `3e1acef`), 8 h 42 min after the 06:30 close of the merge window.
- Disk was 98 percent (12 GB free on /home). Cleared the uv cache: 27 GB free, 95 percent. A native build fits again.
- Review debt cleared: `cdecdfb` (CPU-only pipeline shards) cherry-picked as `a1ece7f` after `tests/mpk/test_ranks.py` `19 passed` and portable `101 passed`. It carries a 4-line guard, 4 regression cases and `docs/reports/cx-ranks-dedupe.md`.
- G4 command is tracked-scope: 225 `fake` hits live in gitignored `adapters/mirage/runtime/deps/cutlass/` python. Our own tracked Python holds 0.
- `ckl` (RTX 4070 Ti SUPER, CUDA 13.4 / gcc 16) stays an environment verdict only: G5 refuses there with exit `1`.
- GPU spend: wrote the first device rows into `lab/runs/ledger.jsonl` (168.9 GPU-minutes, 3.48 USD, three rentals, from the two H200 reports). `lab/runs` is gitignored, so the row lives on the box, not in git.
