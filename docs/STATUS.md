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
| G8 measured run | the double-hold defect has a fix on `lead3` (`8ece217`): plan weights laid out once, `load` copies host rows straight in. No command prints the peak; the 61.765 GB figure is arithmetic from `g6-single-card-memory.md`, not output | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs a card | a1ece7f | 15:55 |

## Notes that change a decision

- G7's token half is proven on a card: `docs/reports/h200-first-tokens.md` serves 8 tokens over HTTP, 427.57 tok/s warm. What is unproven is the memory budget at the real fixture, not the launch.
- G8 moved from a code blocker to a device blocker. `8ece217` removes the second weight copy: 18,637 slots, 61,764,920,832 B laid out on torch's meta device, plus KV and workspace about 62.0 GB against a 66 GB target. The relaunch leak is fixed at `80f89b3`. The next measurement needs an H200, not a patch.
- The weak point: no committed command reproduces the 62.0 GB. The number is computed in a commit message. Before the rental, the run should print its own planned weight bytes and refuse above budget.
- `main` was merged three times at 15:11:58 (`fbd16da`, `cb57cc0`, `3e1acef`), 8 h 42 min after the 06:30 close of the merge window. `main` carries the weaker w4a8 fix `3f3fe97` and not `8ece217`, so `main` is green but cannot be what the morning run uses. `lead3` merges at 05:00.
- Disk was 98 percent (12 GB free on /home). Cleared the uv cache: 27 GB free, 95 percent. A native build fits again.
- Review debt cleared: `cdecdfb` (CPU-only pipeline shards) cherry-picked as `a1ece7f` after `tests/mpk/test_ranks.py` `19 passed` and portable `101 passed`. It carries a 4-line guard, 4 regression cases and `docs/reports/cx-ranks-dedupe.md`.
- G4 command is tracked-scope: 225 `fake` hits live in gitignored `adapters/mirage/runtime/deps/cutlass/` python. Our own tracked Python holds 0.
- `ckl` (RTX 4070 Ti SUPER, CUDA 13.4 / gcc 16) stays an environment verdict only: G5 refuses there with exit `1`.
- GPU spend: wrote the first device rows into `lab/runs/ledger.jsonl` (168.9 GPU-minutes, 3.48 USD, three rentals, from the two H200 reports). `lab/runs` is gitignored, so the row lives on the box, not in git.
