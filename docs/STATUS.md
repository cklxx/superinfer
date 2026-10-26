# STATUS — MPK V4.1 gates

Measured on `lead3` at `5066503`, 2026-10-26 16:57-17:30 CST. Every number came from the command in the
threshold column, run in the `superinfer-wt/LEAD3` checkout unless the row names `superinfer-wt/W4A8`.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | full plan `901` ops, `901` wired, `plan_gaps` `{}`, `unwired` `{}`, `refused` = the Engram message | every plan op mapped or named | PASS on coverage | 5066503 | 17:02 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | 5066503 | 17:01 |
| G3 wall | `0` hits outside `adapters/mirage/` | hits only under `adapters/mirage/` | PASS | 5066503 | 17:01 |
| G4 two real adapters | tracked `fake` `0`; portable `102 passed, 265 deselected` in 85.8 s | fake count 0 and portable green | PASS | 5066503 | 17:06 |
| G5 build env | exit `1`, 4 REFUSED (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no python 3.12 at /workspace/v312, no `libz3.so`) | refuses on the measured mismatch | PASS | 5066503 | 17:03 |
| G6 CPU path | `tests/mpk/test_serve_path.py` `2 passed` in 16.2 s, but `scripts/smoke-w4a8.sh --dry-run` ends `SMOKE-W4A8: FAIL MPK wiring: Engram refused` | one HTTP request returns prompt-dependent ids and writes a run log | TEST GREEN, RECIPE RED | 5066503 | 17:12 |
| G7 device smoke | token half proven on a card earlier (8 tokens, HTTP 200, 427.57 tok/s warm). The pre-rental dry run now ends FAIL for the same Engram reason | tokens return and the peak stays inside 0.85 x 141 GB | RECIPE RED | 5066503 | 17:12 |
| G8 measured run | CPU numbers for the (8,8,8) cut in `w4a8` at `953fc44`: 8 ranks of `984` ops, `81` collectives per token, `36.32` GiB weights per rank against `111.62`, `2.809` ms per token at alpha `34.68` us; Engram tables add `366.22` GiB total, `45.78` per rank, so `82.10` of `111.62`. Verdict FAIL, same Engram cause | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs a card and a launchable plan | 953fc44 | 17:14 |

## Notes that change a decision

- Retracted: the previous row said G1 `refused` null. It is not null. `wire.require_engram_support` raises on the real checkpoint, whose config declares `engram_layer_ids: [1, 14]`. `b093d95`, merged as `3e1acef`.
- The guard is correct and stays. What broke is the recipe: `single_card.dry_run_cut` hands the guard's message to the verdict as a FAIL, so a by-design refusal reads as a build break and turns G6 and G7's pre-rental line red.
- Engram is a code gap, not a card gap. The two tables are `366.22` GiB of bf16, `45.78` GiB per rank over 8; with the `36.32` GiB of weights a rank holds `82.10` of its `111.62` GiB budget. A rental has `29.5` GiB of headroom per rank with the tables resident.
- G8's device blocker is unchanged in kind but now has a second half: the real release cut cannot reach registration until the refusal has its own verdict.
- `main` was merged outside the window four times: `a70c83d` 16:11, `9e103ae` 16:21, `5066503` 16:33, on top of the three 15:11 merges. The window is 05:00-06:30.
- Review debt: `w4a8` carries `7ea0ed9` and `953fc44` above `main`. `cx-engram` (`e8837a8`) and `cx-ranks` (`fca6da6`) each carry one audit commit.
- G4 command is tracked-scope: `git grep -i fake` = 0. An unscoped `grep -r` finds `225` hits in gitignored `adapters/mirage/runtime/deps/cutlass/` python.
- `ckl` (RTX 4070 Ti SUPER, CUDA 13.4 / gcc 16) stays an environment verdict only: G5 refuses there with exit `1`.
