# STATUS — MPK V4.1 gates

Measured on `main` at `5bff0b0` (lead3 merge + w4a8 `36824e5` packed operand path), 2026-10-26 12:19-12:52 CST.
Every number came from the command in the threshold column, run in the `main` checkout.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `901` ops, `resolve` 901 steps, mapped `901`, glue `0`, `plan_gaps []`; 4 keys named in `plan.unmodeled` (`hc_mult`, `engram_layer_ids`, `candidate_topk_blocks`, `quantization_config`) | every plan op mapped or named | PASS | 5bff0b0 | 12:33 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | 5bff0b0 | 12:20 |
| G3 wall | `0` hits outside `adapters/mirage/` | hits only under `adapters/mirage/` | PASS | 5bff0b0 | 12:22 |
| G4 two real adapters | `fake 0`; portable `62 passed, 218 deselected` in 46.6 s; full `190 passed, 90 skipped, 0 failed` in 119.4 s | fake count 0 and `pytest -q -m portable` green | PASS | 5bff0b0 | 12:45 |
| G5 build env | exit `1`, 4 REFUSED lines (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no python at /workspace/v312, no `libz3.so`) | refuses on the measured mismatch | PASS | 5bff0b0 | 12:31 |
| G6 CPU path | `tests/mpk/test_serve_path.py` `2 passed` in 15.7 s | one HTTP request returns real prompt-dependent ids and writes a run log | PASS | 5bff0b0 | 12:38 |
| G7 device smoke | pre-rental half: preflight `901 ops, 546 checked, 0 violations` on the release config and `98 ops, 58 checked, 0` on the H200 fixture; release index maps `46,718` tensors packed, `0` unmapped ops, `277.68 GiB` resident, `packed_refusal None` | tokens return and `metrics()["runtime"] == "mirage"` | PRE-RENTAL PASS: the packed operand path is wired end to end; the smoke itself needs a card | 5bff0b0 | 12:50 |
| G8 measured run | not measured | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs device | 5bff0b0 | 12:52 |

## Notes that change a decision

- The BF16-only blocker is closed. `main` at `5bff0b0` takes the release quantization packed: `weights.release_index()` with the release plan gives `46,718` mapped tensors, `0` unmapped ops, `277.68 GiB` resident, and `packed_refusal(plan, pmap)` returns `None` -- every op that keeps a packed tensor has a packed SM90 task (`linear_swapAB_hopper`, `linear_swapAB_with_residual_hopper`, `moe_w13_linear_sm90`, `moe_w2_linear_sm90`; TaskType 176/177 in `scripts/mirage-native-patches/0004-v41-sm90-packed-operand-tasks.patch`). `tests/mpk/test_packed.py` is `6 passed`, and one of its tests removes `linear_swapAB_hopper` from `PACKED_KERNELS` and gets the refusal by op name and tensor name, so the test can fail.
- The weak point, stated plainly: no device has executed a packed task yet. The proof above is CPU torch maths plus registration coverage. `tests/mpk/test_packed.py` compares the packed load to the widened load on `logits_sha256` and shows `peak_host_bytes` is lower, so the numerics match on CPU; the SM90 kernels are compiled by preflight's static rules, not run. T6 is the first execution.
- G1 changed shape since the last cycle: `resolve` now returns all `901` ops with `op.kernel` set, glue `0` (was `589` mapped / `312` glue by name). `resolve` raises `WiringError` on the first op with no registrar, so a full resolve is a real check, not a count of intent.
- w4a8 `0b8f19d` is 3 commits ahead of `lead3` and unreviewed by the lead: `798a257` the conversion script, `ba17d8b` the plan's one dtype policy, `0b8f19d` the decode-faithful fixture (release layers 0,1,2,3,20,21,24,25, all six layer kinds). Reviewed here in `/tmp/rv11`: `78 passed, 224 deselected`, up from `62`. Merge into `lead3` when its worktree is clean.
- `main` took the `5bff0b0` merge at 12:10, outside the 05:00-06:30 window. Recorded, not repeated.
- `ckl` (RTX 4070, CUDA 13.4 / gcc 16) gives an environment verdict only: G5 refuses there by name with exit `1`. It cannot produce a code verdict.
- Spend unchanged at $3.48; no rental made this cycle. `lead3` worktree is dirty by design with `o55LEAD3`'s in-flight argmax-slots task; `o55W4A8`'s worktree is dirty with its wire and fixture work.
