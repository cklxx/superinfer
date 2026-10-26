# STATUS — MPK V4.1 gates

Measured on `lead3` at `b7d9eef` (Task 3 TP/EP cut, Task 4 world-8 CPU group, node-preflight fix), 2026-10-26 11:18 CST.
Every number came from the command in the threshold column, run in this worktree.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | 901 ops, `resolve` 901 steps, `plan_gaps 0`, `UNWIRED_GLUE 0` (589 ops carry `op.kernel`, 312 glue by name) | every plan op mapped or named, full plan resolves | PASS | b7d9eef | 11:11 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | b7d9eef | 11:10 |
| G3 wall | `0` outside `adapters/mirage/`, `87` inside | hits only under `adapters/mirage/` | PASS | b7d9eef | 11:10 |
| G4 two real adapters | `fake 0`; portable `62 passed, 197 deselected` in 44.5 s; full `186 passed, 73 skipped, 0 failed` in 116.6 s | fake count 0 and `pytest -q -m portable` green | PASS | b7d9eef | 11:16 |
| G5 build env | exit `1`, 4 REFUSED lines (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no python at /workspace/v312, no `libz3.so`) | refuses on the measured mismatch | PASS | b7d9eef | 11:10 |
| G6 CPU path | `tests/mpk/test_serve_path.py` 2 passed | one HTTP request returns real prompt-dependent ids and writes a run log | PASS | b7d9eef | 11:12 |
| G7 device smoke | preflight on the **release config** `0` violations (546 ops checked, in 2048 / out 256) and on the H200 fixture `0` (58 checked); 64.776 GB per rank over 8 ranks | tokens return and `metrics()["runtime"] == "mirage"` | PARTIAL: the pre-rental half is green on the config the rental boots; the smoke itself is still open for the real W4A8 weights | b7d9eef | 11:12 |
| G8 measured run | not measured | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs device | b7d9eef | 11:12 |

## Notes that change a decision

- The `q_a_norm` 1280 compile death is gone at the config that will actually boot: `preflight-graph.py --config` the release `config.json`, `--seq-len 2048 --max-new 256`, prints `901 ops, 546 checked, 0 violations` (was 40 violations, one per layer). The 4-layer H200 fixture prints `98 ops, 58 checked, 0 violations`.
- Two independent memory numbers agree, and the difference is nameable: `python -m superinfer.mpk.builders.tp_shard` gives `64.776 GB` per rank with `lm_head` rows cut 1/8, `scripts/8card/mem.py` gives `65.93 GB` with `lm_head` replicated. The gap is the `lm_head` replica, `1.155 GB`. 8 cards hold 66 GB each of 143 GB, so 77 GB per card is left for KV and activations.
- The shard maths is now proven on CPU before a card is paid for: `CPUGroupRuntime` runs the (8, 8, 8) plan as 8 in-process
  ranks holding only their own slices, and `tests/mpk/test_cpu_group.py` asserts the world-8 logits are int32-identical to
  world 1 (`torch.equal` on the bit view, not a tolerance). The lead checked the test can fail: a dropped rank shows
  229110 differing logits, per-head attention reverted shows 75243.
- Ranks 3 and 7 carry 264 B more than the rest, and it is benign: `layers.14.engram.embed` has 384016682 rows, which 8 does not divide, so two ranks take one spare row (256 B of weight, 8 B of scale). The scale grid is one row by 8 blocks of 32 columns, so a row-level cut cannot straddle an FP8 scale block. `layers.1`'s table divides exactly and shows no difference.
- `tp_shard` cuts `lm_head` rows, so logits are partial on every rank and one `argmax_allreduce` finishes them: 81 allreduce ops at 40 layers, 982 rank ops (901 + 81).
- The W4A8 weight path is the one gate between here and a rental: the SM90 tasks read BF16 operands, so the real MXFP8/MXFP4 checkpoint still dies at `map_parameters`. `o55W4A8` is on the packed-operand patch (`scripts/mirage-native-patches/0004-v41-sm90-packed-operand-tasks.patch`), last file write 11:11.
- The on-node preflight could not report the native import at all: `scripts/node-preflight.sh` imported `_mirage_unavailable` from `superinfer.mpk.builders.bind`, which the T3 port refactor moved to `superinfer.mpk.adapters.mirage.bind`. It printed `ImportError: cannot import name _mirage_unavailable` and a FAIL, so on a healthy node it would have failed for the wrong reason. Fixed in this commit: the same run now prints `native import  FAIL (no CUDA device)`, which is the truthful reason on a laptop.
- lead3's worktree is dirty by design: `adapters/cpu/runtime.py`, `builders/tp_shard.py`, `builders/weights.py` and the new `tests/mpk/test_cpu_group.py` are the in-flight world-8 CPU group work. The 186-passed number above includes them, uncommitted.
- Spend unchanged at $3.48; no rental made this cycle.

## The q_a_norm 1280 compile error is closed (lead3 `021251e`)

`rmsnorm_hopper.cuh:32-34` copies the whole row when the even split is under a 32-bit copy (1280 / 256 * 2 = 10
bytes). The fix is in the copied runtime header, which the JIT compiles against; `scripts/mirage-native-patches/`
patches only Mirage's own sources and would not reach it. nvcc 12.8 + g++-14 on this box: the `e89673f` header
fails the static_assert at 1280 for sm_90a, the new one compiles. Preflight is 0 on both configs and
`tests/mpk/test_preflight_graph.py` pins it.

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
