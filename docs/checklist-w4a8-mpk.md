# Check list: MPK on V4.1-Flash with W4A8 weights, single-card smoke first

Owner: the new o55 (`o55W4A8`). Everything in this file is a gate with a verifier. A gate is closed only
when its verifier passes in the repo, not when someone says it works. No GPU rental until G6 is written
and rehearsed.

The goal, in kailun's words: 用 DeepSeek V4.1 Flash 把 MPK 跑起来，权重用 4 精度，转换走 W4A8；先把
算子、上机脚本、流程全部准备好；先做单卡冒烟，再做其他。

## What is already true (do not redo)

- `docs/checkpoint-v41.md` fixes the on-disk format: dense/attention `F8_E4M3` + `F8_E8M0` scales on 32×32
  blocks; routed experts `I8` holding two FP4 E2M1 per byte + one `F8_E8M0` scale per 32 values; norms,
  gate, embed, head `BF16`; biases `F32`.
- `docs/reports/h200-first-tokens.md`: the plan registers, the megakernel compiles and launches, and
  `/v1/completions` returns 8 tokens on a synthetic **bf16** checkpoint.
- The synthetic checkpoint is not decode-faithful. It was bf16, 4 layers, hidden 2048, random numbers: it
  proves the wiring and the launch, nothing about the real model. G3 exists because of that.

## The gates

**G0 — the storage map is measured, not assumed.** Read the real shard headers (metadata only, no payload
download) and produce a table: tensor group, dtype, shape, scale sibling, bytes. The 475 GB total must be
reproduced by the table to within 1%. If experts on disk turn out to be MXFP8 rather than MXFP4, that is a
finding and the W4A8 plan changes to "convert MXFP8 → MXFP4 offline", not the other way round.

**G1 — the conversion is one script with one contract.** `scripts/convert-w4a8.py`: input the released
checkpoint, output a W4A8 checkpoint in **our** layout, with a manifest that names every tensor group, its
source dtype, its target dtype and the dequant rule. Contract: dense in `F8_E4M3` with block scales,
experts packed MXFP4 with per-32 `E8M0` scales, everything else bf16/f32. The script must be deterministic
(same input, same bytes out) and must fail loudly on an unknown tensor name rather than skipping it.

**G2 — the plan speaks W4A8.** `_PLAN_DTYPE` gains fp8 (and the expert path); `map_parameters` maps a W4A8
checkpoint without a dtype error; the plan's dtype policy is stated in one place, with the reason.

**G3 — the synthetic checkpoint is decode-faithful.** The fixture used for the smoke must mirror the real
release: 40 layers (or a documented subset with every layer's op set identical), the real `hidden 5120`,
64 heads, 1 KV head, head_dim 512, q_lora 1280, o_lora 1024, o_groups 8, moe_inter 2304, 384 experts,
vocab 129280 — dtypes per G0, one token per step, in 2048 / out 256. A test asserts the fixture's plan has
the same op sequence, the same per-op shapes and the same dtypes as the real config's plan; a second test
asserts the decode path consumes exactly one token per step.

**G4 — the SM90 tasks accept W4A8.** The owned linear and MoE tasks currently take bf16 only (this is the
stated reason the real checkpoint cannot run). Each task that reads a weight gets an fp8/FP4 input path, or
a dequantize-on-load path with the cost written down. Every task has a CPU reference test with a known
answer, not just "it runs".

**G5 — pre-flight scripts exist and are rehearsed without a GPU.** `scripts/node-preflight.sh` gains the
dtype checks; `scripts/build-mirage-native.sh` is unchanged and already proven; a W4A8 smoke script and a
bench script exist, both driven by the same fixture generator, both printing one verdict line. Rehearse
them on the laptop: they must fail with a clear message when the card is missing, and pass their dry-run
paths.

**G6 — the single-card smoke protocol is fixed before the card is rented.** One request, batch 1, in 2048,
out 256, greedy, 100 warmup, 3 reps; report TTFT, ITL p50/p95, tok/s, peak HBM, and the first 32 token ids
for determinism, plus `engine`, `runtime` and the plan's dtype. Written into the smoke script's output.

**G7 — multi-card only after G6 is green.** No parallel design work starts before the single-card numbers
exist. `docs/reports/8card-design.md` is a derivation from the single-card baseline, not a substitute for
it.

## Rules

- One lead, one checklist. Do not spawn a crowd of workers; if a gate needs help, say which gate and why.
- Every gate closed with a command whose output is quoted in the commit message or the report.
- No rented GPU until G5 passes and G6 is written. When one is rented, destroy it the moment the numbers
  are recorded.
- If a gate cannot be closed, say so with the blocking line of output, and name the two options that
  remain.

## Verdict format

One line per gate at the end of the report:

```
G0 measured | G1 script | G2 plan | G3 fixture | G4 tasks | G5 preflight | G6 protocol | G7 waiting
```

Each word is replaced by the command that proves it, or by `open` plus the reason.

## Progress

```
G0 python -I scripts/v41-shard-headers.py → total 510286023000 = 475.24 GiB, index diff 0 (docs/reports/g0-storage-map.md) | G1 scripts/convert-w4a8.py --dry-run (release headers) → 96085 tensors, 88 groups, 510286023000 bytes, 0 requantised; tests/mpk/test_convert.py 11 passed | G2 pytest tests/mpk/test_dtype_policy.py → 5 passed: release plans w4a8 (277.89 GiB, = device bytes within 0.01%), maps 46408 packed with no dtype error | G3 pytest tests/mpk/test_fixture.py → 6 passed: release layers 0,1,2,3,20,21,24,25 (all 6 kinds) plan op-for-op equal to the release plan, sources renumbered, 57.70 GiB W4A8; one token per step on wiring and CPU runtime | G4 SUPERINFER_RUN_GPU=1 pytest tests/mpk/test_packed_device.py → 17 passed on SM89 against deepinfer dequantise + BF16 GEMM; wire --compile-only --glue sm_90a PASS; --register-only --packed 901/901 (docs/reports/task1-packed-operand.md) | G5 scripts/smoke-w4a8.sh and bench-w4a8.sh (one fixture, one verdict line): no SM90 card → "SMOKE-W4A8: FAIL device 0 is NVIDIA GeForce RTX 4070 Ti SUPER, sm_89 … nothing written or launched"; --dry-run → DRY-RUN PASS (fixture plan maps, 57.56 GiB fits, 196/196 register natively; protocol path on the CPU runtime); wire --register-only fixture --compile-to → 196-op plan sm_90a COMPILE-ONLY PASS; node-preflight.sh checks 7 (packed tasks in core) and 8 (dtypes) OK on the fixture, FAIL on a widened BF16 checkpoint | G6 first H200 run: OOM after 6 launches (docs/reports/g6-single-card-memory.md: protocol needs ~63 GB, fits). Weights held twice: fixed (FusedLoader; SM89 2-expert fixture: memory_reserved after fusion 43.5 MB over the fused bytes, margin 64 MiB; full fixture projects to 63.04 GB). Relaunch leak: fixed in lead3 80f89b3 — earlier: PROTOCOL in superinfer/mpk/adapters/mirage/single_card.py (batch 1, in 2048, out 256, greedy, 100 warmup, 3 reps), pinned by test_the_protocol_is_g6; scripts/smoke-w4a8.sh --dry-run REPORT carries engine, runtime, dtype, weights, ttft, itl p50/p95, tok/s, peak HBM, first ids; 90-min wall cap is its own verdict (docs/reports/g6-single-card-protocol.md) | G7 waiting
```
