# V4.1 on MPK — lead report (branch `v41-mpk`)

Base is main `693552b`. Worker branches `v41-v41-{index,builder,serve,oracle}` were merged in that order, plus
`mpk-vendor`, which the other three need. Node steps live only in `docs/mpk-v41-run.md`. Change requests for files
this program does not own are in `docs/CHANGE-REQUESTS.md` (CR-V41LEAD-1..4, CR-V41INDEX-1..2, CR-V41SERVE-1..3).

Test counts were measured on this box (RTX 4070 Ti, no CUDA torch) at each first-parent commit, in a clean
checkout. Columns: `tests/mpk` = `.venv/bin/python -m pytest -q tests/mpk`; `tests/server` =
`.venv/bin/python -m pytest -q tests/server`. Main `693552b` gives tests/server **1297 passed, 279 skipped**.

## What changed, by item

| # | Item | Owner worker | Commit (worker → v41-mpk) | Proving command | Count it changed |
|---|---|---|---|---|---|
| 1 | Vendored Mirage tree and `_mirage.py` on the branch | MPKVENDOR (earlier round), merged by V41LEAD | `d199c20` → `ebb6108` | `pytest -q tests/server` | server 1297/279 → 1317 passed, **1 failed**, 280 skipped (`test_engine_status` missing-piece text) |
| 2 | A plan refusal names the status row's missing piece | V41LEAD | `4a56889` | `pytest -q tests/server/test_engine_status.py` | server failed 1 → 0; 1318 passed, 280 skipped |
| 3 | `tests/mpk` skip rule: `gpu` tests skip "needs a device"; any other skip fails | V41LEAD | `d0f8acf` | `pytest -q -rs tests/mpk` | adds the rule; 0 tests of its own |
| 4 | DSA indexer + sparse MLA decode, numpy references, tile schedule | V41INDEX | `dcb2616`, `d4a2ee3`, `51a888d` → `217b51b` | `pytest -q tests/mpk/test_v41_attention_ref.py tests/mpk/test_v41_attention_equiv.py` | mpk 0 → 37 passed, 1 skipped; server failed 0 → 2 (item 13) |
| 5 | `attention_impl` contract; SM90 capability CRs | V41INDEX | `770eb05`, `c4d48cd` → `f0a4120` | same | 0 |
| 6 | `build_v41_graph` → `GraphPlan`, every dim from `config.json` | V41BUILD | `3b42454`, `9a9b1a2` → `4d881c8` | `pytest -q tests/mpk/test_v41_builder.py` | mpk **3 failed, 8 errors**, 40 passed, 1 skipped (the builder called `sparse_mla_decode(spec)`; V41INDEX's signature differs) |
| 7 | Builder ↔ index integration: `sparse_attention` adapter (page 64), dense tests pinned to `dense_attention`, one new per-layer sparse test | V41LEAD | `05435fc` | `pytest -q tests/mpk/test_v41_builder.py` | mpk failures 11 → 0; 52 passed, 1 skipped (builder file 15 passed) |
| 8 | Kernel-name test against the vendored headers | V41BUILD | `4bf3d69` → `5f35dc0` | `pytest -q tests/mpk/test_v41_kernel_names.py` | mpk 52 → 84 passed, 1 → 2 skipped (32 passed, 1 skipped in the file) |
| 9 | `MPKEngine.execute_step(list[RequestState]) -> list[TokenDelta]`, greedy per request, `_StepAdapter` | V41SERVE | `4954d20` → `a62c954` | `pytest -q tests/server/engine/test_mpk_batch_contract.py` | 6 passed |
| 10 | V4.1 preflight: 4 one-line exits | V41SERVE | `3ab8b99` → `a62c954` | `pytest -q tests/mpk/test_missing_checkpoint.py` | 7 passed |
| 11 | Fake-builder serve path, 8 routes | V41SERVE | `6e611b7` → `a62c954` | `pytest -q tests/mpk/test_serve_path.py` | 4 passed |
| 12 | `mpk.py` merge: V4.1 → `V41Backend`, other families → vendored `_MirageBackend`, refusals keep the status-row text, `_StepAdapter` delegates private attributes | V41LEAD | `a62c954` | `pytest -q tests/server/kernels/test_mpk.py tests/server/test_engine_status.py` | after the merge: mpk 95 passed, 2 skipped; server 1320 passed, **3 failed**, 280 skipped (items 13, 14) |
| 13 | Two vendor-tree tests now see `builders/`, which is not upstream | — (CR-V41LEAD-3) | from `217b51b` | `pytest -q tests/server/kernels/test_mpk.py -k vendored` | 2 failed, open |
| 14 | Interface freeze: 4 undeclared or changed symbols (from serve and oracle) | — (CR-V41LEAD-4) | from `a62c954` | `pytest -q tests/server/test_interface_freeze.py` | 1 failed, open |
| 15 | Weight-load report `mpk_weights_loaded`; run-sheet notes | V41SERVE | `a9fda97`, `1b660d9` → `39f8de4` | `pytest -q tests/mpk/test_serve_path.py` | 0 |
| 16 | `s3_mpk.yaml`, `m1_mpk.yaml`, `compare.py --rows serve,mpk,ref`, `_mpk_verdict` KEEP/STOP | V41ORACLE | `fc31109` … `de3cf8c` (7) → `71225c6` | `pytest -q tests/server/lab/test_compare_rows.py`; `lab/run.py lab/configs/s3_mpk.yaml --dry-run --out DIR` | server 1320 → 1364 passed (`test_compare_rows.py` 36 passed); dry run exit 0, 5 metrics |
| 17 | Run sheet, written once: N1–N5, env vars, abort tables, record list | V41LEAD | `47d9d20` | read `docs/mpk-v41-run.md`; preflight line 4 reproduced on CPU with a 1-shard fake dir (exit 1) | 0 |
| 18 | Abort waits only for its own batch step | V41SERVE | `f9632d5` → `ee84a5c` | `pytest -q tests/server/engine/test_mpk_batch_contract.py` | server 1364 → 1365 passed |

Head of `v41-mpk` at the end: **tests/mpk 95 passed, 2 skipped** (both "needs a device"); **tests/server
1365 passed, 3 failed, 280 skipped**. The 3 failures are items 13 and 14. Both need a file this program does not
own, and both are written up as change requests. No test was deleted or loosened. Item 7 split the builder's
default plan into a pinned dense plan, with every original assertion kept, plus a new sparse assertion.

`scripts/gate.sh` stops at its vocabulary step on this branch: 5 new lines, all in `docs/reports/mpk-vendor.md`
(CR-V41LEAD-1). After that step, the gate's pytest step is the tests/server line above.

Other gate facts. `grep -rn vllm superinfer/` gives 0 lines. `deepinfer/` has 36, all in `deepinfer/kernels.toml`,
the same as main. No `deepinfer/` or `scripts/` file was edited. The 4 skips in `tests/server/lab/test_run.py:246`
come from main and say "could not import 'torch'", not "needs a device". They are outside tests/mpk, so the
skip rule does not cover them.

## The plan, as the merged builder prints it

Command: `.venv/bin/python -m third_party.mirage_mpk.builders.deepseek_v4_1 --config
tests/server/models/checkpoints/deepseek_v4_1/config.json --seq-len 2048 --max-new 256 --print-plan`. Inputs:
seq 2048, max_new 256, bf16, batch 1, default `attention_impl` = `sparse_attention`.

- 841 ops. 10 vendored SM90 tasks resolve.
- 276 ops in 7 kinds have no SM90 task: `router_topk` 40, `moe_combine` 40, `attn_inverse_rope` 40,
  `attend_split` 40, `attend_merge` 40, `index_logits` 38, `index_topk` 38.
- 356 ops are blocked: those 276, plus 80 that resolve but cannot run correctly (`shared_act` and `experts_act`, 40 each: `silu_mul` ignores `swiglu_limit`).
- Weights: 1102.93 GB in BF16, of which routed experts are 1087.16 GB. One H200 has 141 GB. KV cache: 0.19 GB.
- Weights read per decode step: 31.43 GB, so a step takes at least 6.5 ms at 4.8 TB/s.

## What is still unproven

Every claim below can only be settled on a device. Each comes with the reason it stays open.

| Claim | Why only a device settles it | Where it gets settled |
|---|---|---|
| V4.1 emits any token through MPK | No runtime executes a `GraphPlan`: `bind_runtime` does not exist (CR-V41SERVE-1). On CPU this is a one-line exit, not a result. | N4 |
| The plan fits one H200 | 1102.93 GB BF16 vs 141 GB. The vendored SM90 linear/MoE tasks are BF16-only, so only an FP8/FP4 task set, an EP split, or a reduced checkpoint changes it. Memory use is measured, not planned. | N4 `mpk-mem-after-load.csv` |
| The 4 `v41_sm90_*` sparse attention tasks match the numpy reference | The tasks are not written. `executor="device"` raises `NotImplementedError`. The CPU tests prove only that the numpy tiles equal the reference. | N2, strict xfail → XPASS |
| SM90 tasks for router top-k (sqrtsoftplus + noaux_tc), MoE combine and inverse RoPE | No header exists, upstream only has `_sm100` variants. The kernel-name test can prove only the absence. | N2 `test_plan_has_no_missing_task_on_this_device` |
| The 10 resolved vendored tasks compile for `compute_90a` and run inside one persistent kernel | Needs nvcc, the built Mirage core and SM90. The CPU test checks names, headers and registration only. | N1 core build, N2 |
| `silu_mul` is usable for V4.1, and so is `paged_attention_hopper` if the dense fallback is chosen | `silu_mul` ignores `swiglu_limit=10.0`. Upstream asserts no sinks and no sliding window on Hopper. Numerics stay wrong until both change. | N2, then token ids in N4 |
| FP8 index top-k overlap ≥ 0.95 at 8K holds for real Q/K | The CPU check uses Gaussian Q/K: 0.955–0.979 over 32 requests. Real activations need the model on the device. | N2 with the device executor, then N4 |
| Greedy ids from MPK equal DeepInfer's for the first 32 tokens | Needs both engines on the same node. CPU tests use a fake builder and fabricated `fake_*.json` runs. | N5 `verdict.txt` |
| p95 inter-token latency ≤ 0.80 × DeepInfer (`KEEP`) | No H200 number exists for either engine. The verdict code is tested only on fabricated runs. | N5 |
| First-token time | Not measured. The 6.5 ms/step BF16 floor is arithmetic. A prefill that runs one token per step would give ≥ 13.3 s for the S3 prompt of 2048 tokens. | N4/N5 |
| Hyper-connections (`hc_mult` 4), Engram layers, cross-layer KV sharing, candidate-block restriction | The plan does not model them (`GraphPlan.unmodeled`). Their cost and correctness only show in a real run against DeepInfer's ids. | after N4 |
| The vendored qwen3 path still works after the batch-boundary merge | `test_mirage_qwen3_greedy_matches_transformers_on_sm90` needs SM90 and a Qwen3 checkpoint. The CPU contract runs it through `_StepAdapter` with a fake device only. | `SUPERINFER_RUN_GPU=1 pytest -q tests/server/kernels/test_mpk.py -k sm90` (`docs/reports/mpk-vendor.md` §5) |

## Brief defects found while merging

- The builder brief names `qk_nope_head_dim`, `kv_lora_rank` and `v_head_dim`. The V4.1 config has none of them;
  the builder derives them from `head_dim` and states the expression. The brief also points at the `glm4_moe` and
  `deepseek_v3` builders, which are not vendored (`docs/reports/mpk-vendor.md` §7).
- The oracle brief's dry-run command `lab/run.py lab/configs/s3_mpk.yaml --dry-run lab/` exits with an argparse
  error. The working form is `--dry-run --out DIR`.
- `s3_mpk.yaml` keeps `gpus: 8`, so its load equals S3 and `compare.py` pairs the runs. The MPK engine drives one
  device. The config comment says so.
- Worker worktrees were cut from main without `mpk-vendor`. INDEX and BUILD worked without the vendored tree, and
  each defined its own side of the `attention_impl` contract, which caused the 11 failures at `4d881c8`.

## Worker state at stop (19:40 local)

All four worker processes are alive, and all four had gone 20 minutes or more without a commit or a working-tree
edit: INDEX 29.6 min, BUILD 22.9, SERVE 20.3, ORACLE 24.2. Every worker commit is merged (0 unmerged on each
branch). Each brief's CPU acceptance commands pass on `v41-mpk`. The work left in every brief needs a device or a
file this program does not own, so the lead did not take any of it over.
