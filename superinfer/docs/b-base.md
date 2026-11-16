# si/b-base: superinfer on vllm#64893

`si/b-base` is the base branch for our levers on top of vllm#64893's latency-specialized decode.

- **Import commit** (`pins.yaml` `import_commit`): every path outside `superinfer/` and `third_party/` is byte-identical to the PR head 382b4f475, whose merge-base is 51d2a8559. `superinfer/align/check_tree.sh` proves this.
- **On top of it:** only the carry-overs below.
- **Analysis behind it:** `up64893-review/si-spec.md` and `si-spec-adopt.md` (si-briefs, 2026-11-03).

Numbers are labelled MEASURED (run and source) or MODEL (formula).

## Runtime

The runtime is a venv inside the pinned image (`superinfer/align/runtime_venv.sh`). It holds:

- the official wheel of 51d2a8559, sha256 checked;
- `runtime.lock.txt`, installed with `--require-hashes`.

The image's own dist-packages vLLM is not used.

`node_check.sh --overlay` then:

1. copies this branch's `vllm/` files (vs 51d2a8559) into the venv;
2. checks that every file of the branch's `vllm/` tree is byte-identical there;
3. checks that every pinned package matches its version and wheel RECORD.

The import alone overlays 49 files. That is the same set si-gemm's run-43 B install used (`ab/b-overlay/overlay.list`).

## Building a pack for a node

```bash
bash superinfer/align/check_tree.sh HEAD                  # ALIGN-TREE PASS
bash superinfer/align/pack_overlay.sh HEAD si-overlay.tgz # deterministic tar
```

**What the pack holds:**

- REV's `superinfer/`;
- every `vllm/` file REV changes vs 51d2a8559, listed in `superinfer/align/overlay.list`;
- `superinfer/align/tree.sha256` over REV's whole `vllm/`;
- `tests/evals/gsm8k/gsm8k_eval.py`.

**On the node:** follow the recipe's Install steps 3–4: `runtime_venv.sh`, then `VENV_PY=… node_check.sh --overlay`.

**A lever branch off `si/b-base`** packs the same way. Its `vllm/` edits join `overlay.list`. Changes outside `vllm/` print a warning in `node_check.sh`, because they need a wheel build.

## Carried over from main 1dff55da6

| Item | How |
| --- | --- |
| `vllm/superinfer_flags.py` | plus the stand-down rule (below) |
| `.pre-commit-config.yaml` excludes for `third_party/` and `superinfer/reports/data/` | the same 2 lines, applied to the PR's file |
| `superinfer/`, `third_party/` | as is, except the rows below |
| `superinfer/pins.yaml` | the base is now 51d2a8559 + 382b4f475; packages from the lock; build-fetched commits from the PR's cmake |
| `superinfer/align/*` | `check_tree.sh` (PR-head equality), `pack_overlay.sh` (vs the wheel's commit, plus `tree.sha256`), `node_check.sh` (venv + byte check), `runtime_venv.sh` + `runtime.lock.txt` (new, from si-gemm's run-43 `b_install.sh` / `b.lock.txt`); `image-files.sha256` removed |
| `superinfer/docs/serving-recipe.md` | serve commands run from the venv with `--additional-config '{"decode_backend":"latency_specialized"}'`; install, verify, tolerances and limits rewritten for this stack |
| `superinfer/bench/q1_gsm8k.sh` | serves from `VENV_PY`'s venv with the executor, and requires its log line on every arm (`Q1_EXECUTOR=0`: stock decode, line absent); flag-path checks and S1 mode removed |
| Synthetic sampler, engram config | upstream already: `config/speculative.py@51d2a8559:83`, `common/engram.py@51d2a8559:970-996`; MEASURED on run 43 |
| Clients: `q1_gsm8k.py`, `longctx_gate.py`, `real_load/`, `collect_aiperf.py`, `itl_isl.py`, `real_al_client.py`, `upstream_ab/` | as is (HTTP clients, no `vllm` imports) |
| CLAIMS process, CLAIMS records | as is; records of dropped paths stay as history |

`third_party/` still holds v0.32.0's FlashMLA, DeepGEMM and flash-attention sources. B builds against newer commits (`pins.yaml` `build_fetched`), so re-import them before reading those sources as B's.

## Ported from main 1dff55da6

Every `vllm/` path of main is on this base too, with its switch. The rule where both would act: **B wins unless the switch is explicitly `1`.** `vllm/superinfer_flags.py` holds it:

- `specialized_decode_step()` marks every forward the executor runs (`DecodeStep.run`, `specialized_decode/runtime/decode.py`).
- `stands_down(name, vllm_config=None)` is true inside such a step, or, given a config, anywhere in a `decode_backend=latency_specialized` deployment, unless `name=1`. It logs `<name> stands down for the specialized decode` once per switch.

| Path | On this base |
| --- | --- |
| `SUPERINFER_MHC_SM90` | AND-ed into the PR's own SM90 clause of `supports_mhc_overlap` (`ops/mhc.py`), so the default equals the PR; `=0` turns the SM90 overlap off |
| `SUPERINFER_CANDIDATE_DECODE_TOPK` | stands down inside executor steps (its stock-indexer fallback above 48 rows); DeepSelect (SM100) wins where it runs |
| `SUPERINFER_INDEX_LOGITS_NEXT_N6` | its schedule is built in the metadata build, so it stands down for the whole latency-specialized deployment, and again inside executor steps |
| `SUPERINFER_SHARE_MLA_PLAN` | acts in the metadata build, before the step is known, so it stands down for the whole latency-specialized deployment |
| `SUPERINFER_ATTN_LAYER`, `ATTN_BACK_HALF`, `ATTN_MHC_STATS` | off unless `=1`; the executor never calls the attention layer's or the decoder layer's forward in its steps (`specialized_decode/hopper/steps.py:62-101`) |
| `SUPERINFER_MOE_GEMM` | stands down inside executor steps, which call the stock experts when the low-batch GEMM does not take a call (`specialized_decode/moe/step.py:107-128`) |
| DSpark post-forward graph (`dspark/post_forward.py`, `VLLM_DSPARK_POST_FORWARD_GRAPH`, `SUPERINFER_DSPARK_PREPARE_NEXT`, `SUPERINFER_DSPARK_AB_STEPS`) | built only when the PR's `PostForwardCudaGraphs` is not (no latency-specialized model state); its replay-start zero fill is on only while it prepares the next step |
| `SUPERINFER_MHC_STAMPS` | diagnostic, off; also built into the PR's quantize and residual-only collector variants (not compiled with stamps on yet) |

So `decode_backend=latency_specialized` with default switches runs the PR's decode path as is, and `auto` (or any step the executor does not take: prefill, more than 192 rows, NVL nodes without multicast) runs main's paths.

`superinfer/kernels/*`: `vllm/` imports `attn_layer`, `index_logits` and the MoE GEMM again, from the pack (`PYTHONPATH=/workspace/si`). Their own checks and benches were written against v0.32.0 internals and are not re-run on this base.

## Hopper decode stack

These act inside the PR's specialized decode. On SM90, every switch below except the AR early release is on unless set to something other than `1` (`flag()` in `vllm/superinfer_flags.py`). The AR early release is off unless its switch is `1`.

| Switch | What it does |
| --- | --- |
| `SUPERINFER_B_WQB_FOLD` | `wq_b` folds the query RMSNorm and RoPE on layers without an indexer (`hopper/steps.py`) |
| `SUPERINFER_DENSE_FP8_PINNED_TACTICS` | DenseFp8 takes the tactics pinned per (seam, rows, n, k) in `hopper/dense_pinned_tactics.json` (10 TP4 shapes, verify rows 6 and draft rows 5, measured on H200) over `DISPATCH`; a path selects another table, `0` none (`hopper/dense.py`); run 57: with the MoE lean switches, +1.75% p50 on the synthetic gate ([report](../reports/b-base-e2e-2026-11-06.md)); the table comes from `benchmarks/kernels/benchmark_dense_fp8_tactics.py`. A CuTe entry may carry a 9th field, the split-K reduce mode `rm` (0 cluster barriers, the default; 1 global workspace with a last-arriver count; 2 `st.async` pushes onto rank 0's mbarrier); all three give the same bits |
| `SUPERINFER_B_AR_EARLY_RELEASE` | opt-in: the Lamport AR+mHC consumer releases its PDL dependents before the cross-rank wait (`ops/cute_dsl/all_reduce_mhc.py`); every run 54 hang had it on ([run 54](../reports/b-base-run54-2026-11-05.md)) |
| `SUPERINFER_IDXSELECT_ROW_LOOPS` | IdxSelect2 loops over each row's own blocks, not `max_len` (`hopper/fused_indexer.py`) |
| `SUPERINFER_COMBINE_REGRID` | CombineInvRope runs one CTA per live (row, head) (`hopper/attn_chain.py`) |
| `SUPERINFER_MOE_LEAN_CONSUMER`, `SUPERINFER_MOE_LEAN_BARRIERS` | low-batch MoE at ≤ 8 rows: consumers compiled for one 8-row group with pipelined wgmma, and lighter cluster start/exit synchronization (`hopper/moe.py`); run 57: with the dense pins, +1.75% p50 on the synthetic gate ([report](../reports/b-base-e2e-2026-11-06.md)) |
| `SUPERINFER_DSPARK_TEMPERATURE_GRAPH` | temperature-only requests replay a variant post-forward graph instead of running eager (`v1/worker/gpu/post_forward_cudagraph.py`); `SUPERINFER_DSPARK_AB_STEPS=N` checks the first N replays bitwise against eager |
| `SUPERINFER_DSPARK_POST_FORWARD_GRAPH` | the specialized-decode model state's post-forward CUDA graphs (`deepseek_v41/nvidia/specialized_decode/runtime/model_state.py`); default on, `=0` runs the region eagerly. Not SM90-gated like the switches above: the state exists on SM90 and SM103 |

Run 56 (4xH200 SXM, unprofiled, real sampler, 60 real160 prompts at T 0.7 and c1, legs B A A B, A = main, B = the four default-on switches), MEASURED:

| | main (A) | stack (B) |
| --- | --- | --- |
| median ITL, two legs | 5.34 / 5.31 ms | 5.13 / 5.11 ms |
| acceptance length | 2.939 | 3.072 |

Paired by request, B/A decode rate is ×1.033. On B's server, gsm8k is 0.984, longctx 0.9974 and gsm8k T0.6 0.980; all three gates and the logprob check against the stock decode pass.

## Limits

These are from `si-spec-adopt.md` § 1, read from code at 382b4f475.

### Eager batches at capture size 64

- 64 rounds to 66 and is dropped (`v1/worker/gpu/cudagraph_utils.py:321-330`).
- FULL decode graphs exist for 1, 2, 3, 4, 6, 7, 8 and 10 requests (MODEL).
- 11–16 requests run eager and stock, with no log. This applies to both stacks.
- `--max-cudagraph-capture-size 96` would cover them.

### Row caps inside the executor

These fall back to stock kernels silently:

| Stage | Cap (rows) | file:line |
| --- | --- | --- |
| Fused indexer | 48 | `hopper/fused_indexer.py:30` |
| Small MLA | 12 | `hopper/mla_small.py:37` |
| Attention chain | 8 | `hopper/attn_chain.py:32` |
| `wo_a` FP8 | 48 | `hopper/dense.py:159-167` |
| Engram prefetch | 16 | `runtime/decode.py:73` |
| Low-batch LM head | 16 | `logits/lm_head.py:29` |

### Fused-indexer candidate select

**Boundary bin cap (correctness risk):**

- The boundary bin keeps ≤ 1024 entries (`hopper/indexer_cute_select.py:31`, `:247-280`).
- The refinement pass its docstring promises (`:11-12`) does not exist.
- More than 1024 tied block maxima in one bin gives an inexact candidate set. If `need` is also above 1024, unwritten shared memory becomes bit indices: out-of-range writes or an IMA (suspected).
- Untested: the PR's only long-context indexer test runs at 40K on random data (`tests/.../test_hopper.py:773-806`).

**Register array:** NPT = 256 registers per thread at max-model-len 1M (MODEL). A spill is suspected.

**Logits buffer:** 201.3 MB per GPU at 1M (MODEL: 48 × 1,048,576 × 4).

## Levers on this base

Designs are in `up64893-review/plus-<worker>.md` (si-briefs). Each lever is a branch off `si/b-base` with one commit per PR. Each is scored against B's step: chunk gap p50 5.80 ms, MEASURED run 43 B1.
