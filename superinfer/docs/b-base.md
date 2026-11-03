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
| `vllm/superinfer_flags.py` | as is; no switch uses it yet |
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

## Dropped

The PR tree replaces each of these files. Their code stays on main and in history.

| Dropped | Why it is obsolete here |
| --- | --- |
| `SUPERINFER_ATTN_LAYER` (and opt-in `ATTN_BACK_HALF`) | The executor never calls the attention layer's forward in its steps (`specialized_decode/hopper/steps.py:62-101`) |
| `SUPERINFER_ATTN_MHC_STATS` | The PR deletes `MHCStats` / `mhc_stats_inline` from `ops/mhc.py` |
| `SUPERINFER_SHARE_MLA_PLAN` | `FlashMlaTables.plan` builds one plan per step (`specialized_decode/hopper/sparse_mla.py:71-77`) |
| `SUPERINFER_MOE_GEMM` | The executor's low-batch MoE runs ≤ 144 rows (`specialized_decode/hopper/moe.py:38`); MEASURED run 43: 43 of 43 layers |
| `SUPERINFER_MHC_SM90` | The PR itself turns on the SM90 fused all-reduce + mHC overlap, behind multicast (`ops/mhc.py@382b4f475:55-69`) |
| `SUPERINFER_CANDIDATE_DECODE_TOPK` | The executor's fused indexer at ≤ 48 rows (`specialized_decode/hopper/fused_indexer.py:30`); above that, the base uses DeepSelect (`candidate_blocks.py@51d2a8559:181`) |
| `SUPERINFER_INDEX_LOGITS_NEXT_N6` | The same fused indexer: b1 is 6 rows |
| `VLLM_DSPARK_POST_FORWARD_GRAPH`, `SUPERINFER_DSPARK_PREPARE_NEXT` (draft-prep graph S1), `dspark/post_forward.py` and its `model_state.py` / `dflash/speculator.py` hooks | The PR's `PostForwardCudaGraphs` takes the same call site (`v1/worker/gpu/model_runner.py:2192-2198`). S1 comes back as lever 3. |
| `SUPERINFER_MHC_STAMPS` (`primitives.py` timer helpers) | A diagnostic of the dropped all-reduce |
| `superinfer/bench/q1_gsm8k_s1.sh` | Wraps the removed S1 mode |

**Not carried:** the `superinfer/kernels/*` packages remain in the tree, but nothing in `vllm/` imports them now. Several of their checks and benches import v0.32.0 internals that the PR changed, e.g. `MHCStats`.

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
