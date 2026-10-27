# vLLM seam — the opening we keep, and exactly where it is

Purpose: vLLM owns the serving infrastructure; our runtime plugs into it. This file fixes the boundary
now, while the runtime is still changing, so nothing we build later closes it.

Status today, measured (`docs/reports/arch-intent.md`):

| Claim | Verdict | Number |
|---|---|---|
| DeepInfer is reused, not replaced | 部分符合 | 17 of 218 `.py` files touched, +1029/−75 of 47,307 LOC = 2.3% |
| Engine layer shaped for a persistent kernel | 不符合 | per-token `step(request_id)` at `superinfer/engine/mpk.py:50`, `max_batch_size = 1` at `:26`, KV counters fixed at 0 at `:251` |
| vLLM can drive the layer above | 部分符合 | UNIFIED prototype passes `tests/server/engine_contract.py:check_engine` with vLLM absent (`docs/prototypes/vllm_engine.py`, 320 lines; removed in item 7 as off-goal, kept at tag `archive/pre-item7`) |
| No duplicated owner | 不符合 | two owners for prefix cache and for PD transport (below) |

## The four handoff points

| # | Handoff | vLLM supplies | We must supply | Where it lives today |
|---|---|---|---|---|
| 1 | Worker entry | process, ranks, CUDA context, model config | one object with `start / execute_step / shutdown`, batch > 1 | `_DeviceBackend` in `mpk.py:39-61` (per-request, batch 1 — must widen) |
| 2 | Attention backend | paged KV cache tensors, block table, seq lens, page size | one attention call per layer that reads/writes that cache in place | `deepinfer/model_executor/layers/attention_backend.py:130,185` |
| 3 | KV cache | block pool, prefix cache, eviction | no second cache. Read the block table; never own pages | `superinfer/cache/prefix_index.py` had no caller and was removed in item 7; no second cache remains |
| 4 | Sampling hand-off | logits or sampled ids per step | logits or ids for the whole batch, aligned to request ids | `TokenDelta` per token (`types.py:98-107`) |

## The gaps, named, with the file that proves each

| Id | Gap | vLLM side | Blocking? |
|---|---|---|---|
| GAP(PD) | `DisaggSpec` has no `kv_transfer_params`; the decode request needs the prefill's handle, which exists only after prefill runs | `vllm/outputs.py:208`, read from `vllm/v1/request.py:120` | **yes** — PREFILL/DECODE cannot be built |
| GAP(FINISH) | no `FinishReason.ERROR` | vLLM's finish reasons include an error path | no, but lossy |
| GAP(BATCH) | runtime is `batch = 1`, per request | vLLM always runs a batch | **yes** for throughput |
| GAP(CACHE) | we own `prefix_index.py` while vLLM owns the real prefix cache | `vllm/v1/core/block_pool.py` | **yes** — two owners |
| GAP(PDOWN) | we own `disagg/transfer.py` while the adapter refuses real PD | `deepinfer/engine/llm_engine.py:801-848` | yes for two-node |
| GAP(LAYER) | `deepinfer/` now imports `superinfer` (`v4_modules/attn.py:205`, `index_attn.py:399,552,631`, `platform.py:240-241`) | — | **yes** — the substrate must not depend upward |

## Rules for whatever we build next

1. The runtime exposes a batch call, not a per-token step. A per-token `step()` is an internal detail.
2. We never take ownership of the KV block pool or the prefix cache when vLLM is present. If `prefix_index.py` stays, it must be a read-through adapter and say so in its docstring.
3. A gap is closed by a change request with the vLLM `file:line`, never by silently dropping a field.
4. `deepinfer/` may not import `superinfer/`. That dependency is a defect to remove, not a convenience.
5. The External API we have stays as it is. vLLM's API is the API when vLLM serves.

## Acceptance for "seam ready"

```sh
# 1. (the vLLM prototype check was removed with docs/prototypes/ in item 7)
# 2. the boundary is batch-capable, not per-token
grep -n "max_batch_size" superinfer/engine/mpk.py        # must be > 1 with a real buffer surface
# 3. no upward import from the substrate
! grep -rn "^from superinfer\|^import superinfer" deepinfer/
```

Until those three pass, this seam is written down but not open.
