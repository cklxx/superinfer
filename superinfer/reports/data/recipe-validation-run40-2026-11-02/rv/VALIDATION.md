# Recipe validation

Every value is MEASURED on this node by the recipe's own blocks (see blocks/BLOCKS_SHA256).

| Check | Measured | Pass bound | OK |
| --- | --- | --- | --- |
| overlay: ALIGN-NODE PASS | overlay: 19 vLLM files from 9cecfec20 (vs import 62c3b60f), nothing else changed | ALIGN-NODE PASS | PASS |
| switch LAYER | True | True | PASS |
| switch MHC_STATS | True | True | PASS |
| switch SHARE_MLA_PLAN | True | True | PASS |
| switch SUPERINFER_MOE_GEMM | True | True | PASS |
| switch MHC_SM90 | True | True | PASS |
| switch DECODE_TOPK | True | True | PASS |
| switch BACK_HALF (opt-in) | False | False | PASS |
| synthetic gate p50 tok/s/user (MEASURED; H200 NVL, SXM bound not applied) | 368.9 (avg 359.9; ref 431.6, -14.5%) | reported (NVL) | PASS |
| synthetic gate AL median | 3.51 over 90 windows | 3.50–3.52 | PASS |
| bench server: MHC_SM90 log lines | 0 | ≥ 1 | FAIL |
| bench server: DECODE_TOPK log lines | 1 | ≥ 1 | PASS |
| bench server: draft-prep graph | 4 | ≥ 1 | PASS |
| bench server: ATTN_LAYER ranks | 4 | = 4 | PASS |
| bench server: MOE_GEMM ranks | 4 | = 4 | PASS |
| gsm8k correct (MEASURED) | 248/250 = 0.9920, invalid 0 (ref 245) | ≥ 241/250, invalid ≤ 2 | PASS |
| long-context correct (MEASURED) | 383/384 = 0.9974, invalid 1, per length 32768:96 131072:96 262144:96 307200:95 (ref 383) | ≥ 381/384, ≥ 94/96 each, invalid ≤ 2 | PASS |
| prod server: MHC_SM90 log lines | 0 | ≥ 1 | FAIL |
| prod server: DECODE_TOPK log lines | 1 | ≥ 1 | PASS |
| prod server: draft-prep graph | 4 | ≥ 1 | PASS |
| prod server: ATTN_LAYER ranks | 4 | = 4 | PASS |
| prod server: MOE_GEMM ranks | 4 | = 4 | PASS |
| runtime files vs 05f649a90 (the measured stack; reported) | superinfer/kernels/index_logits/bench_next_n6.py; superinfer/kernels/index_logits/grade_next_n6.py; superinfer/kernels/index_logits/next_n6.cu; superinfer/kernels/index_logits/next_n6.py; superinfer/kernels/index_logits/run_h200.sh; vllm/model_executor/layers/sparse_attn_indexer.py; vllm/v1/attention/backends/mla/indexer.py; vllm/v1/worker/gpu/sample/sampler.py; vllm/v1/worker/gpu/sample/states.py; vllm/v1/worker/gpu/spec_decode/dspark/post_forward.py | listed, not gated | PASS |

## Temperature graph (si-moe #60, record 1)

| Check | Measured | Bound | OK |
| --- | --- | --- | --- |
| S1 fix @0.6: no logits_processing stock steps, variant replays growing | last (logits_processing, variant replays) = (1, 5475), 5 lines | 0, >0 and growing | FAIL |
| S1 off @0.6: logits_processing grows (positive control) | first (2073, 0), last (2073, 0) | grows, 0 variant replays | FAIL |
| swap: captures per rank (variant, neutral) on the fix server | [(1, 1), (1, 1), (1, 1), (1, 1)] | (1, 1) on each of 4 ranks | PASS |
| off arm: no temperature-variant capture | 0 | 0 | PASS |
| capture memory, temperature variant (reported) | reserved MiB per rank ['n/a', 'n/a', 'n/a', 'n/a']; nvidia-smi delta MiB across the first 0.6 block {'0': -5538, '1': -5538, '2': -5538, '3': -5538} | reported | FAIL |
| S2 A/B @0.6 (AB_STEPS=20) | PASS, graph-only [(2, ['outputs', 'input_buffers.input_ids', 'req_states.draft_tokens', 'speculator.draft_logits', 'speculator.draft_tokens', 'speculator.hidden_states']), (8, ['outputs', 'input_buffers.input_ids', 'req_states.draft_tokens', 'speculator.draft_logits', 'speculator.draft_tokens', 'speculator.hidden_states'])], variants NNNNNNNNNNNNNNNNNNNN | PASS, [], variants T+ | FAIL |
| swap A/B 1.0->0.6->1.0 (AB_STEPS=45) | PASS, graph-only [], variants NNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNN (INCONCLUSIVE: no N after T) | PASS, [], variants [NT]*T[NT]*N[NT]* | FAIL |
| S8 gsm8k @0.6 seeded, off/on/off | no data | Q1-GATE PASS | FAIL |
| S4 tok/s p50 fix/off @0.6 | 1.0188 (p50 471.66271119878326 vs 462.9715383302204; per-request median 1.0231, 100 pairs; identical text 14/100) | [1.012, 1.028] | IN BAND |
| S5 AL fix/off @0.6 | 1.0120 (AL 4.226 vs 4.176) | [0.985, 1.015] | IN BAND |
| S6 tok/s p50 fix/off @1.0 | 1.0415 (p50 464.5468815829467 vs 446.0268329806682; per-request median 1.0422, 50 pairs; identical text 3/50) | [0.995, 1.005] | OUT OF BAND |
| T=0.7 tok/s p50 fix/off | 1.0160 (p50 478.83581431871187 vs 471.2901503324488; per-request median 1.0149, 50 pairs; identical text 5/50) | reported | IN BAND |

TEMPERATURE-CHECK FAIL (hard checks; S4-S6 bands graded by si-moe)

Steps (name, rc, seconds):

```
step	rc	seconds
overlay	0	3
client	0	3
switches	0	8
serve-bench	ready	450
bench	0	1044
verify	0	0
serve-prod	ready	110
gsm8k	0	99
longctx	0	104
temp-fix	0	95
verify	0	0
serve-prod	ready	110
temp-off	0	98
serve-prod	ready	110
temp-s2	0	7
serve-prod	ready	120
temp-swap	0	8
s8	1	279
```

RECIPE-VALIDATION FAIL
