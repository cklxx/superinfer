# Operator numerics tests: lead report (OPT-A … OPT-F)

Brief: `docs/brief-opt-tests-lead.md`. Lead: o55 (Claude). Workers: six Codex runs (`gpt-6-astra`,
effort `ultra`), launched with `scripts/launch-codex.sh`, one worktree each
(`~/projects/superinfer-wt/OPT-{A..F}`), all sharing the main `.venv`. Nothing was downloaded and no venv
was created. Device runs used the existing `superinfer-wt/MERGE3/.venv-gpu` read-only, with
`PYTHONPATH` set to the worktree.

## Counts

| | |
|---|---|
| map rows (distinct `(family, role, kernel)` options in `deepinfer/kernels.toml`) | **72** (the brief said 74; the toml has 39 roles, 75 options, 72 distinct) |
| options with a numerics test | **28 / 72** (12 legacy + 16 new) |
| options with a declared gap | **44 / 72** |
| pending | **0** (`--final` passes) |
| new test functions (one per new row) | **16**, in 11 files |
| covered options that executed on this machine (RTX 4070 Ti SUPER, SM89, SM90 profile) | **8**: 6 legacy plus `triton_topk_remap`, and `triton_rope_cast` with `rotary+per_token_cast` |
| duplicates refused | **0** at every merge and in every worker log. The checker never had to refuse a real duplicate, because names were fixed in the map before dispatch. Its refusal paths are exercised on synthetic trees by 66 tests in `tests/server/kernels/test_registry.py` |
| final gate line | `1155 passed, 224 skipped, 1 warning in 39.75s` |

Uniqueness checker on the merged tree (`scripts/check_test_uniqueness.py --final`):

```text
kernel test map: 72 option rows, 28 covered, 0 pending, 44 gap; 28 numerics test functions; 0 errors
```

Device numerics on the merged tree (`scripts/kernel-numerics-report.sh`, CUDA venv): `19 passed, 37 skipped`, 0 failed.

## What the lead built before dispatch

- `1576e6b`: the gate on `main` was red before this work started. `test_interface_freeze` failed on 34
  undeclared `superinfer.kernels.fused.*` symbols (OPTFUSE was merged after the CX-CONV freeze). They are
  now declared as `hide` debt in `docs/interface-surface.yaml` and `docs/interface-census.md`.
- `e83dd8f`: `docs/kernel-test-map.md`, one row per option with test file, exact function name, owner
  and status. Legacy tests own the 12 options they already covered; the 60 others were split A 14,
  B 16, C 10, D 14, E 6.
  - `scripts/check_test_uniqueness.py`, wired into `scripts/gate.sh`, enforces rules (a) to (d) plus
    "rows = toml options".
  - The `kernel_role` marker is registered in `pyproject.toml`.
  - `env.check(..., tolerance=)` lets each bucket declare its tolerances in its own file, so nobody
    edits the shared `_fixture.py`.
- `92673ea`: the briefs `docs/brief-opt-tests-{common,A..F}.md`. Each carries its exact paths and the
  sentence "you may create or edit only the files listed here; a test outside your paths is a defect
  you report, not a file you edit."

## Worker results (merged in order A → F; checker and gate after each merge)

| worker | commit | covered / gap | checker after merge | gate after merge |
|---|---|---|---|---|
| OPT-A attention | `9259835` (merge `5aff809`) | 3 / 11 | 15 covered, 46 pending, 11 gap, 0 errors | `1089 passed, 196 skipped` |
| OPT-B MoE + gate | `b5aa708` (merge `45f37c5`) | 3 / 13 | 18 covered, 30 pending, 24 gap, 0 errors | `1089 passed, 200 skipped` |
| OPT-C indexer | `5958f9d` (merge `df44723`) | 5 / 5 | 23 covered, 20 pending, 29 gap, 0 errors | `1089 passed, 206 skipped` |
| OPT-D small ops | `2b374e4` (merge `0cb8f0f`) | 2 / 12 | 25 covered, 6 pending, 41 gap, 0 errors | `1089 passed, 214 skipped` |
| OPT-E cache + glue | `e6b917f` (merge `70a1d0a`) | 3 / 3 | 28 covered, 0 pending, 44 gap, 0 errors | `1089 passed, 224 skipped` |
| OPT-F harness | `c98ea6d` (merge `8eb15fb`) | n/a | 28 covered, 0 pending, 44 gap, 0 errors | `1155 passed, 224 skipped` (+66 registry tests) |

Each worker's per-row evidence (observed error, skip reason, mutation that makes the test fail) is
in `docs/reports/opt-tests-{A..F}.md`. Every worker stayed inside its paths and no merge conflicted.
F's checker hardening (literal-only markers, async and class tests, whitespace in cells) accepted all
five buckets' tests unchanged.

## Caveats

- **Most new tests cannot execute on available hardware.** Of the 16 new covered options, 13 skip on
  SM89, for these reasons:
  - Blackwell (SM100) only: `flash_mla`, `fused_norm_rope_attn_rope_cast`, the three `*mega*`
    kernels, the three MX FP4 indexer kernels, and `fp8_einsum_fp8_out`. They will also skip on
    H200.
  - Need Hopper and FlashInfer: `flashinfer_mla_sparse_sm90`.
  - Need SM90 and DeepGEMM: `fp8_einsum_bf16_out`.
  - Need `deep_select`: `topk+convert_kv_index`.

  For these, A and E showed the test fails when the engine's own adapter code is deliberately broken
  (a CPU-side mutation), but not against the real kernel. B and C state that "fails on the old code"
  is unproven for their SM100 rows. An H200 run of `scripts/kernel-numerics-report.sh` is the next
  evidence for the SM90 rows.
- **Worker branches were red at the gate by design.** The checker refuses a test whose row is still
  `pending`, and only the lead flips rows to `covered`, which happens in the merge commit. Workers
  used `--worker OPT-X`. The common brief's "gate green" step was therefore unattainable on the
  branch, as C and D reported. On `main` the gate was green after every merge.
- **OPT-C's first run died on an API `400 Bad Request`** before committing. It was relaunched with a
  resume brief, the worktree state was kept, and the first log is `logs/OPT-C.run1.log`.
- **Legacy `test_absorb_einsum` is dead.** It tests `torch_bf16_einsum`, which the toml no longer
  lists, so it always skips with "no runner". OPT-E's tests now cover the kernels the SM90 profile
  selects. Deleting or retargeting the legacy test is left to its owner.
- **Three legacy rows produced no result in this run.** `candidate_index/torch_candidate_mqa_logits`,
  `decode_index/torch_candidate_mqa_logits` and `decode_index/fp8_paged_mqa_logits+candidate_gather`
  are mapped to legacy tests that only run the kernel the profile selects. On this device the profile
  selects the Triton kernels instead, so these options are covered in name only here.
- Out of scope for the map: E reports that paged KV write/read, engram and sampling/argmax are not
  `kernels.toml` options (see `opt-tests-E.md`).

## Options with no test, and why (44)

All 44 are GLM-5.3 or Kimi-K3 options. In each case the option has no engine call site in
`deepinfer/` or `superinfer/`, its external package is not installed, and `vendor/` is empty. A test
could only skip and would pin nothing, so the rule against hollow tests applies.

| family | role | kernel | owner | reason |
|---|---|---|---|---|
| glm_5_3 | flash_kda.prefill | `flashkda_prefill` | OPT-A | no engine KDA prefill adapter or in-tree implementation |
| glm_5_3 | flash_kda.prefill | `chunk_kda_with_fused_gate` | OPT-A | no engine KDA prefill adapter or in-tree implementation |
| glm_5_3 | kda.decode | `fused_kda_decode` | OPT-A | no engine KDA decode adapter or in-tree implementation |
| glm_5_3 | kda.decode | `fused_recurrent_kda` | OPT-A | no engine KDA decode adapter or in-tree implementation |
| glm_5_3 | causal_conv1d | `causal_conv1d` | OPT-D | no GLM engine call site or local implementation |
| glm_5_3 | fla.fused_rms_norm_gated | `fused_rms_norm_gated` | OPT-D | no GLM engine call site or local implementation |
| glm_5_3 | kda.state_checkpoint | `kda_checkpoint` | OPT-E | no engine adapter, source implementation, or importable vLLM package |
| glm_5_3 | flashinfer.mla_sparse_sm90 | `flashinfer_mla_sparse_sm90` | OPT-A | no GLM sparse MLA adapter |
| glm_5_3 | deep_gemm.fp8_paged_mqa_logits | `fp8_paged_mqa_logits` | OPT-C | no GLM adapter; the registry names external vLLM DSA/DeepGEMM |
| glm_5_3 | deep_gemm.fp8_paged_mqa_logits | `triton_sparse_indexer` | OPT-C | external vLLM sparse indexer has no engine integration here |
| glm_5_3 | indexer.topk | `indexer_topk` | OPT-C | external vLLM indexer top-k has no engine adapter here |
| glm_5_3 | indexer.topk | `flashinfer_topk` | OPT-C | external FlashInfer top-k has no engine adapter here |
| glm_5_3 | glm5.kpool_compress | `kpool_compress` | OPT-C | external vLLM kpool compression lacks engine integration |
| glm_5_3 | moe.triton_cutlass_fp8 | `triton_cutlass_moe` | OPT-B | no engine adapter; external vLLM CUTLASS MoE source/package absent |
| glm_5_3 | moe.triton_cutlass_fp8 | `triton_fused_moe` | OPT-B | no engine adapter; external vLLM fused MoE source/package absent |
| glm_5_3 | moe.flashinfer_cutlass_fp8 | `flashinfer_cutlass_moe` | OPT-B | no engine adapter; vLLM and FlashInfer absent |
| glm_5_3 | moe.flashinfer_cutlass_fp8 | `triton_cutlass_moe` | OPT-B | no EP engine adapter; external vLLM CUTLASS MoE source/package absent |
| glm_5_3 | moe.grouped_topk_sigmoid | `grouped_topk_sigmoid` | OPT-B | no GLM router adapter/source; torch.ops._C.grouped_topk is unregistered |
| glm_5_3 | moe.grouped_topk_sigmoid | `fused_topk_bias_router` | OPT-B | no engine adapter or external vLLM router implementation |
| glm_5_3 | moe.ep_dispatch | `deepep_dispatch_combine` | OPT-B | no GLM dispatch/combine adapter; deep_ep and vLLM absent; vendor/DeepEP empty |
| glm_5_3 | moe.ep_dispatch | `tp_no_dp_ep` | OPT-B | no TP preparation/finalization adapter; external vLLM no_dp_ep.py absent |
| glm_5_3 | fp8.scaled_mm_blockwise | `scaled_mm_blockwise_sm90_fp8` | OPT-D | no GLM engine call site or local implementation |
| glm_5_3 | fp8.scaled_mm_blockwise | `deepgemm_fp8_gemm_nt` | OPT-D | no GLM engine call site; DeepGEMM absent |
| glm_5_3 | fp8.per_token_group_quant | `per_token_group_quant` | OPT-D | no GLM engine call site or local implementation |
| glm_5_3 | mhc.tilelang | `mhc_tilelang` | OPT-E | no engine adapter, source implementation, or importable vLLM package |
| glm_5_3 | mhc.tilelang | `mhc_triton` | OPT-E | registry fallback only, with no engine call site, source, or importable vLLM package |
| kimi_k3 | moe.marlin_mxfp4 | `marlin_mxfp4_w4a16` | OPT-B | no K3 Marlin adapter/source; vLLM and torch.ops._moe_C.marlin_gemm_moe absent |
| kimi_k3 | kimi_k3.attn_res | `attn_res_triton` | OPT-A | no concrete AttnRes adapter or in-tree implementation |
| kimi_k3 | flash_kda.prefill_k3 | `flash_kda_prefill` | OPT-A | no concrete KDA prefill adapter or in-tree implementation |
| kimi_k3 | flash_kda.prefill_k3 | `fla_chunk_kda` | OPT-A | no concrete KDA prefill adapter or in-tree implementation |
| kimi_k3 | kda.decode_k3 | `fused_kda_decode` | OPT-A | no concrete KDA decode adapter or in-tree implementation |
| kimi_k3 | kda.decode_k3 | `fla_fused_recurrent_kda` | OPT-A | no concrete KDA decode adapter or in-tree implementation |
| kimi_k3 | flash_mla.dense_nope_576 | `flashmla_dense_nope_576` | OPT-A | no concrete dense NoPE-576 adapter |
| kimi_k3 | kimi_k3.mla_kv_insert | `fused_kimi_k3_mla_kv_insert` | OPT-D | no Kimi engine call site or local implementation |
| kimi_k3 | causal_conv1d_k3 | `causal_conv1d` | OPT-D | no Kimi engine call site or local implementation |
| kimi_k3 | causal_conv1d_k3 | `fla_causal_conv1d` | OPT-D | no Kimi fallback adapter or local implementation |
| kimi_k3 | act.situ_and_mul | `situ_and_mul` | OPT-D | no Kimi engine call site or registered implementation |
| kimi_k3 | kimi_k3.latent_moe | `latent_moe_allreduce_overlap` | OPT-B | no latent-MoE runtime; vllm.models.kimi_k3.nvidia.latent_moe_runner absent |
| kimi_k3 | moe.grouped_topk_sigmoid_k3 | `grouped_topk_sigmoid` | OPT-B | no K3 router adapter/source; torch.ops._C.grouped_topk is unregistered |
| kimi_k3 | moe.ep_dispatch_k3 | `moonep_dispatch_combine` | OPT-B | no K3 dispatch/combine adapter or MoonEP package/source |
| kimi_k3 | moe.ep_dispatch_k3 | `deepep_dispatch_combine` | OPT-B | no K3 dispatch/combine adapter; deep_ep absent; vendor/DeepEP empty |
| kimi_k3 | fla.fused_rms_norm_gated_k3 | `fused_rms_norm_gated` | OPT-D | no Kimi engine call site or local implementation |
| kimi_k3 | kimi_k3.low_latency_proj | `kimi_k3_projections_sm90` | OPT-D | no Kimi projection adapter or local implementation |
| kimi_k3 | kimi_k3.low_latency_proj | `torch_mm` | OPT-D | no Kimi projection adapter implements this fallback |
