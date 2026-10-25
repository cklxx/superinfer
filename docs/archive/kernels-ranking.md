# Report: RANK, SM90 kernel ranking

Brief: `docs/brief-rank.md`. Deliverables: `docs/kernels-ranking.md`, `docs/kernels-selection.md`,
`tests/server/kernels/test_ranking.py`. Documentation only: no code and no `kernels.toml` change.
Nothing was run on an H200. Every claim is a source read at a pinned commit (listed at the top of
the ranking), a published number, or a first-principles bound with its formula.

## Row counts by delta class (39 roles)

| delta class | rows |
|---|---|
| equal | 33 |
| better | 3 |
| not-ported | 3 |

- `better`: `deepseek_v4_1.attention` (FlashMLA `ba89a34` SM90 sparse prefill; [P] 640 TFLOPS on
  H800 against a ≥ 7.3× [F] gap to the torch path), `deepseek_v4_1.absorb_einsum` (DeepGEMM
  `fp8_einsum` → `sm90_fp8_bmm` at the existing pin; [F] ≤ 2.0×, ≤ 280 µs per decode step),
  `deepseek_v4_1.moe` (Marlin MXFP4 W4A16 at decode; [F] ≤ 1.88× expert-weight bytes,
  crossover at 103 tokens per expert).
- `not-ported`: `deepseek_v4_1.candidate_index` and `deepseek_v4_1.decode_index` (DeepGEMM sparse
  logits assert `arch_major == 10`, `attention.hpp:380,414`), and `glm_5_3.kda.decode`
  (`fused_kda_decode` instantiates only 12/24/48/96 heads, `fused_kda_decode_kernel.cu:1023-1025`;
  GLM has 64).
- `attention` counts as `better` for its prefill half. Its decode half is not-ported
  (`sparse_decode.cpp:53-65` at FlashMLA `ba89a34` has no V4.1 format on SM90); split per phase,
  it would add one more `not-ported`.
- Every GLM-5.3 and Kimi-K3 role except GLM `kda.decode` is `equal`. Those profiles were taken
  from vLLM's own SM90 choices, and no SM90 alternative has a published comparison. The unmeasured
  candidates (FlashInfer SM90 megaMoE, DeepGEMM FP8 grouped for GLM, MoonEP vs DeepEP sizes) are
  named in their rows as experiments, not as `better`.

## Callable from Python as-is

| callable from Python as-is | rows |
|---|---|
| yes | 34 |
| needs a vendored adapter | 2 |
| needs a new kernel | 3 |

**34 of 39 roles** have a best known SM90 implementation that is callable from Python without
touching a kernel library. The two adapters are a second FlashMLA build at `ba89a34` (DeepInfer
pins `2e5429f`, which has no `sm90/`) and vLLM's Marlin MoE op plus MXFP4 repack. The three new
kernels are the not-ported rows.

## Single highest-value port

**FlashMLA SM90 sparse decode for the V4.1 528 B KV format** (`deepseek_v4_1.attention`,
decode half). It is **~250 LOC** (range 200–350):

- ~170 in a vendored FlashMLA `ba89a34` fork: `config.h` V4.1 tile and scale constants, a V4.1
  K-load/dequant branch in `splitkv_mla.cuh:531-650`, the bytes-per-token case in `run()`, two
  `v41_persistent_h{64,128}.cu` instantiations, and `V41_KVCACHE_FORMAT` in `Decode_Sm90_Impl`.
- ~70 in DeepInfer: the option row, the second-package import, and the build entry.

The reason is that decode attention runs every layer of every step on the plain-torch path today.
The torch path moves ≥ 7200 B per selected token against the kernel's 528 B, a ≥ 13.6× HBM-traffic
bound [F]. That is the largest bound in the ranking and applies to the phase that dominates
serving. The SM100 V4.1 decode in FlashMLA `2e5429f`
(`csrc/cuda_kernels/sm100/decode/sparse/head64/`) is the layout reference. V4.1 has 64 heads, so
the h128-only DSM crossover (410 vs 250 TFLOPS) does not apply.

The cheapest change in the ranking is not a port: `absorb_einsum` needs one `platforms` entry in
`kernels.toml`. DeepGEMM's SM90 dispatch for `"bhr,hdr->bhd"` exists at the pinned commit, and
DeepInfer's non-torch branch already builds the 128-granularity scales it asserts.

## Corrections to earlier documents

- `docs/kernels.md`, row `deep_gemm.m_grouped_bf16_gemm_nt_contiguous` (`TODO(research)`):
  native on SM90, DeepGEMM `gemm.hpp:610-612` → `sm90_m_grouped_bf16_gemm_contiguous`.
- `docs/kernels.md`, row `deep_gemm.fp8_einsum` (`TODO(research)`, "likely `sm90_bmk_bnk_mn`"):
  the SM90 path is `sm90_fp8_bmm` (`einsum.hpp:245-247`), BF16 output, gran_k 128.
  `sm90_bmk_bnk_mn` serves the BF16 `bmk,bnk->mn` expression.
- `deepinfer/model_executor/models/v4_modules/attn.py:127` says the absorb contraction "has no
  verified Hopper FP8-einsum dispatch". It is verified at source level at DeepGEMM `1fc9c66`.
- research-glm53 row #5 / `kernels.toml` GLM `kda.decode`: `fused_kda_decode` cannot serve
  GLM-5.3's 64 KDA heads, and vLLM's GLM model calls only `fused_recurrent_kda`. The table's first
  option there is ineligible.
- research-sm90-opts row 11 ("masked grouped GEMM is the single highest-value DeepGEMM call"):
  DeepInfer already calls the psum-layout contiguous variant with `expected_m`, which reads
  per-expert offsets on device. The D2H-sync argument does not apply to it.

## Facts no caller produces (from `docs/kernels-selection.md`)

`phase`, `candidate_dense_ok`, `spec_tokens`, `kda_heads`, `state_dtype`, `m_bucket`, `ep_size`,
and the `Precision` value `expert_dtype = "fp4"` on SM90.

## Gate

`scripts/gate.sh` exits 0: imported 50 modules, 8 routes, **839 passed, 90 skipped** (the
baseline before this change was 834 passed; the 5 new tests are `test_ranking.py`). The run used
the main checkout's `.venv` linked into this worktree (gitignored), because the system `python3`
lacks `httpx` and fails the import check on the unchanged tree too.
