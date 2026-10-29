# third_party — every kernel source the pinned vLLM v0.32.0 image runs

Frozen inputs, not working code: never edit here (`superinfer/align/check_tree.sh` fails if anything below changes
after its import). New kernels go under `superinfer/kernels/`. Pins: `superinfer/pins.yaml`.

## git/ — projects vLLM's CMake build fetches (cmake/external_projects/*.cmake at 5df63a72)

Checked out at the exact pinned commit with the submodules FetchContent takes, tracked files only (no .git).
`git/<name>.prov` records repository, commit and every submodule commit.

| name | commit | what it gives the image | used on H200 for V4.1 |
|---|---|---|---|
| FlashMLA | 0eee43b1 | `_flashmla_C`, `_flashmla_extension_C` | sparse MLA decode (FLASHMLA_SPARSE_DSV41) |
| DeepGEMM | 1e1842a8 (+cutlass f3fde583, deep_jit 3732a3b9) | `vllm/third_party/deep_gemm` (JIT) | FP8 GEMMs, indexer pieces |
| DeepSelect | d96d33af | `_deepselect_C` | top-k selection |
| flash-attention | 9cd61de3 | `vllm_flash_attn` (`_vllm_fa2_C`, `_vllm_fa3_C`) | not on the V4.1 decode path |
| MSA | 968061ab | `vllm/third_party/fmha_sm100` | SM100 only |
| tml-fa4 | 75765e76 | `vllm/third_party/tml_fa4` | SM100 only |
| FlashKDA | 17a037d9 | `_flashkda_C` | — |
| qutlass | e74319e3 | `_qutlass_C` | — |
| triton_kernels | triton v3.5.1 (0add6826), python/triton_kernels | `vllm/third_party/triton_kernels` | — |

## image/ — kernel packages as installed in the image (dist-packages), source files only

Copied from the image `vllm/vllm-openai:v0.32.0@sha256:befccf0e...` (amd64 manifest 6ee13335, every layer
sha256-verified, unpacked 2026-10-29): every file except compiled objects (.so, .cubin, .a, .o, .fatbin), .pyc
and files over 20 MB.

| package | version | role on H200 |
|---|---|---|
| humming (humming-kernels) | 0.1.17 | MoE expert GEMM, HUMMING MXFP4 backend (NVRTC JIT from these .cuh) |
| flashinfer (+ flashinfer_cubin, flashinfer_jit_cache) | 0.7.0.post1 | all-reduce (mnnvl) with norm fusion, sampling ops |
| tilelang, tvm_ffi | 0.1.12, 0.1.11 | mHC kernels (JIT) |
| nvidia_cutlass_dsl | 4.8.0 | CuTe DSL (SM100 mHC all-reduce; DSL runtime) |
| quack | 0.6.5 | MSA dependency |
| tokenspeed_mla, tokenspeed_triton | 0.2.15, 3.9.10.post20261008 | TokenSpeed MLA backend |
| triton | 3.7.1 | Triton compiler/runtime (rejection sampler, Markov kernels) |
| vllm/third_party, vllm/vllm_flash_attn | (vLLM build) | build-fetched code as the image ships it |

The binaries are not in git (flashinfer_cubin alone is 6.3 GB). `image-binaries.sha256` lists the sha256 of all
46,240 of them; the byte-exact files are in the pinned image, and `superinfer/align/node_check.sh` re-verifies every
installed package against its pip RECORD on each node (2026-10-29: 0 files differ on the first H200 node).
