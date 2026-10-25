# IDXD report: `decode_index` on SM90, paged sparse decode logits

Brief: `docs/brief-idxd.md`, plus the owner's mid-task correction: wire DeepGEMM SM90 first, port
vLLM/SGLang only if wiring is impossible, write our own only as the fallback.

## Path taken, and why

**Both: wired DeepGEMM SM90 where it can serve the case, and our own Triton kernel for what it cannot.
Nothing was ported from vLLM or SGLang, because neither has an SM90 logits kernel to port.**

What I checked before writing any kernel:

- **DeepGEMM @ `1fc9c66`** (the `vendor/DeepGEMM` pin, fetched to a scratch dir). The SM90 indexer
  kernels exist (`sm90_fp8_mqa_logits.cuh`, `sm90_fp8_paged_mqa_logits.cuh`,
  `scheduler/sm90_paged_mqa_logits.cuh`). Python exposes them as `deep_gemm.fp8_fp4_mqa_logits` and
  `deep_gemm.fp8_fp4_paged_mqa_logits` (`csrc/apis/attention.hpp:449,457`). On arch 9 the paged one
  asserts `block_kv == 64`, FP8 Q, 32 or 64 heads, and no `indices` (`:201-202, :233, :272-274`).
  It was **already wired** for `decode_index` with `candidates=false, page_size=64`. The paged
  *sparse* entry point `fp8_fp4_paged_sparse_mqa_logits` asserts `arch_major == 10` (`:414`). So
  the SM90 torch fallback fired in exactly two cases: **candidates=true** (DeepGEMM has no SM90
  kernel) and **page_size != 64** (DeepGEMM refuses). The index page is `block_size // ratio`, so
  page 64 depends on the engine block size.
- **vLLM** `vllm/model_executor/kernels/attention/dsa/sparse_mqa_logits.py` @ `71a8275`. Its two
  Triton kernels, `_expand_candidates_kernel` and `_sparse_topk_remap_kernel`, expand candidate
  blocks into DeepGEMM sparse ids and remap top-k columns. They compute no logits. The logits come
  from `fp8_fp4_(paged_)sparse_mqa_logits`, which the file's docstring calls "SM100 only", and the
  path supports only the MXFP4 cache. Below SM100 vLLM computes dense logits and masks them
  (`candidate_blocks.py: apply_candidate_mask`).
- **SGLang** `python/sglang/srt/layers/attention/dsv4/v41_indexer/` @ `9039662`. On SM90
  (`scoring.py: decode_scores`, `paged = get_platform().is_sm90`) it scores the whole context with
  its own FP4 `fp4_index_logits_paged` and passes a `candidate_mask`. It's dense-then-restrict
  again, over an FP4 cache we don't have.

Result:

1. **Wired DeepGEMM** for `candidates=true, page_size=64` as `fp8_paged_mqa_logits+candidate_gather`.
   This is the dense SM90 paged kernel over each row's context, then an exact gather into the
   torch fallback's compact candidate columns. It's the route vLLM and SGLang take below SM100,
   and option 2 of `docs/kernels-selection.md`.
2. **Wrote `triton_paged_mqa_logits`** for what DeepGEMM cannot serve on SM90 (page != 64), and
   for candidates generally. It reads only the W candidate keys instead of all L context keys.
   It's gated on the new build capability `triton_indexer`.

Resolved order on SM90 (`deepinfer/kernels.toml`, `decode_index`):

| # | kernel | when | reached on SM90 |
|---|---|---|---|
| 1 | `fp8_fp4_paged_mqa_logits` (DeepGEMM, unchanged) | fp8, candidates=false, page 64 | dense page 64 |
| 2 | `triton_paged_mqa_logits` | fp8, requires `triton_indexer` | everything else when the capability is detected |
| 3 | `fp8_paged_mqa_logits+candidate_gather` (DeepGEMM) | fp8, candidates=true, page 64 | candidates at page 64 without the capability |
| 4 | `torch_candidate_mqa_logits` | — | last resort |

**Why Triton is ordered before the DeepGEMM bridge.** The order follows bytes read, not a
measurement. For candidates, the bridge reads L × 132 B per row while the Triton kernel reads
W × 132 B. With V4.1's W = 2048 × 8 = 16 384, the bridge reads 16× more at L = 262 144 (a 1M
context at ratio 4). It matches Triton only when L ≤ W. If an H200 run shows DeepGEMM's per-byte
efficiency wins at the context lengths served, swap rows 2 and 3 in `kernels.toml`. That's a
two-row move with no code change.

## Signature filled

The engine already calls the fallback at `index_attn.py:_compute_decode_p_sum`. The new kernel takes
that exact call:

```python
triton_paged_mqa_logits(
    q,                                   # [tokens, heads, 128] float8_e4m3fn (or bf16), heads any count
    (views.quantized_data, views.sf_data),  # split_kv_cache(FP8_FLOAT32_SF_INDEX_KV_FORMAT): [P, page, 128] fp8, [P, page, 1] fp32
    weights,                             # [tokens, heads] fp32, query scale folded in, row stride may be padded
    candidate_blocks,                    # [tokens, n] int32 sequence-local blocks, -1 = none; dense: arange(table width)
    candidate_block_size,                # dense: page_size
    torch.zeros_like(lengths), lengths,  # starts, ends (int32)
    block_table=input_metadata.block_tables,  # [tokens, max_pages] int32
) -> logits [tokens, n * block_size] fp32  # view of a row padded to 256 columns (1024 B), padding = -inf
```

Its semantics are those of `torch_candidate_mqa_logits`'s `block_table` branch: compact column order,
`-inf` for `-1` blocks and for tokens past `ends - starts`, and the same row stride. The caller's
top-k (`deep_select.topk(..., end=topk_lens)`), `restore_candidate_indices_inplace` and
`convert_kv_index` are untouched. One change at the call site: the dense fallback's
`torch.arange(...)` is now `dtype=torch.int32`. The torch path calls `.long()` on it anyway.

Engine changes (`index_attn.py`, +27/−7): the two `select("decode_index", ...)` sites dispatch the
two new names, and `gather_candidate_logits` (8 lines) serves the bridge.
`_get_decode_metadata` returns DeepGEMM's dense schedule for the bridge and `None` for Triton.
`deepinfer/platform.py` detects `triton_indexer` the way it detects `flashinfer_mla_sparse`: it
imports `superinfer.kernels.indexer.paged_decode`, which defines `triton_paged_mqa_logits` only when
`triton` imports, behind a `cuda_runtime` prerequisite.

## Kernel structure

`superinfer/kernels/indexer/paged_decode.py`. The grid is (token, split). Each program loads its
token's Q `[heads padded to ≥16 and a power of two, 128]` and the weights into registers once. It
then walks `tiles_per_program` tiles of 128 consecutive output columns. The split count targets
4 programs per SM. For each tile it:

- loads the candidate block id of every column and forms the sequence-local token
  `block * block_size + col % block_size`;
- masks invalid columns (`-1` block, token ≥ length, column ≥ width);
- maps each valid token through the block table to (page, slot);
- gathers 128 FP8 key rows (128 B each, contiguous within a candidate block) and their FP32 scales;
- computes `tl.dot(q, kᵀ)` as an FP8×FP8 MMA with FP32 accumulation, giving `[heads, 128]`;
- applies `relu(· × sf) × w` and sums over heads;
- stores 128 logits, with `-inf` on invalid columns and on the row padding.

A tile whose columns are all invalid (the tail of a short row, or `-1` padding) skips the loads
and the MMA and only stores `-inf`. That skip is why the L=4K candidate shape runs at 663 GB/s on
its valid keys. BF16 Q is supported through the same path by upcasting K, and so is an exact BF16
MMA (`fp8_mma=False`). The config is `BLOCK_N=128, num_warps=4, num_stages=1`, picked from an
18-config sweep (`--sweep`): within ~4% of the best config on every shape measured. `num_stages`
had no effect. The `if any valid` branch keeps Triton from software-pipelining the loop.

## Correctness

**Tolerance**, stated in `tests/server/kernels/test_indexer_decode.py`: on valid columns,
`|triton − ref| ≤ 1e-3·|ref| + 1e-3·max|ref row|`. Invalid columns must be exactly `-inf` in all
three outputs (Triton, the FP32 reference, the engine's torch fallback). The padding past the width
must be `-inf`. Every Triton-selected top-512 column's reference value must reach the reference's
512th value, allowing ties within the same tolerance. Separately, the independent reference
(`reference.py: paged_mqa_logits_ref`) must equal the engine's own `torch_candidate_mqa_logits`
within 1e-5. The engine function is executed from `index_attn.py`'s source, so the test pins the
call-site semantics, not a copy.

**Observed** on the RTX 4070 Ti SUPER (SM89). "Rel to row max" is max |err| / max |ref| of the row:

| case | tokens | heads | page | layout | valid keys | max abs err | rel to row max |
|---|---:|---:|---:|---|---:|---:|---:|
| small-bf16 | 3 | 8 | 16 | dense, BF16 Q | 238 | 1.8e-7 | 1.2e-7 |
| small-fp8 | 3 | 8 | 16 | dense | 238 | 2.7e-4 | 1.8e-4 |
| v41-cand-p64 (real model) | 8 | 32 | 64 | 2048×8 candidates, shuffled, -1, past-end | 70 368 | 1.27e-3 | 3.6e-4 |
| v41-cand-p128 | 8 | 32 | 128 | same | 70 375 | 1.37e-3 | 2.8e-4 |
| long-dense-p64 (long context) | 4 | 64 | 64 | 4097-page table, L up to 262 144 | 398 250 | 1.36e-3 | 3.8e-4 |

The FP8 error (~4e-4 of the row max) comes from the FP8 MMA accumulator, not the kernel logic. The
same kernel with BF16 MMA on the same (exactly representable) values gets 3–5e-7. On SM89 BF16 MMA
costs nothing on the candidate shapes (78.8 µs both ways). It's 1.47× slower on the 64-head dense
long shape (348 vs 237 µs), which is why FP8 MMA is the default. Relative to the FP8 quantization
noise already in Q and K, 4e-4 doesn't matter, and DeepGEMM's own SM90 kernel accumulates the same
way.

The numerics harness (`tests/server/kernels/numerics/test_index.py`) now has runners for both new
kernels. Against its independent dequantized-FP32 reference, Triton scores 1.7e-4 (page 64 +
candidates), 1.4e-4 (page 32) and 2.0e-4 (page 128 + candidates), all under 1e-3. The bridge runner
needs `deep_gemm` and skips on SM89. It's covered on CPU by
`tests/server/sm90/test_indexer.py::test_sm90_candidate_page64_gathers_from_the_deepgemm_dense_kernel`:
a stub dense kernel that writes garbage past each row's length, and an exact match to the torch
fallback.

## Microbench

`.venv-gpu/bin/python bench/indexer_paged_decode.py`. Device: NVIDIA GeForce RTX 4070 Ti SUPER,
SM89, 16 GB, driver 615.71.09, torch 2.10.0+cu128, triton 3.6.0. The GPU was otherwise idle (only
`sunshine` resident, 215 MiB). Timing is CUDA events around CUDA-graph replays, because decode runs
under graphs and an eager timing measures the Python launcher: bs1 read 77 µs eager vs 12 µs graphed.
Each Triton shape gets 200 replays after 20 warmup; torch gets 20 after 2. GB/s counts valid keys
× 132 B (128 B data + 4 B scale). The baseline is the engine's `torch_candidate_mqa_logits`, the
kernel these shapes ran on SM90 before this change. Candidates are laid out as the source layer
publishes them: valid blocks ascending, then -1. All shapes use 32 heads (V4.1) except the last.

| shape | valid keys | triton p50 us | triton p95 us | GB/s | torch p50 us | torch p95 us | speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| cand bs1 L=64K p64 | 16384 | 12.2 | 13.3 | 177 | 87.0 | 90.1 | 7.1x |
| cand bs32 L=64K p64 | 524288 | 122.9 | 123.9 | 563 | 3009.5 | 3014.7 | 24.5x |
| cand bs32 L=64K p128 | 524288 | 121.9 | 122.9 | 568 | 2923.5 | 2929.7 | 24.0x |
| cand bs128 L=256K p64 | 2097152 | 508.9 | 519.2 | 544 | 11759.6 | 11767.8 | 23.1x |
| cand bs64 L=4K p64 | 262144 | 52.2 | 52.2 | 663 | 5723.1 | 5729.3 | 109.6x |
| dense bs1 L=512 p64 | 512 | 12.2 | 13.3 | 6 | 45.1 | 49.2 | 3.7x |
| dense bs64 L=2K p128 | 131072 | 16.2 | 16.4 | 1069* | 721.9 | 725.9 | 44.6x |
| dense bs8 L=64K p128 | 524288 | 121.9 | 122.9 | 568 | 3183.6 | 3186.7 | 26.1x |
| dense bs4 L=256K p64 h64 | 1048576 | 242.7 | 244.7 | 570 | 7617.5 | 7622.7 | 31.4x |

The card's DRAM peak is ~672 GB/s. The large shapes run at 544–570 GB/s, 81–85% of it. The
1069 GB/s row (marked *) is L2-resident: a 17 MB working set fits the 48 MB L2 across replays. Read that row
as cache bandwidth, not HBM.

**Where Triton loses:** against the torch reference, on none of the 9 shapes; the smallest
speedup is 3.7×. The shape where it loses to its own roofline is **batch 1**: `cand bs1 L=64K`
reaches 177 GB/s (26% of peak), and `dense bs1 L=512` is pinned at the same ~12 µs floor. One token
gives 128 programs of one tile each: fewer than two per SM on 66 SMs, too few to hide latency. Each program is a chain of three
dependent global loads (block id → page id → key rows) plus the launch, so it's bound by latency,
not bandwidth. That's also the shape where DeepGEMM's persistent, warp-specialized SM90 kernel
would beat it most clearly on H200.

## Environment, recorded

```bash
# .venv-gpu, in this worktree only (gate stays on the shared .venv):
uv venv .venv-gpu --python 3.12
uv pip install --python .venv-gpu/bin/python --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/ torch==2.10.0+cu128
#   -> torch 2.10.0+cu128, triton 3.6.0 (mirror.sjtu.edu.cn)
uv pip install --python .venv-gpu/bin/python pytest numpy
uv pip install --python .venv-gpu/bin/python -r requirements-server.txt   # pypi.tuna.tsinghua.edu.cn (uv default)
```

A first install pulled `torch 2.14.1+cu130` from `download.pytorch.org` before the mirror rule
reached me. I deleted that venv and rebuilt it from the mirrors above. DeepGEMM `1fc9c66`, vLLM and
SGLang were read from shallow git fetches over `github.com` HTTPS into `/tmp` (sparse checkouts for
vLLM/SGLang). `raw.githubusercontent.com` timed out from this network, and the `127.0.0.1:8118`
proxy refused connections at the time.

## Acceptance (after rebasing onto `main` @ `c52257b`, which carries IDXC)

- `scripts/gate.sh`: **green three runs in a row**. Each run: import check 54 modules, 8 routes,
  **1056 passed, 140 skipped**, exit 0. The 19 lab failures from the pre-rebase base
  (`m-spec.sweep.draft_lengths`) were fixed on `main` by lab-harden.
- `.venv/bin/pytest -q tests/server/kernels`: **69 passed, 25 skipped**.
- `.venv-gpu` (torch + CUDA on the SM89 box), full `tests/server`: 42 failed, 1136 passed. A clean
  worktree of `main` under the same venv has the same 42 failures, test for test: device paths
  that need packages or an SM90 this box lacks, e.g. `PlatformGPU()` refusing `sm89`. This branch
  adds 11 passing tests and no failures.

Tests changed to follow the table: `test_probe.py` (SM90 page-64 candidates now resolve to the bridge),
`test_profile.py::test_decode_kernel_selector` (adds the `triton_indexer` resolution for every page and
candidate mode, and checks torch stays last), `test_flashinfer_attention.py` (its exact capability-set
assertion now hides the Triton module), `test_table.py` (the kernel-literal check follows
`decode_index = kernels.select(...)` aliases and `in (...)` comparisons, so the new names are validated
against the table).

## LOC

| file | lines |
|---|---:|
| `superinfer/kernels/indexer/paged_decode.py` (kernel ~60, wrapper ~75, docs) | 173 |
| `superinfer/kernels/indexer/reference.py` | 51 |
| `superinfer/kernels/indexer/__init__.py` | 5 |
| `bench/indexer_paged_decode.py` | 135 |
| `tests/server/kernels/test_indexer_decode.py` | 120 |
| engine + table + platform (`index_attn.py`, `kernels.toml`, `platform.py`) | +44 / −7 |
| other tests and docs (excluding this report) | +161 / −23 |

## SM90 caveat

Nothing here has run on SM90. What is proven: correctness and speed on SM89, the table resolution,
and the bridge's gather and dispatch on CPU with a stub DeepGEMM. What remains for an H200:

1. Compile and run `triton_paged_mqa_logits` on SM90. On Hopper, Triton lowers the FP8 `tl.dot`
   to `wgmma`, whose FP8 accumulation is reduced precision. Run `test_indexer_decode.py` and the
   numerics `decode_index` rows there. The 1e-3 bound has 2.6× headroom on SM89 and has not been
   checked on wgmma.
2. Run the bridge (`fp8_paged_mqa_logits+candidate_gather`) for real. It's the first path where
   DeepGEMM's SM90 paged kernel is called with `candidates=true` metadata. The numerics runner is in
   place and skips below SM90.
3. Measure Triton against the bridge across L at W = 16 384 and settle the order of rows 2 and 3.
4. `triton_indexer` is detected only if `superinfer` is importable in the deepinfer process.
   `setup.py` packages only `deepinfer`, so a wheel install without the repo on `sys.path` silently
   resolves to the bridge or torch. That's safe, but slower.

**The one thing that could make this kernel slower than DeepGEMM's on H200: memory-level
parallelism.** DeepGEMM's SM90 paged kernel is persistent and warp-specialized. TMA producers
stream whole 64-token pages, 8 KB each, into a multi-stage shared-memory ring while `wgmma`
consumers work. This Triton kernel gathers key rows with per-thread pointer loads. It cannot use
TMA, because the rows come through a block table. And its `if any valid` tile skip already blocks
software pipelining (`num_stages` had no effect on SM89). At 4.8 TB/s each SM needs far more bytes
in flight than on a 672 GB/s card, so the ~85% of peak seen here may not carry over. If it falls
short, the fix is to drop the skip in favor of a per-row tile bound, so the loop pipelines with
`num_stages ≥ 3`, and to load whole candidate blocks (8 rows = 1 KB contiguous) per step. That only
matters for dense page-64 shapes, which the table already sends to DeepGEMM, and for the
Triton-vs-bridge order above.

## Coexistence with IDXC (`candidate_index`)

`main` @ `c52257b` merged IDXC's `triton_candidate_mqa_logits`. After the rebase the two kernels
share one package and one capability:

- **One module per kernel.** `superinfer/kernels/indexer/triton_mqa.py` (IDXC, `candidate_index`,
  prefill candidates over the gathered key sequence) and `paged_decode.py` (this work,
  `decode_index`, paged). Both take `torch_candidate_mqa_logits`' signature.
- **One shared reference.** `reference.py` keeps IDXC's `reference_candidate_mqa_logits` (flat and
  paged) as the single fp32 reference; this branch's own `paged_mqa_logits_ref` was dropped in its
  favour. It adds `engine_candidate_mqa_logits`, which executes the engine's torch fallback from
  source. `test_indexer_decode.py` and `bench/indexer_paged_decode.py` now use the shared
  reference.
- **Exports for both.** `superinfer/kernels/indexer/__init__.py` imports both modules and re-exports
  both references. It also re-exports `triton_candidate_mqa_logits` and `triton_paged_mqa_logits`
  when Triton imports.
- **One capability for both.** `triton_indexer` detection (`deepinfer/platform.py`) now imports the
  package and requires both kernel symbols, so a half-built package resolves neither.
  `test_indexer_triton.py::test_detection_needs_both_kernel_symbols_and_cuda_runtime` covers that:
  neither, either one alone, then both. `test_flashinfer_attention.py` hides the package instead of
  each submodule.
- **Both rows before torch.** In `kernels.toml`, `candidate_index` is `triton_candidate_mqa_logits` →
  torch, and `decode_index` is DeepGEMM dense → `triton_paged_mqa_logits` → DeepGEMM + gather →
  torch. Both Triton rows say `requires = ["triton_indexer"]`.
- **Both tested.** Device tests: `test_indexer_triton.py` (IDXC, 1e-5) and `test_indexer_decode.py`
  (this work, 1e-3). The numerics harness now resolves `triton_indexer` when detected and has
  runners for both. On SM89, `candidate_index [triton_candidate_mqa_logits]` scores 3.4e-7
  (bound 1e-5). `decode_index [triton_paged_mqa_logits]` scores 1.4–2.0e-4 (bound 1e-3).

The two kernels overlap: IDXC's also accepts a block table. They differ in default precision. IDXC
upcasts FP8 to FP16 for an exact dot; this kernel defaults to FP8 MMA, which on SM89 is 1.47×
faster on the 64-head dense long shape and accumulates to ~4e-4. Folding them into one kernel is
possible, but out of scope here.
