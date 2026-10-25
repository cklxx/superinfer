# ATTN: the SM90 `attention` role gets a FlashInfer path

Brief: `docs/brief-attn.md`. Branch `attn`, cut from `cc2a601`. Commits: `bf60a5a`, `0b744b7`, `d69e5e5`
and the test/report commits after them.

**Verdict.** On SM90, `attention` now resolves to `flashinfer_mla_sparse_sm90` when this process can import
FlashInfer's batch-MLA wrapper. When it can't, it falls back to `torch_sparse_attention`, which stays the
last option. The adapter is proven only against a stub carrying FlashInfer 0.7.2.post1's recorded signatures.
No FlashInfer kernel has run. `absorb_einsum` (`torch_bf16_einsum`) is unchanged; nothing in the inventory
below serves it.

## 1. Inventory

Sources were read at these pins:
- FlashMLA `ba89a3466e94` (2026-09-15). DeepInfer's vendor pin `2e5429f` has only 2 `sm90` files left.
- FlashInfer wheel `flashinfer-python==0.7.2.post1` (sha256 `bfdc18b9…7922d49`, `_build_meta.__git_commit__ = beabf50`). This is what `pip install` puts on a node.
- FlashInfer `main` at `5e45550`, for the `csrc/` files (`batch_mla_sm90_{plan,run}.cu` are identical in the wheel).
- vLLM `vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm90.py` at `02e55d2`.

The brief's path `python/flashinfer/mla.py` no longer exists; MLA now lives in the package `flashinfer/mla/`.

| Repo @ pin | Path | Symbol | KV layout | Dtype | Serves V4.1 FP8 KV? | To call it from `attention_backend.py` |
|---|---|---|---|---|---|---|
| FlashInfer 0.7.2.post1 | `flashinfer/mla/_batch_mla/_wrapper.py:162`, `csrc/batch_mla_sm90_plan.cu:28`, `csrc/batch_mla_sm90_run.cu:29` (`BatchMLAPagedAttentionSM90Plan/Run`) | `BatchMLAPagedAttentionWrapper(backend="fa3")` with `.plan(metadata=MLAPlanMetadata.csr(...))` and `.run(query=, kv_cache=)` | split `ckv [pages, page_size, 512]` + `kpe [pages, page_size, 0\|64]`, CSR `qo_indptr/kv_indptr/kv_indices/kv_len_arr` (strict: `kv_indptr` diffs = `ceil(kv_len/page_size)`, `_planning.py:140`) | Q bf16/fp16. KV bf16/fp16, or FP8 E4M3 with per-tensor or per-token×128 fp32 `ckv_scale_arr` (`_fa_common.py:746`). `head_dim_ckv ∈ {128,256,512}` (`:196`). `head_dim_kpe=0` is the kernel's "no-PE MLA" (`include/flashinfer/attention/mla_hopper.cuh:108`) | **No.** V4.1 records are 512 E4M3 + 16 UE8M0 per-32 exponents (528 B). FA3 scales are 128-wide fp32; mapping 32→128 is lossy. Also **no sinks** on fa2/fa3 (`_fa_common.py:986`) | **Done** (`flashinfer_sparse_attention`). page_size=1, one request per query row, live top-k ids as `kv_indices`. ckv=512, kpe=0. Sink folded in from the base-e LSE. Decode dequantizes the selected records to bf16 pages first |
| FlashInfer 0.7.2.post1 | `flashinfer/mla/cake_dsv4.py:323` (`_target_arch`), kernels under `data/csrc/cake_dsv4/{sm_100a,sm_103a,sm_120a}` | `run_cake_dsv4`, `run_cake_dsv4_nvfp4` (DeepSeek-V4 sparse MLA, SWA + compressed tables) | uint8 pages, flat `page*page_size+slot` indices | BF16/FP8/NVFP4 | V4 formats, but **no `sm_90a` build** | Not callable on H200 |
| FlashInfer 0.7.2.post1 | `flashinfer/mla/_sparse_mla_sm120/` | `SparseMLASm120Wrapper`, `dsv41_fp8_quantize_*_sparse_mla_cache` | DSv4.1 FP8/FP4 sparse caches | FP8/FP4 | Yes, but **SM120 only** | Not callable on H200 |
| FlashMLA `ba89a34` | `flash_mla/flash_mla_interface.py:185`, `csrc/api/sparse_prefill.cpp:26` (`Fwd_Sm90_Impl`), `csrc/kernels/sm90/prefill/sparse/instantiations/phase1_k512{,_topklen}.cu` | `flash_mla_sparse_fwd(q, kv, indices, sm_scale, d_v=512, attn_sink, topk_length)` | `kv [s_kv, h_kv=1, d_qk]`, `indices [s_q, h_kv, topk]` | bf16. `d_qk ∈ {512, 576}`, `d_v = 512` (`sparse_prefill.cpp:125-126`). h_q 64/128. Native `attn_sink` + `topk_length` | Prefill takes bf16 KV, so FP8 doesn't apply. This **is** V4.1 prefill (`d_qk=512`) | `prefill_attn_varlen_sparse` already calls exactly this. Needs FlashMLA at `ba89a34` on SM90, which conflicts with vendor pin `2e5429f` (D-14) and with the same `flash_mla` module name |
| FlashMLA `ba89a34` | `flash_mla/flash_mla_interface.py:53`, `csrc/api/sparse_decode.cpp:53` (`Decode_Sm90_Impl`), `csrc/kernels/sm90/decode/sparse/instantiations/{v32,v4}_persistent_h{64,128}.cu` | `flash_mla_with_kvcache(..., is_fp8_kvcache=True, indices=..., attn_sink, extra_k_cache, ...)` + `get_mla_metadata` | paged `[blocks, block, 1, bytes]`. **V3.2 656 B** (512 E4M3 + 4 fp32 + 64 bf16) and **V4 584 B** (448 E4M3 + 64 bf16 RoPE + 7 UE8M0/64) only. `Decode_Sm90_Impl` declares `V32_KVCACHE_FORMAT, V4_KVCACHE_FORMAT` (`:59-60`); V4.1/V4.1-FP4 are SM100-only (`:94-95`) | FP8 | **No.** V4.1's 528 B format has no SM90 instantiation | Would need a V4.1 SM90 decode kernel (not in any pin), or caches written in the V4 584 B layout, which changes the checkpoint's KV quantization |
| vLLM `02e55d2` | `vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm90.py` | `FlashInferMLASparseSM90` over the FlashInfer wrapper above | same trick: page_size=1, top-k = page table, `head_dim_kpe=0` | FP8 E4M3 with per-tensor scale, or bf16 | n/a (GLM-5.3) | Reference for the graph-capturable variant: plans per step outside capture from host upper bounds and clamps `kv_end` on device (its own TODO, flashinfer#5559) |
| `vllm-project/FlashKDA` | — | — | — | — | — | Not needed for V4.1 (no KDA layers); not read |

## 2. What changed

| File | +/− | What |
|---|---|---|
| `deepinfer/kernels.toml` | +20 | Build capability `flashinfer_mla_sparse`, listed by no platform row. Option `flashinfer_mla_sparse_sm90` (`platforms=["sm90"]`, `requires=["flashinfer_mla_sparse"]`, `probe="flashinfer.mla_sparse_sm90"`) placed before `torch_sparse_attention`. One `[[probe]]` row (57 → 58) |
| `deepinfer/platform.py` | +53 −5 | New option key `requires`, validated against `[capabilities]`. `resolve_kernels` skips options with missing capabilities and records them in `KernelSet.skipped`. `KernelSet.reason(role)`. `detect_capabilities(facts)`: when the platform has `cuda_runtime` and `flashinfer.mla` exports `BatchMLAPagedAttentionWrapper` and `MLAPlanMetadata`, it adds the capability (any import exception means "not built", as in the probe). `build_profile(..., capabilities=)`. `PlatformGPU()` builds from the detected set; `resolve_checkpoint` keeps it |
| `deepinfer/model_executor/layers/attention_backend.py` | +119 −4 | `flashinfer_page_table` (CSR), `flashinfer_sparse_attention`, `flashinfer_sparse_decode`, per-device FA3 wrapper with a 128 MiB workspace. Dispatch in both entry points. Captured decode stays on torch (see §4) |
| `docs/kernels.md` | +2 −1 | Rendered row; "58 rows" |
| `requirements-server.txt` | +1 | `jsonschema==4.26.0`: `tests/server/http/test_openapi_served.py` imports it (since `6a70d6c`), but no requirements file listed it. On a fresh venv `scripts/gate.sh` failed at collection |
| tests | +384 −3 | §3. Count literals 57 → 58 |

Engine code: 192 lines added, 9 removed. Tests: 384 added, 3 changed.

The adapter maps V4.1 onto FA3 like this:
- **Q/KV split.** V4.1's 512-wide Q/KV (RoPE dims quantized into the same 512) goes in as no-PE MLA: `q_nope=q`, `q_pe=q[..., :0]`, `ckv=kv`, `kpe=kv[..., :0]`. FA3's output P·ckv is V4.1's output (d_v=512).
- **Sink.** FA3 rejects sinks, so the adapter takes the base-e LSE without one and scales the output by `sigmoid(lse - sink)`, i.e. `exp(lse) / (exp(lse) + exp(sink))`. The returned LSE stays sink-free, matching `torch_sparse_*`.
- **Empty rows.** FlashInfer leaves rows with no live index undefined. They are forced to output 0 and LSE `-inf`, matching torch.

## 3. Tests, both on this machine

- **Before:** `scripts/gate.sh` 921 passed / 3 skipped (after installing the missing `jsonschema`); `tests/server/kernels tests/server/sm90` 163 passed.
- **After:** 935 passed / 5 skipped; 175 passed / 2 skipped.

### Resolver test (`tests/server/sm90/test_flashinfer_attention.py`, 5 tests)

- **Capability present:** `kernels["attention"] == "flashinfer_mla_sparse_sm90"`, and `reason()` is `sm90: family 'deepseek_v4_1' role 'attention' selects 'flashinfer_mla_sparse_sm90'`.
- **Capability absent:** `torch_sparse_attention`, with reason `…selects 'torch_sparse_attention'; skipped 'flashinfer_mla_sparse_sm90' (lacks flashinfer_mla_sparse)`. Option order is `[flashinfer, torch]`.
- **Other platforms:** SM100 and Ascend are unaffected even with the capability.
- **Detection:** needs the import, both symbols and `cuda_runtime`. With a stubbed `flashinfer.mla` and a mocked SM90 device, `PlatformGPU()` picks FlashInfer, and still does after `resolve_checkpoint`.
- **Table validation:** `requires` is validated (2 cases in `tests/server/ortho/test_axes.py`).

**It fails on the old table.** Run with `git show cc2a601:deepinfer/kernels.toml > deepinfer/kernels.toml`, then restored:

```
E   ValueError: sm90: unknown capabilities ['flashinfer_mla_sparse']
E   ValueError: sm100: unknown capabilities ['flashinfer_mla_sparse']
E   ValueError: ascend: unknown capabilities ['flashinfer_mla_sparse']
E   AssertionError: assert frozenset({'cuda_runtime'}) == frozenset({'c..._mla_sparse'})
E   AssertionError: assert 'torch_sparse_attention' == 'flashinfer_mla_sparse_sm90'
5 failed, 7 deselected
```

### Stub contract test (same file, 7 tests)

Installing FlashInfer here is possible, but it pulls CUDA torch and a CUDA 13 toolchain, and its JIT kernels cannot run without a GPU. So the stub is the test.

**The stub.**
- `sys.modules["flashinfer.mla"]` is a stub whose `__init__`, `plan` and `run` parameter lists are copied from the 0.7.2.post1 wheel. `test_stub_carries_the_recorded_signatures` pins both as strings, so a renamed keyword raises `TypeError`.
- Its `run` computes what FA3 batch MLA computes: no sink, base-e LSE, NaN/`+inf` on rows with no pages. So the masking and sink folding are exercised for real.

**What the tests assert.**
- **Wrapper:** `backend="fa3"`, `use_cuda_graph=False`, 128 MiB uint8 workspace.
- **Every `plan` argument:** `metadata=` CSR, `num_heads`, `head_dim_ckv=512`, `head_dim_kpe=0`, `page_size=1`, `causal=False`, `sm_scale` = the caller's scale, bf16/bf16, `query_layout = kv_cache_layout = "split"`, `lse_mode="basee"`, `use_sinks=False`, and every other parameter at its default.
- **The page table, value by value.** Prefill: `qo_indptr=[0,1,2,3]`, `kv_indptr=[0,2,3,3]`, `kv_indices=[3,0,1]`, `kv_len_arr=[2,1,0]` (all int32). This covers `-1`, out-of-range ids, `index_length` truncation and an empty row. Decode with an extra cache: `kv_indptr=[0,3,4]`, `kv_indices=[0,1,3,5]` over 10 bf16 slots.
- **`run`:** `query=(q, q[..., :0])`, `kv_cache=(pages [tokens,1,512], [tokens,1,0])`, `return_lse=True`, `return_lse_base_on_e=True`, `sinks=None`.
- **Values:** prefill (with and without sink) and decode (main + extra FP8 cache, sink) match `torch_sparse_prefill` / `torch_sparse_decode`. The output uses torch's bf16 tolerance because FA3 rounds to bf16 once and the sink rescale rounds again, so the worst error is 1 bf16 ulp. LSE matches at float32 tolerance. The empty row is exactly 0 / `-inf`.
- **Other paths:** captured decode never touches the wrapper. Fused Q and FP4 KV are refused as before. An empty batch makes no call.

### Acceptance (exit codes as observed)

```
$ scripts/gate.sh                              -> exit 0, "935 passed, 5 skipped"
$ .venv/bin/python -m superinfer.kernels.probe -> exit 0, 58 rows, all no_device
$ .venv/bin/pytest -q tests/server/kernels tests/server/sm90 -> exit 0, "175 passed, 2 skipped"
```

## 4. What is proven here, and what needs an H200

| Step | Where |
|---|---|
| Table, resolution order, capability gating, reason string, detection logic | **Proven here** (resolver tests) |
| Exact arguments against the 0.7.2.post1 signatures; CSR construction; sink/LSE algebra; empty-row masking; decode dequant into bf16 pages | **Proven here** against the stub |
| FlashInfer 0.7.2.post1 imports and JIT-builds FA3 MLA with `head_dim_ckv=512, head_dim_kpe=0`, bf16, on the node's torch/CUDA | **H200** |
| The real kernel matches `torch_sparse_*` (prefill and eager decode, 64 heads, top-k 512, sink, lengths, `-1` tails, an empty row) | **H200** |
| Prefill is faster than `torch_sparse_prefill` | **H200** (asserted) |
| Eager FlashInfer decode vs. graph-captured torch decode | **H200** (decode timing is printed, not asserted). The end-to-end decision needs the engine run, see below |

On the node, the venv already has CUDA torch. Then:

```sh
.venv/bin/pip install flashinfer-python==0.7.2.post1
.venv/bin/python -m superinfer.kernels.probe | grep '"deepseek_v4_1", "kernel": "flashinfer.mla_sparse_sm90"'   # expect "status": "ok"
SUPERINFER_RUN_GPU=1 .venv/bin/pytest -q -s -m gpu tests/server/sm90/test_flashinfer_h200.py
```

- **Accept** if both tests pass. The first output line must be `sm90: … selects 'flashinfer_mla_sparse_sm90'`.
- **Reject** if any of these happens: the probe row is not `ok`; the reason line says `skipped … (lacks flashinfer_mla_sparse)`; a tolerance fails; or `prefill … flashinfer X ms, torch Y ms` has X ≥ Y.
- **Back out** by uninstalling `flashinfer-python`. Resolution returns to `torch_sparse_attention` with no code change.

**Decode under CUDA graphs keeps the torch path.** Decode runs graph-captured unless `DEEPINFER_ENFORCE_EAGER=1` (`deepinfer/worker/model_runner.py:73`). FlashInfer's `plan()` copies the live lengths to the host, which a CUDA graph cannot do, so a captured decode falls back to torch (asserted in `test_captured_decode_keeps_the_torch_path`). The gain on H200 is therefore:
- all of prefill;
- decode only with `DEEPINFER_ENFORCE_EAGER=1`.

Measuring that trade (eager FlashInfer vs. graph-captured torch) needs a served run on the node. The variant that keeps graphs is vLLM's approach: plan once per step, outside capture, from host upper bounds, and clamp `kv_end` on device. That needs a hook in `cuda_graph_runner` before replay, which is outside this adapter.

## 5. The one thing that could make this fail

**The plan cost.** `plan()` runs on every call: per layer, per step, with a host sync and CPU scheduling over `T` one-row requests.
- **Prefill:** with thousands of query rows it should be small next to the kernel, and the H200 test asserts the net gain.
- **Decode:** the sync and plan land on every layer of every eager step, and they also rule out graph capture. If that latency is larger than what FA3 saves over the torch einsums, decode gains nothing, and only prefill improves until the plan moves to once per step (§4).

A second, smaller risk is that the `head_dim_kpe=0` bf16 FA3 instantiation fails to JIT on the node's toolchain. That would show up as the first H200 test erroring, and the fallback is the uninstall above.

## Waiting on

- D-14 (vendor pins): FlashMLA `ba89a34`'s native SM90 sparse prefill (`d_qk=512`, sink and `topk_length` in-kernel, no host plan) would beat this adapter for prefill. Using it means a second FlashMLA build at a different pin.
- `absorb_einsum` on SM90 is untouched. Nothing in this inventory provides it.
