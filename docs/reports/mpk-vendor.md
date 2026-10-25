# MPKVENDOR — historical Mirage MPK copy, `_create_backend` real (qwen3, SM90, unvalidated on device)

Historical evidence from branch `mpk-vendor`; paths below are updated for the owned runtime.
The original read-only copy policy is superseded by `NOTICE` and `docs/brief-mpkcopy.md`.

Branch `mpk-vendor`, on `e00025f`: vendor tree, backend + tests, this report.
Upstream: `mirage-project/mirage` branch `mpk` at `63af900000d8928a885f7af7889a3448621e18a9`
(read-only clone `~/projects/mirage-mpk`). `$W` below is the checkout carrying this branch.

## 1. Vendor tree — `superinfer/mpk/runtime/` (140 files, 49,655 lines incl. one source line each)

Upstream paths are kept, so `diff -r` against the clone shows only line 1. Line 1 of every file is
`# mirage-project/mirage mpk 63af900…` (`//` for C/CUDA). `test_mirage_vendored_tree_is_upstream_plus_header`
checks every file byte-for-byte against the clone when it is present.

| Path | Files | Lines | Why |
|---|---:|---:|---|
| `include/mirage/persistent_kernel/tasks/hopper/` | 21 | 6,423 | the brief's list: linear, linear_swapAB, moe_linear_swapAB, multitoken_paged_attention, rmsnorm, norm, norm_linear, rotary_embedding, silu_mul, embedding, allreduce, smem_layout_tma, task_header, barrier, tma*, utils, wgmma, matmul_demo |
| `include/mirage/persistent_kernel/*.cuh,*.h`, `include/mirage/config.h` | 6 | 4,573 | `persistent_kernel.cuh` (the file the generated `test.cu` includes), runtime header, atoms, TMA, profiler |
| `…/tasks/{common,cute,ampere,blackwell,speculative_decoding}/` | 91 | 30,049 | the rest of the `#include "…"` closure of `persistent_kernel.cuh`; included unconditionally, so nvcc needs them even for SM90 |
| `python/mirage/mpk/` | 9 | 5,644 | `persistent_kernel.py` (3,623), `mpk.py` (516), `online_pinned_runtime.py` (385), `kv_planner.py`, `multigpu.py`, `cuda_utils.py`, `speculative.py`, `model_registry.py`, `__init__.py` |
| `python/mirage/mpk/models/` | 4 | 922 | `__init__.py` (registers every vendored `builder.py`), `graph_builder.py`, `utils.py`, `qwen3/builder.py` |
| `python/mirage/engine/model_runner.py` | 1 | 200 | upstream's `online_pinned` construction: meta + pinned ring tensors, `MPK.build`, `compile` |
| `python/mirage/{__init__,kernel,threadblock,utils,global_config,graph_dataset,visualizer,version}.py` | 8 | 1,844 | everything `import mirage` executes before it reaches `mirage.mpk` |

The include closure is vendored, not only `tasks/hopper`, so the H200 compile runs against the vendored headers
(`RUNTIME_ROOT` inside the package) rather than the clone. The only external pieces are `deps/cutlass` and
`deps/json` (symlinked, gitignored) and the native core (below).

## 2. What `_create_backend` does now

`superinfer/engine/mpk.py::_create_backend` returns `superinfer.engine._mirage._MirageBackend(config)`
(private module, 444 lines; outside the interface freeze's scan because of the leading underscore).
The `Engine` protocol, `EngineRequest`, `_DeviceBackend` and `_Step` are unchanged. The only engine change is
one new private exception class: `_Unsupported(ValueError)` is raised by `submit` before the device is touched,
and `generate` re-raises it without marking the engine FAILED.

- **Construction** (no torch, no GPU): checks `model_family == "qwen3"` (any other family:
  `no verified Mirage MPK model adapter for model family …`, so the old startup-failure test still holds),
  `max_batch_size == 1`, `device == 0` (upstream `MPK.__init__` calls `torch.cuda.set_device(rank)` with rank 0),
  `max_model_len <= 4096` (the builder attaches `position_embeddings[*][0, :4096, :]`), and `config.json`
  `model_type == "qwen3"`. Then it builds the plan (§3).
- **`start`** (current path): in a worker thread, imports `superinfer.mpk.runtime`, registers the checkpoint path as an alias of upstream's `Qwen3` builder
  (`MPK.build` looks builders up by the same name it passes to `from_pretrained`), and constructs upstream
  `ModelRunner(RunnerConfig(model=path, max_num_batched_requests=1, max_num_batched_tokens=8,
  max_seq_length=max_model_len, max_num_pages=<planner>, page_size=4096, output_dir=kernel_cache_dir,
  do_sample=False))`. That builds and compiles. Then it does what upstream `LLMEngine._ensure_kernel_running` does:
  `runtime.reset()`, `runtime.start()` (the completion drainer), and launches the persistent kernel on a thread.
- **`submit`**: refuses an empty prompt; sampled decoding (anything except `temperature == 0` or `top_k == 1`);
  `return_logprobs` / `top_logprobs`; and `ignore_eos`. Otherwise it gives the request a fresh int32 rid and calls
  `runtime.submit(rid, int64 tensor)` in a thread.
- **`step`**: polls like upstream `_StreamingMonitor`: completion first (`get_completion`), otherwise
  `find_row_for_rid`, then `get_current_step_at_row`, then `read_tokens_range(row, cursor, step)`. The cursor
  starts at the prompt length. It returns one token per call, with `eos` meaning the builder's
  `eos_token_id` (151645). If the persistent kernel thread died, the request fails and the engine is marked FAILED.
- **`release`**: `release_request(rid)` if the device already completed the request; otherwise
  `abandon_request(rid)`. The GPU keeps the row until EOS or `max_seq_length`, and the drainer frees it then.
- **`shutdown`**: `request_shutdown()`, join the kernel thread (it exits once idle), then `runtime.stop()`.

Capability descriptor, as `docs/mpk-inside-the-seam.md` proposes it: `_Plan.capabilities` =
`{"max_batch_size": 1, "roles": ("unified",), "sampling_mode": "compiled", "sampling_values": {"do_sample": False},
"logprobs": False, "images": False, "structured_output": False, "speculation": False}`.

Why greedy only: upstream registers `sampling_partial_sm100` / `sampling_reduce_sm100` tasks. An SM90 graph has
argmax only, so there is no compiled sampling to match per request. The server's default `temperature=1.0`
is therefore refused with a 400-class `ValueError`, not ignored.

## 3. Dry run (no torch, no GPU) — `python -m superinfer.engine._mirage tests/server/kernels/fixtures/qwen3-8b`

The fixture is the Qwen3-8B `config.json` shape. Every number below comes from vendored upstream code:
- `Qwen3Builder.build_from_config` runs against a recorder standing in for `PersistentKernel`, which gives the
  layer calls and their grids;
- `utils.get_configurations_from_gpu` runs with a 132-SM H200 device-property test double, which gives workers and schedulers;
- `kv_planner.pages_per_request` gives the KV page count;
- `persistent_kernel.get_compile_command(target_cc=90)` gives the nvcc line.

The helper `_vendored()` executes only those named definitions from the vendored files. Tasks per op are the
product of `grid_dim`.

```text
model: tests/server/kernels/fixtures/qwen3-8b (builder Qwen3, eos 151645)
layers: 36
workers/schedulers: 128/16 on 132 SMs
max_seq_length 4096, batched tokens 8, KV pages 1 x 4096
before layers:
    embed_layer                  grid=(1, 1, 1) tasks=1
per layer (392 tasks):
    rmsnorm_layer                grid=(8, 1, 1) tasks=8
    linear_layer                 grid=(96, 1, 1) tasks=96
    paged_attention_layer        grid=(1, 8, 1) tasks=8
    linear_with_residual_layer   grid=(64, 1, 1) tasks=64
    rmsnorm_layer                grid=(8, 1, 1) tasks=8
    linear_layer                 grid=(96, 1, 1) tasks=96
    silu_mul_layer               grid=(48, 1, 1) tasks=48
    linear_with_residual_layer   grid=(64, 1, 1) tasks=64
after layers:
    rmsnorm_layer                grid=(8, 1, 1) tasks=8
    linear_layer                 grid=(600, 1, 1) tasks=600
    argmax_partial_layer         grid=(128, 1, 1) tasks=128
    argmax_reduce_layer          grid=(1, 1, 1) tasks=1
total tasks: 14850
arch flags: -gencode=arch=compute_90a,code=sm_90a -DMPK_ENABLE_TMA -DMIRAGE_GRACE_HOPPER -DMPK_TARGET_CC=90
nvcc: nvcc permanent_output_dir/test.cu -O3 -lineinfo -I<python-include> -I$W/superinfer/mpk/runtime/include -I$W/superinfer/mpk/runtime -I$W/superinfer/mpk/runtime/include/mirage/persistent_kernel -I$W/superinfer/mpk/runtime/deps/cutlass/include -I$W/superinfer/mpk/runtime/deps/cutlass/tools/util/include -I$W/superinfer/mpk/runtime/deps/json/include -DMAX_WORKER_PER_SCHEDULER=9 -DMIRAGE_USE_CUTLASS_KERNEL=1 -gencode=arch=compute_90a,code=sm_90a -DMPK_ENABLE_TMA -DMIRAGE_GRACE_HOPPER -DNDEBUG -shared -std=c++20 -rdc=false -use_fast_math -lcuda -lcudart -lstdc++fs -Xcompiler=-fPIC --expt-relaxed-constexpr -o permanent_output_dir/test.so -DMPK_TARGET_CC=90 -DMIRAGE_BACKEND_USE_CUDA -DMODE_ONLINE_PINNED -DMPK_PINNED_RING_CAPACITY=8 -DMPK_MAX_NUM_BATCHED_REQUESTS=1 -DMPK_MAX_NUM_BATCHED_TOKENS=8 -DMPK_MAX_TOKENS_PER_REQUEST=8 -DMPK_MAX_NUM_PAGES=1 -DMPK_NUM_KV_GROUPS=1 -DMPK_MAX_SEQ_LENGTH=4096
```

## 4. What was proven on this box (4070 Ti SM89, no CUDA torch, no Mirage core)

Acceptance: `scripts/gate.sh && .venv/bin/python -m pytest -q tests/server/kernels -k mpk` → **exit 0**

```text
imported 61 modules
8 routes
kernel test map: 72 option rows, 12 covered, 60 pending, 0 gap; 12 numerics test functions; 0 errors
1110 passed, 185 skipped, 1 warning in 39.65s          # gate pytest; was 1089 passed, 184 skipped
55 passed, 1 skipped, 105 deselected, 1 warning in 0.78s   # -k mpk; was 34 passed
```

- **The 34 existing MPK tests pass unchanged.** `check_engine` gained one parameter, `make=request`, so the same
  six contract items can run with greedy requests.
- **21 new CPU tests**, plus 1 opt-in GPU test that skips here:
  - `test_mirage_backend_engine_conformance`: the full `check_engine` suite through the real `_MirageBackend`, on
    `FakePinnedRuntime`. The fake has upstream `OnlinePinnedRuntime`'s API and `persistent_kernel.cuh` step-1
    semantics: tokens written at `step+1`; completion at EOS or `max_seq_length-1`; a row held until
    `release_request`, or freed when an abandoned request completes. It also checks that the kernel thread drains
    abandoned rows before it exits.
  - Device-token streaming, device-EOS STOP, and the device `max_seq_length` limit.
  - 6 refusal cases (sampled decoding ×2, logprobs ×2, `ignore_eos`, empty prompt). Each one leaves the engine
    READY and touches nothing on the device. `top_k=1` is accepted as greedy.
  - A kernel-thread crash fails the stream and marks the engine FAILED.
  - 6 configuration refusals at `start`: batch 2, device 1, 8192 context, missing `config.json`, `glm_5_3`,
    wrong `model_type`.
  - The dry-run plan and the CLI.
  - Vendor checks: one shared source line per file; byte-identical to the clone; all 21 vendored `.py` files parse;
    `model_registry` imports and registers.
- **Vendored modules import cleanly where nothing native is needed.** Each leaf module was imported under test-double
  parent packages, because upstream `mirage/__init__.py` preloads libz3 and the native core. Two environments:
  the gate venv (no torch), and a throwaway CPU torch 2.14.1 venv in `/tmp/mpkv` (outside the worktree; nothing
  was installed into the shared venv).

| Module | gate venv | + CPU torch | Blocker |
|---|---|---|---|
| `global_config`, `graph_dataset`, `mpk.model_registry` | ok | ok | — |
| `utils`, `mpk.kv_planner`, `mpk.online_pinned_runtime`, `mpk.models.graph_builder`, `mpk.models.utils` | torch | **ok** | — |
| `mpk.cuda_utils`, `mpk.multigpu` | `cuda` | `cuda` | `cuda-python` (`cuda.bindings`) |
| `visualizer` | `graphviz` | `graphviz` | python `graphviz` |
| `mpk.models.qwen3.builder` | torch | `safetensors` | safetensors (then `mirage.core`) |
| `threadblock`, `kernel`, `mpk.speculative`, `mpk.persistent_kernel`, `mpk.mpk`, `engine.model_runner` | torch | **`mirage.core`** | native Cython/C++ core |

  The runtime's core (`persistent_kernel`, `mpk`, `model_runner`) needs `mirage.core`. That is the Cython
  extension over Mirage's C++ (`src/`, z3, cutlass, and two Rust crates). The clone's `deps/` submodules are
  empty and `python/mirage/core.pyx` is a 0-byte placeholder. Building it means fetching cutlass and z3, a Rust
  toolchain, and a CMake/CUDA build of `src/`, well past "a few GB" on a 33 GB disk. **Per the brief I stopped
  there; the core was not built.**

## 5. H200-only steps, exact commands

Prerequisites (H200 host, CUDA 12.x, Python 3.12 venv with CUDA torch):

```sh
# 1. Build the native core from the same upstream commit (needs cmake, cython, cargo; pulls z3-solver).
git clone -b mpk https://github.com/mirage-project/mirage ~/projects/mirage-mpk   # skip if present
cd ~/projects/mirage-mpk && git checkout 63af900000d8928a885f7af7889a3448621e18a9
git submodule update --init --recursive deps/cutlass deps/json deps/z3
pip install -r requirements.txt && pip install -e . -v
# 2. Hand the built pieces to the vendored tree, then drop the upstream package so only the vendored one imports.
W=~/projects/superinfer   # the checkout carrying this branch
cp python/mirage/core.cpython-312-x86_64-linux-gnu.so $W/superinfer/mpk/runtime/_native/
mkdir -p $W/superinfer/mpk/runtime/_native/lib
cp build/abstract_subexpr/release/libabstract_subexpr.so build/formal_verifier/release/libformal_verifier.so \
   $W/superinfer/mpk/runtime/_native/lib/
cp -a ~/projects/mirage-mpk/deps $W/superinfer/mpk/runtime/deps
pip uninstall -y mirage-project
pip install safetensors transformers cuda-python graphviz
```

| Step | Needs | Command (from `$W`) |
|---|---|---|
| Vendored package imports with the native core | built core | `python -c "from superinfer.mpk.runtime import RUNTIME_ROOT; from superinfer.mpk.runtime.engine.model_runner import ModelRunner; print(RUNTIME_ROOT)"` (must print a path under `superinfer/mpk/runtime/`) |
| Task-graph generation and nvcc of the vendored headers for `compute_90a` | SM90, core, cutlass | covered by the next row (`start()` compiles into `kernel_cache_dir`, and `compile()` also writes `./permanent_output_dir/`); compare its printed nvcc line with §3 |
| Real-model greedy run vs transformers (≥ 8 leading tokens identical; prints the agreement count) | H200, Qwen3 checkpoint ≤ 8B-class | `SUPERINFER_RUN_GPU=1 SUPERINFER_MPK_QWEN3=/models/Qwen3-8B .venv/bin/python -m pytest -s -q tests/server/kernels/test_mpk.py -k sm90` |
| Abort/abandon on device: next request admitted only after the abandoned one hits EOS or 4096 | H200 | same test, plus a manual `abort` after the first delta (not automated) |

`--engine mpk` through the server cannot reach this backend until CR-MPKVENDOR-1 lands, because the
registry has no qwen3 family. Even then, `--max-model-len 4096` is required, because launch defaults to
`max_position_embeddings` (40960).

## 6. Costs and limits, stated

- **Abort and early stop do not free the device.** Upstream has no per-request cancellation, so an abandoned
  request keeps running to EOS or `max_seq_length`. With batch 1 compiled, the next request waits in the ring
  until then. Host `load()` reports 0 running meanwhile. Shutdown also waits for abandoned requests, because
  the kernel exits only when idle.
- EOS is the builder's single compiled id, 151645 (`<|im_end|>`). `stop_token_ids` stop the host stream; the
  device keeps decoding until it reaches 151645.
- Context is capped at 4096 (the RoPE rows the builder attaches). The KV is 1 page × 4096 tokens.
  `max_num_batched_tokens = 8` is the prefill chunk per kernel iteration (upstream `RunnerConfig` default).
- `compile()` writes `./permanent_output_dir/` in the process CWD for `online_pinned` mode (now gitignored).
- `flush_cache` is still 0; nothing is retained (D-11).

## 7. Upstream files deliberately not vendored

| Upstream | Reason |
|---|---|
| `src/`, `deps/{cutlass,z3,json}`, `python/mirage/_cython/`, `python/mirage/core.pyx` (0 bytes) | the native core: built from the clone at the pinned commit (§5), not compiled here; `deps` are empty submodules in the clone |
| `include/mirage/{kernel,threadblock,search,transpiler,triton_transpiler,nki_transpiler,static_megakernel,cpu,utils,warp}`, `layout.h`, `type.h`, `vector_types.h` | headers of the C++ core / superoptimizer, not reached from `persistent_kernel.cuh` |
| `include/…/tasks/deprecated/` (1), 6 `tasks/ampere/` and 2 `tasks/speculative_decoding/` files | outside the include closure of `persistent_kernel.cuh` |
| `mpk/static_megakernel.py`, `static_schedule.py`, `static_harness.py`, `compiler.py`, `search.py`, `solver.py`, `cost_records.py`, `base_dynamic_shard_loader.py` | the static (offline, MoE-example) megakernel compiler; the backend uses the `online_pinned` dynamic path |
| `mpk/profiler_persistent.py`, `python/mirage/profiler.py`, `triton_profiler.py`, `mpk/plan_viewer.{py,html}` | profiling/visualisation, lazily imported only when profiling or superoptimizing |
| `mpk/models/{deepseek_v3,dflash,eagle3,glm4_moe,gpt_oss,inkling}/` | not wired: only qwen3 is targeted; `models/__init__.py` registers whatever `builder.py` files exist, so leaving them out keeps the import set small |
| `python/mirage/engine/{llm_engine,launch_server,tokenizer_manager,__init__}.py` | upstream's text-level server; `MPKEngine` + `_MirageBackend` replace it (the polling logic is ported, not imported); `engine/__init__` would import them |
| `demo/`, `tests/`, `benchmark/`, `docker/`, Rust crates | not runtime |

## 8. Change requests, waiting on, defects

- `docs/CHANGE-REQUESTS.md` **CR-MPKVENDOR-1**: add `ModelFamily.QWEN3`, so `launch._build_mpk` can select the
  backend. Workaround in use: direct `MPKEngine` construction.
- Waiting on: **D-13**. This is still not a claim that MPK serves a real model; the H200 run in §5 is the
  evidence it needs. **D-14**: `vendor/` pins untouched. D-3, D-6, D-12, D-15 and D-16 are unaffected.
- Defects found while wiring:
  - The first vendor pass missed `python/mirage/version.py`. `import mirage` would fail at its last line;
    caught by an import-closure grep before commit.
  - Upstream facts the old placeholder MPKEngine could not know, now refused explicitly: SM90 has no sampling tasks (`*_sm100`
    only); the builder's 4096-row RoPE cap; device 0 is hard-wired.
