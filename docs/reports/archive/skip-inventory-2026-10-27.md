# Desktop skip inventory, 2026-10-27

Audited checkout: `cx-engram-plan-audit`, source revision
`6b29a8ee257ff4962a493c29a34f88fd39e5169e`, in
`/home/ckl/projects/superinfer-wt/CX3`. The unrelated untracked
`docs/brief-kv-reuse.md` was left alone. No test, skip, runtime code, or branch
integration was changed for this audit; no GPU was rented or used.

## Result and revision difference

Exact command: **exit 1**, **4 failed, 436 passed, 98 skipped, 2 warnings in 458.79s (0:07:38)**. The four failures are **not skips**: each stops at the native import with `ImportError: libcudart.so.12: cannot open shared object file: No such file or directory`. Their TMA assertions did not execute. They are:

```text
tests/mpk/test_tma_native_plan.py::test_native_v41_tma_plan_has_zero_unaligned_bases[h200-fixture-]
tests/mpk/test_tma_native_plan.py::test_native_v41_tma_plan_has_zero_unaligned_bases[full-]
tests/mpk/test_tma_native_plan.py::test_native_swapab_output_views_preserve_row_and_column_offsets[False]
tests/mpk/test_tma_native_plan.py::test_native_swapab_output_views_preserve_row_and_column_offsets[True]
```

These CPU plan-emission tests are not device-marked and do not skip missing native dependencies. The test bodies import `persistent_kernel` through `_planning_kernel()` (`tests/mpk/test_tma_native_plan.py:22,79,104`). On a node they need the native build **and a discoverable CUDA 12 runtime** (the CUDA library paths are exported by `scripts/node-env.sh`). This run establishes an import prerequisite failure, not TMA correctness or a new TMA assertion regression. The original failing command was not rerun under a changed environment. **436 + 98 + 4 = 538 collected cases.**

Full command output: [pytest-full.log](../artifacts/skip-inventory-2026-10-27/pytest-full.log). The independent verbose skipped-case list is [pytest-gpu-names.log](../artifacts/skip-inventory-2026-10-27/pytest-gpu-names.log); the guard/hook proof is [guard-hook-proof.log](../artifacts/skip-inventory-2026-10-27/guard-hook-proof.log).

Interpreter: `/home/ckl/projects/superinfer/.venv/bin/python`, Python 3.12.13,
PyTorch `2.14.1+cpu`, `torch.cuda.is_available() == False`,
`SUPERINFER_RUN_GPU` unset. Triton is installed; `deep_gemm` and `flashinfer`
are absent. This describes the desktop, not an inspected rental node.

The requested baseline is **102 skips at `lead3@465c305`**. This checkout
has **98**: four cases in `tests/mpk/test_logits_capture_device.py` exist at
`465c305` and are absent here. The branches diverge at `05ba100`; this is a
revision difference, not a skip removed by this audit. The missing cases are:

```text
tests/mpk/test_logits_capture_device.py::test_stale_cache_changes_attention_rows_and_reset_restores_them
tests/mpk/test_logits_capture_device.py::test_argmax_capture_compiles_sm90_and_runs_when_supported[False]
tests/mpk/test_logits_capture_device.py::test_argmax_capture_compiles_sm90_and_runs_when_supported[True]
tests/mpk/test_logits_capture_device.py::test_native_sm90_launcher_with_capture_binding_compiles
```

Read with `git show 465c305:tests/mpk/test_logits_capture_device.py`:
`_device_cc()` at lines 22–26 skips when `SUPERINFER_RUN_GPU != "1"`, with
`pytest.skip("needs a device: SUPERINFER_RUN_GPU=1 and a local CUDA device/SDK")`.
Thus **98 + 4 = 102** accounts for the baseline difference. This is a source
comparison; the historical full suite was not rerun. On that revision, the
cache-reset and two argmax cases need CUDA/nvcc and CUTLASS headers; the native
launcher case additionally needs the Mirage native build. The launcher test
only compiles (line 107: `"compiled, not executed"`); the argmax cases execute
on SM90 but return after compilation on other architectures (lines 63–65).
All four run **nowhere in this checkout**, because their test/harness files
are absent. They are excluded from the current count.

## Counts by the mechanism that actually skipped

Counts below are mutually exclusive, using the first skip that pytest
actually reported. A `gpu` marker alone does not cause a skip. In particular,
the hook in `tests/mpk/conftest.py:35–42` applies its gate only under
`tests/mpk`; it does not gate the server kernel tests.

“Node as-is” below means an H200/SM90 CUDA 12.x environment with CUDA-enabled
PyTorch (the node bootstrap pins 2.8.0), Triton, pytest/project dependencies,
and `SUPERINFER_RUN_GPU=1`. It means **no Mirage native build is required**;
it does not promise those dependencies on an arbitrary rental image. First
use may JIT compile kernels. “Nowhere yet” distinguishes an absent dependency
in that setup from an implementation that does not exist.

| ID | Observed skip mechanism | Count | Where it runs / next gate on the node |
|---|---|---:|---|
| G1 | Opt-in plus CUDA availability: `_device_present()`/`_DEVICE` is false. MPK collection adds `pytest.mark.skip`; top-k/RoPE use `skipif`. | **82** | **80 on the node as-is**, with the prerequisites below; **2 after `scripts/build-mirage-native.sh`** (fusion-memory and relaunch-memory probes). Setting the flag is mandatory even with eight visible H200s. |
| G2 | `skipif(not torch.cuda.is_available())`, no opt-in check. | **10** | **On the node as-is**, with Triton: eight decode-index numerical cases and two one-launch profiler cases. |
| G3 | In-body SM90 gate: no CUDA or capability is not exactly `(9, 0)`. | **2** | **On the node as-is only if the named attention backend loads**. FlashInfer needs `flashinfer-python==0.7.2.post1` (installed by node bootstrap). FlashMLA is **nowhere yet in the as-is/native-build-only setup** without its separate CUTLASS/JIT prerequisites; details below. Mirage's build does not build these attention backends. |
| G4 | Module `skipif`: no CUDA **or** no Triton. | **3** | **On the node as-is** with Triton: candidate-index flat FP8, paged FP8, and paged BF16. No Mirage native build. |
| G5 | Per-test `skipif`: no `deep_gemm`, no CUDA, or capability major is not 9. This marker wins over G4 for this case. | **1** | **Nowhere yet in the as-is/native-build-only setup** when DeepGEMM is absent; runnable on H200 after installing/building the separate SM90 DeepGEMM dependency. `scripts/build-mirage-native.sh` does not supply it. |
| | **Total** | **98** | **82 + 10 + 2 + 3 + 1 = 98**, matching the pasted full-suite summary. |

Source gates: G1 is `tests/mpk/conftest.py:25–42` (77 cases),
`tests/server/kernels/test_index_topk.py:15–26` (3), and
`tests/server/kernels/test_rope_cast.py:20–28` (2). G2 is
`test_decode_index.py:16`; G3 is `test_attention_sm90.py:54–58`; G4 is
`test_candidate_index.py:17–20`; G5 is `test_candidate_index.py:80–83`.
The full node IDs, including parameter values, appear below.

### Gates hidden behind the desktop gate (not additional skips)

| Mechanism / covered cases | Observed count | Where it runs / reason |
|---|---:|---|
| Missing nvcc in the four standalone CUDA harness fixtures | **0** | **On the node as-is with nvcc**. There are 74 G1 cases: argmax slots 2, glue 26, frontend glue 26, packed operands 20. Fixtures locate nvcc through `CUDA_HOME`, `PATH`, or `~/.cache/superinfer/cuda-12.8`, then compile their own shared library from checked-in headers. They do **not** import Mirage's native core. Missing nvcc would produce `needs a device toolchain: nvcc not found ...`, instead of the desktop's collection skip. |
| Missing Mirage native core/dependencies in `BINDER.unavailable()` | **0** | **After `scripts/build-mirage-native.sh`**, for the two G1 memory probes named below. Their bodies never reached this check on desktop. **Their native-build skip is converted to FAIL by the MPK hook**, rather than remaining a skip; see the failure audit. |
| Attention backend unavailable after SM90 gate | **0** | FlashInfer: **node as-is if the package imports**. FlashMLA: **nowhere yet in the two stated setups if CUTLASS is missing**; initialize the separate FlashMLA CUTLASS tree or set `SUPERINFER_FLASHMLA_CUTLASS` to compatible headers, and provide nvcc, a compatible compiler, ninja and CUDA torch. Both then run the same reference assertions on H200. |
| Missing pinned Mirage source tree, `test_the_expert_axis_is_the_native_stride` | **0** | CPU/source assertion, already runnable here. A fresh node gets the clone **after `scripts/build-mirage-native.sh`** (or can point `MIRAGE_SRC` at an existing clone). It needs commit `63af900000d8928a885f7af7889a3448621e18a9`, not a device or compiled core. Its missing-tree skip would also become FAIL under the hook. |
| No SM90 Engram gather/gate/NVSHMEM implementation | **0** | Full Engram device execution runs **nowhere yet**: `wire.require_engram_support` refuses the missing `engram_gather`, `engram_gate`, and `engram_nvshmem_get`. The CPU/refusal tests **execute**, rather than skip. A native rebuild or H200 cannot authorize that missing device chain. |
| Unsupported dtype | **0** | There is **no dtype skip** in this suite. Dtype/refusal assertions run on CPU and on the node as-is. Packed device tests require `torch.float8_e8m0fnu`; an older torch would error, not skip. Bootstrap requires torch with that attribute. The paged BF16 candidate case is supported explicitly, not a placeholder. |
| Missing torch/numpy/Triton imports | **0** | The `importorskip` checks did not fire here. The node needs these dependencies before collection; without Triton, `test_decode_index.py:11` would be a module-level skip, not ten executed device tests. |

For G1's 80 cases requiring no Mirage core, the 74 standalone harness cases
need the CUDA toolchain; the side-stream poller needs CUDA torch; the three
top-k cases need `tvm_ffi.cpp` and nvcc for the SGLang JIT; and the two RoPE
cases need Triton. The top-k gate does **not** test for tvm-ffi, so an absent
`tvm_ffi` becomes a failure after the gate clears, not another skip
(`superinfer/kernels/upstream/sglang_dsv4_topk/__init__.py:68–89`).

FlashMLA's loader is
`superinfer/kernels/upstream/flashmla/flash_mla/flash_mla_interface.py:42–65`.
Its default `vendor/FlashMLA/csrc/cutlass/include/cute/tensor.hpp` is absent
in this desktop checkout. Mirage's build installs a **different** CUTLASS
under its runtime and does not set the FlashMLA environment variable. Do not
infer FlashMLA readiness from successful Mirage preflight. Likewise, a
successful native build does not install `deep_gemm`; the separate
`scripts/build_vendor.sh` includes the DeepGEMM vendor build.

The Engram refusal tests explicitly contain
`with pytest.raises(wire.WiringError) as error:`
(`tests/mpk/test_engram_refusal.py:45,58`), and the dtype test contains
`with pytest.raises(w.DtypeMismatchError, match=...)` followed by
`w.map_parameters(index, plan, packed_weights=False)`
(`tests/mpk/test_v41_weights.py:65–66`). Those are real passing rejection
checks, not omitted device acceptance tests.

## Assertion/failure audit

### The 98 currently skipped cases

Reading their bodies found **no proven unconditional numerical assertion
failure on a fully provisioned H200**. They are unexecuted numerical,
allocator, or stream assertions, not established passes. In particular, no
current skip is raised for Engram or an unsupported dtype. Backend absence
and backend compilation failure must be reported separately from a measured
numerical failure.

These assertions show what the easily misread cases really demand:

| Skipped test / parameters | Quoted body line and implication |
|---|---|
| `test_three_launches_hold_the_first_launchs_device_bytes` (G1) | `tests/mpk/test_relaunch_memory.py:84`: `assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]`; line 91: `assert max(launches[1:]) <= launches[0] + MARGIN, rows`. The probe really launches three times; native availability is only a prerequisite. |
| `test_on_the_card_memory_reserved_after_fusion_is_the_fused_bytes_within_the_margin` (G1) | `tests/mpk/test_fused_load.py:143`: `assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]`; line 154: `assert fused["torch_peak_reserved"] - fused["weight_bytes"] <= MARGIN, fused`. This is a load/fusion memory test; its helper can report `compile_refused` without launching the fixture (`_relaunch_memory_probe.py:153–157`). Passing does not establish fixture inference. |
| `test_eight_ranks_candidates_survive_a_bf16_sum_exactly[32/128]` (G1) | `tests/mpk/test_argmax_slots_device.py:80`: `assert torch.equal(index.cpu(), want_index)`; line 83: `assert best.tolist() == logits.float().argmax(dim=1).tolist()`. Eight ranks are **simulated on one device**; this does not exercise eight-GPU NVSHMEM. |
| `test_moe_on_an_expert_shard_computes_its_experts_and_zeroes_the_rest[3/4]` (G1) | `tests/mpk/test_packed_device.py:277`: `assert (out[b, slot].view(torch.int16) == 0).all(), f"token {b} expert {e}: not exact +0"`. This tests one shard's kernel, not multi-process communication. |
| `test_candidate_index_triton_matches_numpy_reference[paged16-bf16]` (G4) | `tests/server/kernels/test_candidate_index.py:77`: `assert_accepted(out, ref)`; helper line 61: `assert np.abs(out[valid] - ref[valid]).max() <= 1e-2`. The kernel explicitly asserts `q.dtype in (torch.float8_e4m3fn, torch.bfloat16)` at `superinfer/kernels/upstream/vllm/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py:149`. BF16 is not an expected dtype failure. |
| `test_sm90_sparse_attention_matches_numpy_reference[flashinfer/flashmla]` (G3) | `tests/server/kernels/test_attention_sm90.py:70`: `out, lse = attention.sparse_attention(`; line 76: `np.testing.assert_allclose(out.float().cpu().numpy(), ref_out, atol=2e-2, rtol=2e-2)`. Removing the backend-availability skip while the backend is absent would fail at the call, before this assertion. No numerical failure is established by absence alone. |
| `test_candidate_index_dense_gather_matches_numpy_reference` (G5) | `tests/server/kernels/test_candidate_index.py:86`: `assert_accepted(candidate_mqa_logits(*call, impl="dense_gather"), ref)`. Without DeepGEMM, removing its skip would fail on `import deep_gemm` (`superinfer/kernels/indexer/dense_gather.py:39`), not demonstrate a numerical mismatch. |
| `test_decode_index_is_one_launch[vllm/sglang]` (G2) | `tests/server/kernels/test_decode_index.py:104`: `assert len(kernels) == 1, kernels`. These are profiler assertions, not extra numerical cases. |

The two memory probes have a concrete **missing-build failure** on a node:
`test_fused_load.py:133` and `test_relaunch_memory.py:80` say
`pytest.skip(f"needs the native Mirage build: {reason}")`. The exact required
substring is `needs a device`; their reasons do not contain it. Therefore
`tests/mpk/conftest.py:52–54` turns them into FAIL when CUDA/opt-in allows
their bodies to reach the missing native build. This is an infrastructure
failure, not evidence that their memory assertions ran. Build native first.

### Two additional tests become failures on the H200 node

These are **not part of the 98 desktop skips**: they pass here because they
test the missing-device path. On a sufficiently provisioned H200 node, both
try to skip, and the same hook changes that outcome to FAIL. This also occurs
without `SUPERINFER_RUN_GPU=1`: neither test is marked `gpu`.

1. `tests/mpk/test_single_card.py::test_without_an_sm90_card_the_smoke_fails_in_one_line_and_writes_nothing`.
   Line 181 is `pytest.skip("an SM90 card with room for the fixture is visible")`.
   The hidden assertions are line 184,
   `assert last.startswith("SMOKE-W4A8: FAIL ") and "nothing written or launched" in last`,
   and line 185, `assert not (tmp_path / "fx").exists()`.
   With the guard removed on a working node, smoke proceeds to
   `model = ensure_fixture(a.fixture)` (`single_card.py:632`), which writes
   the fixture, instead of taking the absent-device path. These assertions
   do not become successful device acceptance assertions. The exact later
   failure depends on whether smoke itself succeeds or hits another error.

2. `tests/mpk/test_bench_layouts.py::test_without_eight_sm90_cards_the_8_card_bench_fails_in_one_line`.
   Line 94 is `pytest.skip("eight SM90 cards are visible")`.
   Line 97 asserts
   `assert last.startswith("BENCH-W4A8: FAIL ") and "nothing loaded or launched" in last`.
   With the guard removed, its `sc.main(["bench", "--layout", "8"])`
   supplies no `--model`. The device-present path raises
   `Refused("eight-card device run needs --model RELEASE_DIR")`
   (`single_card.py:925–926`), so the quoted assertion fails: the output
   does not contain `nothing loaded or launched`.

The hook itself is definitive even with both skips **retained**:

```python
# tests/mpk/conftest.py:51–54
reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
if DEVICE_SKIP not in reason:
    report.outcome = "failed"
    report.longrepr = f"tests/mpk skip without '{DEVICE_SKIP}' in its reason: {reason}"
```

Desktop proof invoked the two original test functions with only
`sc.device_problem` returning `None`, caught their original `pytest.skip`,
then passed each report through the original reporting hook. It did not
remove/alter a skip or call smoke/bench/device code. Transcript:

```text
CPU simulation only: device_problem returns None; original skip statements and report hook run; no device launch.
test_without_an_sm90_card_the_smoke_fails_in_one_line_and_writes_nothing: failed: tests/mpk skip without 'needs a device' in its reason: Skipped: an SM90 card with room for the fixture is visible
test_without_eight_sm90_cards_the_8_card_bench_fails_in_one_line: failed: tests/mpk skip without 'needs a device' in its reason: Skipped: eight SM90 cards are visible
```

These are source/CPU-simulation findings, not GPU execution results. No
change to the guards or hook was made in this documentation-only task.

## Node execution record to request before accepting a device result

Use verbose per-case output so an assertion PASS/FAIL can be distinguished
from a skip. The same full suite with no opt-in leaves **82 of these 98
cases skipped even on H200**, before any native check. With opt-in and native
built, attention availability and DeepGEMM remain independent gates. The
other **16** cases (G2–G5) do not check the opt-in flag, so the full command
can launch device kernels on H200 even with that flag unset.

```bash
source scripts/node-env.sh
mkdir -p "$TMPDIR"
export SUPERINFER_RUN_GPU=1
# Native-dependent G1 cases require this successful build and import:
bash scripts/build-mirage-native.sh
"$PY" -c 'import torch, triton, tvm_ffi.cpp; assert torch.cuda.is_available(); assert torch.cuda.get_device_capability() == (9, 0); from superinfer.mpk.adapters.mirage import BINDER; assert BINDER.unavailable() is None, BINDER.unavailable()'
# Optional backend cases must be preflighted separately, or retained as explicit skips:
"$PY" -c 'import deep_gemm'
"$PY" -c 'from superinfer.kernels import attention; assert attention.available("flashinfer"); assert attention.available("flashmla")'
set -o pipefail
"$PY" -m pytest tests -vv -rs 2>&1 | tee /data/skip-inventory-node-pytest.log
```

The attention preflight can JIT compile and must be run on the node. Its
`available()` implementation catches **all** loader/build exceptions
(`superinfer/kernels/attention/__init__.py:38–64`), so pytest's secondary
`"is not built in this process"` skip can hide a broken backend build as
well as a missing package. A CUDA error that escapes the tested call, a
failed numerical assertion, a setup failure, and a skip are distinct outcomes.
The two missing-device tests above will still report hook failures until
their independently owned test/hook contract is fixed; this inventory does
not predict an all-green node suite. None of the 98 current cases launches
an eight-rank distributed acceptance test; full Engram execution remains
refused independently of these unit-test outcomes.

Audit validation compared the pasted tail byte-for-byte with the captured
tail, checked 98 unique node IDs against the verbose run, and independently
counted both lists into G1–G5 (82/10/2/3/1). Whitespace checks cover the
authored report and the two short evidence logs. `pytest-full.log` preserves
pytest's original traceback formatting, including its trailing whitespace;
an unrestricted `git diff --check` reports that captured whitespace.

## Full-suite command and pasted `-rs` tail

Executed in this checkout, with output captured using `tee` and shell
`pipefail`:

```bash
/home/ckl/projects/superinfer/.venv/bin/python -m pytest -q tests -rs
```

```text
=========================== short test summary info ============================
SKIPPED [2] tests/mpk/test_argmax_slots_device.py:53: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [1] tests/mpk/test_fused_load.py:115: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [6] tests/mpk/test_glue6_device.py:90: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [4] tests/mpk/test_glue6_device.py:133: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [6] tests/mpk/test_glue6_device.py:163: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [2] tests/mpk/test_glue6_device.py:210: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [6] tests/mpk/test_glue6_device.py:227: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [2] tests/mpk/test_glue6_device.py:245: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [6] tests/mpk/test_glue6_fe_device.py:123: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [4] tests/mpk/test_glue6_fe_device.py:152: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [2] tests/mpk/test_glue6_fe_device.py:174: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [4] tests/mpk/test_glue6_fe_device.py:192: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [6] tests/mpk/test_glue6_fe_device.py:217: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [4] tests/mpk/test_glue6_fe_device.py:246: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [10] tests/mpk/test_packed_device.py:149: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [6] tests/mpk/test_packed_device.py:192: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [2] tests/mpk/test_packed_device.py: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [2] tests/mpk/test_packed_device.py:245: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [1] tests/mpk/test_relaunch_memory.py:72: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [1] tests/mpk/test_single_card.py:208: needs a device: set SUPERINFER_RUN_GPU=1 on an SM90 node (docs/mpk-v41-run.md)
SKIPPED [2] tests/server/kernels/test_attention_sm90.py:56: needs an SM90 device
SKIPPED [3] tests/server/kernels/test_candidate_index.py:68: needs CUDA and Triton
SKIPPED [1] tests/server/kernels/test_candidate_index.py:80: dense_gather needs deep_gemm on SM90
SKIPPED [8] tests/server/kernels/test_decode_index.py:69: needs a device: no CUDA device visible
SKIPPED [2] tests/server/kernels/test_decode_index.py:93: needs a device: no CUDA device visible
SKIPPED [3] tests/server/kernels/test_index_topk.py:42: needs a device: set SUPERINFER_RUN_GPU=1 with CUDA
SKIPPED [1] tests/server/kernels/test_rope_cast.py:47: needs a device: set SUPERINFER_RUN_GPU=1 with CUDA and Triton
SKIPPED [1] tests/server/kernels/test_rope_cast.py:65: needs a device: set SUPERINFER_RUN_GPU=1 with CUDA and Triton
4 failed, 436 passed, 98 skipped, 2 warnings in 458.79s (0:07:38)
```

## Every current skipped case

Names were obtained separately, without changing any gate, using:

```bash
/home/ckl/projects/superinfer/.venv/bin/python -m pytest tests -m gpu -vv -rs
```

That run reported `98 skipped, 440 deselected, 1 warning in 1.68s`, exit 0.
Every current skip is among these 98 `gpu` cases. Each node ID occurs once;
group membership below partitions the full-suite skip summary.

### G1: 82 cases

```text
tests/mpk/test_argmax_slots_device.py::test_eight_ranks_candidates_survive_a_bf16_sum_exactly[32]
tests/mpk/test_argmax_slots_device.py::test_eight_ranks_candidates_survive_a_bf16_sum_exactly[128]
tests/mpk/test_fused_load.py::test_on_the_card_memory_reserved_after_fusion_is_the_fused_bytes_within_the_margin
tests/mpk/test_glue6_device.py::test_router_topk_matches_route_tokens[128-0-384-6-384-1]
tests/mpk/test_glue6_device.py::test_router_topk_matches_route_tokens[128-0-384-6-384-2]
tests/mpk/test_glue6_device.py::test_router_topk_matches_route_tokens[128-1-24-3-32-3]
tests/mpk/test_glue6_device.py::test_router_topk_matches_route_tokens[256-0-384-6-384-1]
tests/mpk/test_glue6_device.py::test_router_topk_matches_route_tokens[256-0-384-6-384-2]
tests/mpk/test_glue6_device.py::test_router_topk_matches_route_tokens[256-1-24-3-32-3]
tests/mpk/test_glue6_device.py::test_inverse_rope_is_the_conjugate_rotation_of_the_last_lanes[0-128]
tests/mpk/test_glue6_device.py::test_inverse_rope_is_the_conjugate_rotation_of_the_last_lanes[0-256]
tests/mpk/test_glue6_device.py::test_inverse_rope_is_the_conjugate_rotation_of_the_last_lanes[1-128]
tests/mpk/test_glue6_device.py::test_inverse_rope_is_the_conjugate_rotation_of_the_last_lanes[1-256]
tests/mpk/test_glue6_device.py::test_split_and_merge_equal_the_reference_attention[0-True-128]
tests/mpk/test_glue6_device.py::test_split_and_merge_equal_the_reference_attention[0-True-256]
tests/mpk/test_glue6_device.py::test_split_and_merge_equal_the_reference_attention[1-False-128]
tests/mpk/test_glue6_device.py::test_split_and_merge_equal_the_reference_attention[1-False-256]
tests/mpk/test_glue6_device.py::test_split_and_merge_equal_the_reference_attention[2-True-128]
tests/mpk/test_glue6_device.py::test_split_and_merge_equal_the_reference_attention[2-True-256]
tests/mpk/test_glue6_device.py::test_index_logits_match_the_reference_per_token[128]
tests/mpk/test_glue6_device.py::test_index_logits_match_the_reference_per_token[256]
tests/mpk/test_glue6_device.py::test_index_topk_orders_like_the_reference_with_ties[0-1152-512-1152-128]
tests/mpk/test_glue6_device.py::test_index_topk_orders_like_the_reference_with_ties[0-1152-512-1152-256]
tests/mpk/test_glue6_device.py::test_index_topk_orders_like_the_reference_with_ties[1-1152-512-1000-128]
tests/mpk/test_glue6_device.py::test_index_topk_orders_like_the_reference_with_ties[1-1152-512-1000-256]
tests/mpk/test_glue6_device.py::test_index_topk_orders_like_the_reference_with_ties[2-256-512-200-128]
tests/mpk/test_glue6_device.py::test_index_topk_orders_like_the_reference_with_ties[2-256-512-200-256]
tests/mpk/test_glue6_device.py::test_logits_then_topk_equal_index_topk_end_to_end[128]
tests/mpk/test_glue6_device.py::test_logits_then_topk_equal_index_topk_end_to_end[256]
tests/mpk/test_glue6_fe_device.py::test_swa_store_writes_deepinfers_record_at_the_ring_slot[0-145-128]
tests/mpk/test_glue6_fe_device.py::test_swa_store_writes_deepinfers_record_at_the_ring_slot[0-145-256]
tests/mpk/test_glue6_fe_device.py::test_swa_store_writes_deepinfers_record_at_the_ring_slot[0-1-128]
tests/mpk/test_glue6_fe_device.py::test_swa_store_writes_deepinfers_record_at_the_ring_slot[0-1-256]
tests/mpk/test_glue6_fe_device.py::test_swa_store_writes_deepinfers_record_at_the_ring_slot[1-40-128]
tests/mpk/test_glue6_fe_device.py::test_swa_store_writes_deepinfers_record_at_the_ring_slot[1-40-256]
tests/mpk/test_glue6_fe_device.py::test_gather_dequantizes_the_window_then_the_topk_records[1000-128]
tests/mpk/test_glue6_fe_device.py::test_gather_dequantizes_the_window_then_the_topk_records[1000-256]
tests/mpk/test_glue6_fe_device.py::test_gather_dequantizes_the_window_then_the_topk_records[70-128]
tests/mpk/test_glue6_fe_device.py::test_gather_dequantizes_the_window_then_the_topk_records[70-256]
tests/mpk/test_glue6_fe_device.py::test_gather_on_a_window_only_layer_shorter_than_the_window[128]
tests/mpk/test_glue6_fe_device.py::test_gather_on_a_window_only_layer_shorter_than_the_window[256]
tests/mpk/test_glue6_fe_device.py::test_index_q_prep_ropes_casts_per_head_and_folds_the_scales[True-128]
tests/mpk/test_glue6_fe_device.py::test_index_q_prep_ropes_casts_per_head_and_folds_the_scales[True-256]
tests/mpk/test_glue6_fe_device.py::test_index_q_prep_ropes_casts_per_head_and_folds_the_scales[False-128]
tests/mpk/test_glue6_fe_device.py::test_index_q_prep_ropes_casts_per_head_and_folds_the_scales[False-256]
tests/mpk/test_glue6_fe_device.py::test_index_k_store_writes_the_completed_compressed_slot_only[2-300-128]
tests/mpk/test_glue6_fe_device.py::test_index_k_store_writes_the_completed_compressed_slot_only[2-300-256]
tests/mpk/test_glue6_fe_device.py::test_index_k_store_writes_the_completed_compressed_slot_only[2-301-128]
tests/mpk/test_glue6_fe_device.py::test_index_k_store_writes_the_completed_compressed_slot_only[2-301-256]
tests/mpk/test_glue6_fe_device.py::test_index_k_store_writes_the_completed_compressed_slot_only[1-301-128]
tests/mpk/test_glue6_fe_device.py::test_index_k_store_writes_the_completed_compressed_slot_only[1-301-256]
tests/mpk/test_glue6_fe_device.py::test_compress_pools_normalizes_and_stores_the_completed_row[2-128]
tests/mpk/test_glue6_fe_device.py::test_compress_pools_normalizes_and_stores_the_completed_row[2-256]
tests/mpk/test_glue6_fe_device.py::test_compress_pools_normalizes_and_stores_the_completed_row[1-128]
tests/mpk/test_glue6_fe_device.py::test_compress_pools_normalizes_and_stores_the_completed_row[1-256]
tests/mpk/test_packed_device.py::test_linear_matches_dequantise_then_bf16_gemm[0-128]
tests/mpk/test_packed_device.py::test_linear_matches_dequantise_then_bf16_gemm[0-256]
tests/mpk/test_packed_device.py::test_linear_matches_dequantise_then_bf16_gemm[1-128]
tests/mpk/test_packed_device.py::test_linear_matches_dequantise_then_bf16_gemm[1-256]
tests/mpk/test_packed_device.py::test_linear_matches_dequantise_then_bf16_gemm[2-128]
tests/mpk/test_packed_device.py::test_linear_matches_dequantise_then_bf16_gemm[2-256]
tests/mpk/test_packed_device.py::test_linear_matches_dequantise_then_bf16_gemm[3-128]
tests/mpk/test_packed_device.py::test_linear_matches_dequantise_then_bf16_gemm[3-256]
tests/mpk/test_packed_device.py::test_linear_matches_dequantise_then_bf16_gemm[4-128]
tests/mpk/test_packed_device.py::test_linear_matches_dequantise_then_bf16_gemm[4-256]
tests/mpk/test_packed_device.py::test_moe_matches_dequantise_then_bf16_gemm[0-128]
tests/mpk/test_packed_device.py::test_moe_matches_dequantise_then_bf16_gemm[0-256]
tests/mpk/test_packed_device.py::test_moe_matches_dequantise_then_bf16_gemm[1-128]
tests/mpk/test_packed_device.py::test_moe_matches_dequantise_then_bf16_gemm[1-256]
tests/mpk/test_packed_device.py::test_moe_matches_dequantise_then_bf16_gemm[2-128]
tests/mpk/test_packed_device.py::test_moe_matches_dequantise_then_bf16_gemm[2-256]
tests/mpk/test_packed_device.py::test_moe_with_no_local_routed_rows_completes_and_writes_nothing
tests/mpk/test_packed_device.py::test_moe_on_an_expert_shard_computes_its_experts_and_zeroes_the_rest[3]
tests/mpk/test_packed_device.py::test_moe_on_an_expert_shard_computes_its_experts_and_zeroes_the_rest[4]
tests/mpk/test_packed_device.py::test_moe_shard_with_no_selected_expert_completes_with_zeros
tests/mpk/test_relaunch_memory.py::test_three_launches_hold_the_first_launchs_device_bytes
tests/mpk/test_single_card.py::test_the_step_poller_observes_a_running_launch_from_a_side_stream
tests/server/kernels/test_index_topk.py::test_index_topk_matches_numpy_reference[sglang_v2-True]
tests/server/kernels/test_index_topk.py::test_index_topk_matches_numpy_reference[sglang_v2-False]
tests/server/kernels/test_index_topk.py::test_index_topk_matches_numpy_reference[sglang_v1-True]
tests/server/kernels/test_rope_cast.py::test_rope_cast_bf16_before_the_cast_matches_the_numpy_reference
tests/server/kernels/test_rope_cast.py::test_rope_cast_fp8_and_scales_match_the_numpy_reference_and_other_calls_are_rejected
```

### G2: 10 cases

```text
tests/server/kernels/test_decode_index.py::test_decode_index_matches_numpy_reference[(4, 3000, 32, 64, (256, 8))-vllm]
tests/server/kernels/test_decode_index.py::test_decode_index_matches_numpy_reference[(4, 3000, 32, 64, (256, 8))-sglang]
tests/server/kernels/test_decode_index.py::test_decode_index_matches_numpy_reference[(3, 1500, 32, 128, None)-vllm]
tests/server/kernels/test_decode_index.py::test_decode_index_matches_numpy_reference[(3, 1500, 32, 128, None)-sglang]
tests/server/kernels/test_decode_index.py::test_decode_index_matches_numpy_reference[(2, 777, 64, 64, None)-vllm]
tests/server/kernels/test_decode_index.py::test_decode_index_matches_numpy_reference[(2, 777, 64, 64, None)-sglang]
tests/server/kernels/test_decode_index.py::test_decode_index_matches_numpy_reference[(5, 2100, 32, 64, (96, 16))-vllm]
tests/server/kernels/test_decode_index.py::test_decode_index_matches_numpy_reference[(5, 2100, 32, 64, (96, 16))-sglang]
tests/server/kernels/test_decode_index.py::test_decode_index_is_one_launch[vllm]
tests/server/kernels/test_decode_index.py::test_decode_index_is_one_launch[sglang]
```

### G3: 2 cases

```text
tests/server/kernels/test_attention_sm90.py::test_sm90_sparse_attention_matches_numpy_reference[flashinfer]
tests/server/kernels/test_attention_sm90.py::test_sm90_sparse_attention_matches_numpy_reference[flashmla]
```

### G4: 3 cases

```text
tests/server/kernels/test_candidate_index.py::test_candidate_index_triton_matches_numpy_reference[flat-fp8]
tests/server/kernels/test_candidate_index.py::test_candidate_index_triton_matches_numpy_reference[paged-fp8]
tests/server/kernels/test_candidate_index.py::test_candidate_index_triton_matches_numpy_reference[paged16-bf16]
```

### G5: 1 cases

```text
tests/server/kernels/test_candidate_index.py::test_candidate_index_dense_gather_matches_numpy_reference
```
