# Task 155: retain the output allocation base

`TASK_LINEAR_SWAPAB_HOPPER = 155` is declared in
`superinfer/mpk/adapters/mirage/runtime/include/mirage/persistent_kernel/runtime_header.h:119`.
`wire._linear` calls `PersistentKernel.linear_layer`, which registers
`linear_swapAB_hopper` on SM90. Param 2 is the output, not an index or cache input.
For `router_gate` it is `router_logits`; `index_weights_proj` has the same
64-column width in the reported H200 fixture.

The native source is the pinned Mirage commit `63af900000d8928a885f7af7889a3448621e18a9`
plus `scripts/mirage-native-patches/*.patch`. Before patch 0007, the exact
output-base calculation in `src/kernel/runtime.cc` was:

```cpp
if (output_map.x >= 0) {
  size_t block_size =
      out_dt.dim[output_map.x] / bgraph.grid_dim.x;
  offset += block_size * bid.x * out_dt.stride[output_map.x];
}
// The y/z partitions contribute in the same way.
int64_t out_view_bytes = out_dt.view_offset;

tgbody.e("TensorDesc output$;", i);
tgbody.e(
    "output$.base_ptr = static_cast<char*>($) + $;",
    i,
    io_desc.name,
    offset * type::get_datatype_size(static_cast<type::DataType>(
                 io_desc.tensor.data_type)) +
        out_view_bytes);
```

`linear_layer` maps grid x to output dimension 1. With 64 tasks over 64 bf16
columns, `block_size=1`, the column stride is 1, and the element size is 2:
the descriptor bases advance by two bytes. Native write-views add their byte
offset as well. The diagnostic always prints three dimension slots even for
this two-dimensional tensor; its third printed slot does not establish a
third tensor dimension.

The starting commit for this job, `1accfed`, already contains the tiling fix
`185c705` and registration guard `1129b96`. Its actual plan therefore has zero
misaligned bases. The H200 log predates those changes; a positive alignment
failure count cannot honestly be attributed to this starting commit.

| Real native plan | TMA tasks checked | Misaligned tasks before | After | Output slice bases before | After |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reported H200 fixture, 4 layers / 64 experts | 4,977 | 0 | 0 | 4,112 | 0 |
| Full V4.1, 40 layers | 67,289 | 0 | 0 | 39,784 | 0 |

Patch `0007-linear-swapab-allocation-base.patch` now emits output byte offset
zero for task 155 and its residual variant 156. It stores the original
element offset, including a write-view's offset, in `task_metadata.task_offset`.
Both the JSON loader and direct source emission retain it. The output TMA
descriptor covers the prefix ending at this task's last row and column,
while its transfer box retains the original per-task size. The kernel divides
the element offset by `OUTPUT_STRIDE` to obtain the row and column coordinates
and applies them to the output store. This preserves clipping of the last
partial output atom. Residual loads retain their existing descriptors.
The column tiling guard remains required for aligned TMA instruction coordinates.

`tests/mpk/test_tma_native_plan.py` drives all production registrars into the
actual native graph, then walks its JSON operands using the descriptor cases
parsed from `create_tma_desc_by_task`. CUDA allocation bases are aligned, so
each descriptor's byte offset must satisfy `% 16 == 0`. No op is refused or
substituted. Torch meta tensors provide plan shapes without checkpoint data;
an explicit SM90 target avoids device discovery, and graphs with meta operands
are refused by `compile`. The test additionally requires zero output slice
bases and checks offsets against weight row partitions, including repeated
`wv_group` views. Separate native tests cover row and column output views for
both plain and residual linears.

Against the original native emitter, the new allocation-base assertion fails
with exactly 4,112 and 39,784 tasks. With patch 0007, both tests pass and both
alignment counts remain zero. Native imports also exposed a cached package
attribute in the collective registrar; it now imports the strategy from its
full submodule path, preserving the existing collective test's assertions.

All seven patches apply in order to the pinned source. The native extension
was rebuilt locally with those patches. CUDA 12.8 compiled the actual plain,
residual, and split-K swapAB templates for `sm_90a` with
`--expt-relaxed-constexpr`; the object was never executed. The native extension
and generated megakernel must be rebuilt together when using this change.

The CPU acceptance command is:

```sh
export TMPDIR=/data/tmp
python -m pytest -q tests/mpk -m "not device"
```

Result: **250 passed, 77 skipped, 2 warnings in 548.36s**. This used the
repository `.venv`, with `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`.
The native plan, output-view, wiring, and weight tests also passed together:
**43 passed in 20.13s**.

No GPU was rented or used, and no checkpoint was downloaded.
