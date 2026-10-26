# Brief: task_type 155 hands TMA a 2-byte-aligned base

Branch `fix/tma-align`. CPU-side exploration is enough to find the call site; the fix must be reviewed by
reading the kernel, not by guessing. No GPU is needed to locate it, and no GPU should be rented for it.

## Evidence (H200, 2026-10-26, docs/reports/h200-run-2026-10-26.md)

The V4.1 megakernel compiles and launches; the task graph builds `Total tasks: 3193`. Then:

```
[TMA ALIGN] task_type=155 param=2 base=0x7d09cba16c02 dims=[1,1,8]
WARN: TMA addr 0x7d09cba16c02 not 16B-aligned
[TMA ALIGN] task_type=155 param=2 base=0x7d09cba16c04 dims=[1,1,8]
...
Error in tile TMA descriptor creation: invalid argument
```

The base advances by 2 bytes per task while the descriptor wants `dims=[1,1,8]`: each task is fed a base
pointer to one bf16 element instead of to the start of a 16-byte aligned tile.

## What to do

1. Map 155 to a name: `superinfer/mpk/adapters/mirage/runtime/persistent_kernel/runtime_header.h` (the
   `TaskType` enum) and the `_v41_task("<name>", ...)` call that registers it in
   `persistent_kernel.py`. Write the mapping down in the PR body.
2. Find where that op's base pointer is computed. The task receives `param=2` unaligned, so the offset is
   applied to the pointer rather than passed as an index.
3. Fix at the wiring/kernel boundary: the tensor handed to a TMA task must be the whole allocation (or a
   view whose data pointer is 16-byte aligned), and the per-position offset must travel as a kernel
   argument. If the kernel insists on a per-row base, allocate the row with 16-byte alignment and copy.
4. Add a test that does not need a GPU: for every plan op whose kernel creates a TMA descriptor, assert
   that the pointer it hands over would be 16-byte aligned. Derive the op list from the plan and the
   kernel table, never from a literal list.

## Rules

- Do not silence the warning, do not add an alignment check that skips the task, do not touch the CUDA
  header's assertion.
- One commit per idea, on `fix/tma-align`, with the task-type mapping in the message.
