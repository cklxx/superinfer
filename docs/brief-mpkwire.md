# Brief — wire the V4.1 plan into PersistentKernel (worker MPKWIRE)

The whole rental now depends on one function. In `superinfer/mpk/builders/bind.py`, `MirageRuntime.run_decode` ends with:

```
raise NotImplementedError("Mirage runtime: PersistentKernel wiring of a fully resolved V4.1 plan needs a device session")
```

Until that is replaced by real wiring, `--engine mpk` can only run the fake runtime, so a rented 8xH200 session produces
nothing.

Deliver:

1. Read the copied runtime: `superinfer/mpk/runtime/persistent_kernel.py` (`PersistentKernel`, how a task is registered,
   how buffers are declared, what `compile()` needs), the task headers under `superinfer/mpk/runtime/include/`, and
   `superinfer/mpk/runtime/mpk.py` for the entry point. Also read `superinfer/mpk/builders/deepseek_v4_1.py` for the plan
   shape and `docs/mpk-v41-run.md` for what the run must print.
2. Write `superinfer/mpk/builders/wire.py`: `wire_plan(plan, weights, *, device) -> WiredKernel`, which walks the plan's
   ops in order, resolves each op's kernel name to the task header that implements it, registers the buffers from the
   plan's shapes, and hands the kernel to `PersistentKernel` for compile and launch. One op type per function, no
   reflection magic, no dynamic string building: a table mapping kernel name to registration function is the interface.
3. `MirageRuntime.run_decode` uses `wire_plan` when CUDA is present. If an op's kernel name has no registration function,
   the error must say which op and which kernel, in one line.
4. Anything that genuinely needs a device (compile, launch, cudaMemcpy) stays behind the CUDA branch and is never executed
   on import. Prove on this machine: the wiring table covers every op the V4.1 plan emits, with a test that walks the plan
   and asserts each kernel name maps to a callable; and that a missing entry raises with the op and kernel named.
5. Add to `docs/mpk-v41-run.md` a section "first smoke" describing the cheapest possible device test: a synthetic
   checkpoint with 4 layers written by the existing generator, one H200, one request, 8 tokens — about two minutes of GPU
   time — which proves the wiring before anyone downloads 510 GB.

Tests: at most three, black box, CPU only. No fabricated numbers. Do not edit `deepinfer/` and do not change the copied
runtime files (adapt to them, do not edit them). Branch `mpk-wire`. Commit small. Do not push, do not merge.
