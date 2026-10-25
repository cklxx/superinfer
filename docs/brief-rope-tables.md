# Brief: the rope tables the plan declares but nothing materializes

Branch `fix/v41-rope-tables`. CPU only. One root cause, one fix, one test.

## The evidence (measured on a rented H200, 2026-10-25)

With the toolchain right (python 3.12, torch 2.8, CUDA 12.4, the native `_native/core` built), the V4.1
plan reaches Mirage and registers 132 persistent-kernel tasks (`sm_cnt: 132`). Then the first wiring step
fails:

```
superinfer.mpk.adapters.mirage.wire.WiringError: MPK wiring: op swa_kv_store#5 (layer 0)
  kernel v41_swa_kv_store_sm90 weight cos was not loaded
```

`_swa_kv_store` (`superinfer/mpk/adapters/mirage/wire.py:392`) asks `w.weight(op, "cos")` and `"sin"`.
`_Wiring.weight` (`wire.py:508`) reads `self.weights[(op.index, key)]`, which comes from
`superinfer/mpk/builders/weights.py:fuse_weights`. That function only emits weights that appear in
`pmap.entries`, i.e. weights that have a checkpoint tensor. `deepseek_v4_1.py:322` declares `cos`/`sin`
as plan weights of shape `(spec.context, spec.qk_rope_head_dim)` but they have no checkpoint tensor
(they are derived tables), so `fuse_weights` never produces them. The only place that builds them today
is the hand-wired glue smoke (`wire.py:790`, `attach("cos", (length, rope // 2), torch.float32)`), which
the plan-driven path does not use.

## The fix

Materialize the derived rope tables in the plan-driven path, for every op whose `op.weights` declares
`cos`/`sin`, in `fuse_weights` (`weights.py:299`) after the checkpoint-mapped loop:

1. For each op and each key in `op.weights` that is not already in `out` and is `"cos"` or `"sin"`:
   compute the table of exactly the declared shape and store it as float32.
2. Use the same formula as `superinfer/mpk/adapters/cpu/runtime.py:66` (rope dim from config,
   `rope_theta`, and the yarn-style ramp already present in `weights.py` if that is what the CPU adapter
   uses). One implementation, imported by both; do not fork the math.
3. The table must cover the declared context length, indexed from position 0, interleaved per
   `V41_ROPE_INTERLEAVED` (`wire.py:75`).
4. Do not add fields to `GraphPlan`, do not change `wire.py` call sites, do not special-case an op name.

## Acceptance

- `pytest tests/mpk -x -q` passes.
- A new black-box test in `tests/mpk/` asserts the invariant, not the implementation: build the V4.1 plan
  for a tiny config, run `fuse_weights` with a synthetic `ParameterMap`, and assert that every
  `(op, key)` that `wire.py` asks for and that `deepseek_v4_1` declares exists as a tensor of the declared
  shape. Drive the list of required keys from the plan, never from a literal list of names.
- No GPU. No new dependency. Commit on `fix/v41-rope-tables` with a message that states the root cause.

## Why this and not a workaround

Feeding random cos/sin from the checkpoint generator hides the gap: the plan declares these tables and the
runtime is entitled to them. Materializing them in `fuse_weights` fixes every adapter at once (Mirage, CPU,
any future one) and keeps the checkpoint format unchanged.
