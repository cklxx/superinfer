# Brief: the SM90 MoE tasks may not be split across the grid

Branch `fix/moe-grid`. CPU only. This is the second finding from the TMA work
(`docs/archive/brief-tma-align.md`); the code was not verified.

## The claim to verify

`wire.py` registers the MoE linear steps with the split on **grid.x**:

```
304: def _moe_w13(w: _Wiring, op): ...
        w.pk.moe_w13_linear_layer(..., grid_dim=(_linear_tasks(out.dim(2)), 1, 1), ...)
317: def _moe_w2(w: _Wiring, op): ...
        w.pk.moe_w2_linear_layer(..., grid_dim=(_linear_tasks(out.dim(2)), 1, 1), ...)
```

While the runtime's own tensor maps place the split on **grid.y** (`(-1, 1, -1)` for the weight and
`(-1, 2, -1)` for the output; see the FP8 sibling `moe_w13_fp8_layer` for the shape of the mapping).
If that holds for the bf16 SM90 layer too, then `grid.x = n` starts n tasks that each compute the whole
GEMM: wrong cost, possibly wrong output.

Verify by reading `superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py`:
`moe_w13_linear_layer` and `moe_w2_linear_layer` (bf16/SM90, near line 2033), the `tb_graph.new_input(...)`
axis tuples, and how `TBGraph` maps grid axes to tensor dims. State the finding in one sentence with the
line numbers, then fix it:

- If the split axis is grid.y, pass `grid_dim=(1, n, 1)` from `wire.py` — or, if the kernel takes the
  split from grid.x through a different parameter, pass whatever matches; the wiring must follow the
  kernel, not the other way round.
- If the claim is wrong, say so plainly in the PR body and change nothing.

## Acceptance

- A black-box test in `tests/mpk/` that asserts the invariant: for every MoE op, the grid dimension the
  wiring sets equals the dimension the kernel's tensor maps split on. Derive both from the code/plan, no
  literal lists of op names.
- `pytest tests/mpk -x -q` green; `pytest tests -q` green.
- One commit, message stating the root cause (or the refutation).

## Rules

- No GPU.
- Do not "fix" by disabling the MoE split (single task): if n tasks are started, they must divide work.
- If the kernel cannot be made to split, say so and leave the code as it is, with the test marked as the
  evidence — a documented wrong split beats a silent one.
