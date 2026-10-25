# Worker brief — KTEST: a numerical acceptance test per kernel role, runnable on any CUDA GPU

Repo `~/projects/superinfer`, worktree cut from `main`. Read `docs/brief-common.md`.

## Why

The rented H200 hour must not be spent discovering that a kernel is numerically wrong. Every role in
`deepinfer/kernels.toml` needs a test that compares the engine's selected kernel against a reference
computed in plain torch, with a stated tolerance, on small deterministic tensors. This machine has one
RTX 4070 Ti SUPER (SM89); the tests must run there, skip cleanly when no CUDA is present, and be the
same tests that run on H200.

## Your job

1. `tests/server/kernels/numerics/`: one test module per role family — attention (paged sparse MLA),
   moe grouped GEMM, gate, mhc, index (three variants), absorb_einsum. Each test: build small
   deterministic inputs, compute the reference in float32 torch, call the engine's selected kernel
   through the adapter that already exists, compare with a stated tolerance, and print the observed
   error.
2. A shared fixture module that declares, per role, the tolerance and the reason for it (fp8 storage
   error, dequant error, reduction order). No tolerance may be invented silently: it goes in the
   fixture with a one-line justification.
3. `pytest -q -m numerics` must be a marker so CI can run it separately; with no CUDA it skips and
   says why.
4. A single report script `scripts/kernel-numerics-report.sh` that prints one table: role, tolerance,
   observed max error, pass/fail, device. That table is what a person pastes into the boot report.

## Constraints

- No GPU is not an excuse to weaken a test: write it, mark it, let it skip.
- Do not modify kernels. If a role's kernel disagrees with the reference beyond tolerance, that is a
  finding: record it, do not paper over it by loosening the tolerance.
- Use the shared venv at `/home/ckl/projects/superinfer/.venv` for tests; a CUDA-capable venv may be
  built at `.venv-gpu` if you need real device runs, and record how.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/pytest -q -m numerics tests/server/kernels/numerics
```

## Report

`docs/reports/kernel-numerics.md`: the role table from the report script (paste it), which roles have
no kernel to test yet, the tolerances with their justification, and the roles whose observed error is
too close to tolerance.
