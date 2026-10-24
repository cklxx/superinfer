# Worker brief — EINSUM: remove the second plain-torch fallback and settle the indexer roles

Repo `~/projects/superinfer`, worktree cut from `main`. Read `docs/brief-common.md`.
Companion work: `docs/brief-attn.md` owns the attention role; you own the rest of the SM90 kernel
surface.

## Scope

1. **`absorb_einsum`** currently resolves to `torch_bf16_einsum` on SM90 (`deepinfer/kernels.toml:173`).
   The SM100 path is `fp8_einsum_*`. Find out, with a file path, whether DeepGEMM or another pinned
   library can do this contraction on SM90 in FP8 or BF16, and either wire it as an ordered option
   with a capability gate, or prove there is none and record the bound: what fraction of decode time
   this einsum is, and what the FP8 variant would save. A negative answer with a number is a valid
   deliverable.
2. **The indexer roles** (`index`, `candidate_index`, `decode_index`) all list `fp8_fp4_*` variants
   plus `torch_candidate_mqa_logits`. Determine for each: which variant actually runs on SM90 today,
   whether the FP4 input path is reachable at all on SM90, and which option the resolver should pick.
   Fix the ordering and the capabilities if the table is wrong.
3. **Probe truthfulness.** `superinfer/kernels/probe.py` must report, per role, the resolved kernel
   name and whether it is the last-resort torch one. Add that field and a test that fails when a role
   resolves to a `torch_*` option while a non-torch option for the same role is available.

## Rules

- No new dependency without a recorded reason and a pinned version.
- Every claim about an upstream library needs the pinned path you read it from.
- Anything you cannot settle without an H200 goes in `docs/reports/kernel-einsum.md` under "needs H200",
  with the exact command that settles it.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/python -m superinfer.kernels.probe && .venv/bin/pytest -q tests/server/kernels
```

## Report

`docs/reports/kernel-einsum.md`: the role-by-role table (role, current SM90 kernel, is it torch,
what you wired), LOC changed, tests added, and the two facts you could not settle here.
