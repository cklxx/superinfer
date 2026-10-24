# Boot gate, second half — kernel readiness

Owner's ruling: **kernel 弄好才能开机.** The first gate (`docs/readiness-to-boot.md`) proved the
service, the contract and the config path. It did not prove the kernels. This file adds the missing
half and overrides the VERDICT until every row here is green.

## The seven rows

| # | Requirement | Acceptance command | Verified where |
|---|---|---|---|
| K1 | No V4.1 role resolves to a plain-torch implementation on SM90 | `python -m superinfer.kernels.probe --platform sm90 --require-role-table` prints 0 roles with `torch_*` | this machine |
| K2 | The attention role has a real SM90 path with a named kernel | resolver test names the chosen kernel for SM90 with the capability set; no `torch_sparse_attention` unless the capability is absent | this machine |
| K3 | Every role has a numerical test against a reference with a stated tolerance | `pytest -q tests/server/kernels/numerics` runs on any CUDA device, skips cleanly with none, and prints the tolerance per role | this machine (SM89) |
| K4 | Per-role ranking exists, with delta class and evidence per role | `docs/kernels-ranking.md` has one row per role; a test asserts the row count equals the role count | this machine |
| K5 | Shape-aware selection works where a role has several viable options | a test per `when:` condition, plus a drift test that fails when a condition key has no producer | this machine |
| K6 | The experiment harness produces the four metrics automatically | `lab/run.py --dry-run` writes a summary with TTFT, p50, p95, tok/s, resolved kernel per role | this machine |
| K7 | On the rented node, one command confirms every V4.1 role is `ok` with the resolved name | `python -m superinfer.kernels.probe --json > probe.json` and no row reads `not_built` or `unsupported_arch` | H200, 2 minutes |

## What stays blocked

Renting 8×H200 stays blocked until K1–K6 are green here. K7 is the first two minutes on the node and
its failure aborts the session before any measurement.

## Why this ordering

A kernel that resolves to torch will run, and will be slow in a way nobody can see: the harness would
record the fallback's latency as if it were the engine's. That is how a "successful" GPU hour teaches
nothing. The gate exists to make the fallback visible before the meter starts.

## Status

Updated by the workstream that owns `docs/brief-attn.md`, `docs/brief-einsum.md`,
`docs/brief-ktest.md`, `docs/brief-rank.md`, `docs/brief-harness.md`. Each row flips only on a pasted
command result, and the flip is recorded in `docs/reports/kernel-gate.md`.
