# Boot gate, second half — kernel readiness

Owner's ruling: **kernel 弄好才能开机.** The first gate (`docs/readiness-to-boot.md`) proved the
service, the contract and the config path. It did not prove the kernels. This file adds the missing
half and overrides the VERDICT until every row here is green.

## The seven rows

| # | Requirement | Acceptance command | Verified where |
|---|---|---|---|
| K1 | For every family and role, declaring the capabilities its top non-torch option requires makes the resolver pick a non-torch option; with those capabilities absent the torch fallback is reported as the last resort | `pytest -q tests/server/kernels/test_k1_capabilities.py` loops every platform × family × role × call-fact combination of `deepinfer/kernels.toml` (83, one per probe role row): with the `requires` of the top non-torch option declared it selects that option; without, a `torch_*` pick is the last option, `KernelSet.reason` names the dropped option and missing capability, and the probe row reads `last_resort_torch: true` | this machine |
| K2 | The attention role has a real SM90 path with a named kernel | resolver test names the chosen kernel for SM90 with the capability set; no `torch_sparse_attention` unless the capability is absent | this machine |
| K3 | Every role has a numerical test against a reference with a stated tolerance | `pytest -q tests/server/kernels/numerics` runs on any CUDA device, skips cleanly with none, and prints the tolerance per role | this machine (SM89) |
| K4 | Per-role ranking exists, with delta class and evidence per role | `docs/kernels-ranking.md` has one row per role; a test asserts the row count equals the role count | this machine |
| K5 | Shape-aware selection works where a role has several viable options | a test per `when:` condition, plus a drift test that fails when a condition key has no producer | this machine |
| K6 | The experiment harness produces the four metrics automatically | `lab/run.py --dry-run` writes a summary with TTFT, p50, p95, tok/s, resolved kernel per role | this machine |
| K7 | On the rented node, one command confirms every V4.1 role is `ok` with the resolved name | `python -m superinfer.kernels.probe --json > probe.json` and no row reads `not_built` or `unsupported_arch`; `python -m superinfer.kernels.probe --platform sm90 --require-role-table` ends `0 torch fallbacks: none` | H200, 2 minutes |

## What stays blocked

Renting 8×H200 stays blocked until K1–K6 are green here. K7 is the first two minutes on the node and
its failure aborts the session before any measurement.

K1 was first worded "no role resolves to plain torch on SM90". On a machine without FlashInfer that is
false by design: `flashinfer_mla_sparse_sm90` (`deepinfer/kernels.toml:69-73`) requires the build capability
`flashinfer_mla_sparse`, which `deepinfer/platform.py:239` detects only when `flashinfer.mla` imports, so the
resolver correctly falls to `torch_sparse_attention`. K1 now proves the table and resolver here; that the
capability is actually present on the node is K7's job (`probe --platform sm90 --require-role-table` on the
H200 must print `0 torch fallbacks`).

## Why this ordering

A kernel that resolves to torch will run, and will be slow in a way nobody can see: the harness would
record the fallback's latency as if it were the engine's. That is how a "successful" GPU hour teaches
nothing. The gate exists to make the fallback visible before the meter starts.

## Status

Updated by the workstream that owns `docs/brief-attn.md`, `docs/brief-einsum.md`,
`docs/brief-ktest.md`, `docs/brief-rank.md`, `docs/brief-harness.md`. Each row flips only on a pasted
command result, and the flip is recorded in `docs/reports/kernel-gate.md`.
