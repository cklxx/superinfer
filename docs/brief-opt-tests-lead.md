# Lead brief — o55 dispatches Codex workers for operator tests, with guaranteed uniqueness

Repo `~/projects/superinfer`, `main`. You are the dispatch lead. Owner's instruction:

「算子部分可以并行增加串行测试？先增加好？可以开多个 CodeX 保证测试的唯一就行，让主控 o55 多指派些
CodeX，并且看下当前机器负载。」

Read: add the missing operator tests now, in parallel, many Codex workers, and the tests must be
**unique** — no duplicate test names, no two workers covering the same role, no worker editing another's
file.

## Machine headroom (measured just now, do not exceed it)

- 16 cores, load average 0.94, 23 GB RAM available, one idle RTX 4070 Ti SUPER (SM89, 16 GB).
- **Disk is the constraint: 26 GB free, 95% used.** Therefore: every worker uses the shared venv at
  `/home/ckl/projects/superinfer/.venv`. No worker may create a venv. No checkpoint downloads.
- Safe concurrency: **6 workers** at once, each in its own worktree.

## The uniqueness mechanism — build it before you dispatch

1. `docs/kernel-test-map.md`: one row per role in `deepinfer/kernels.toml` (all 74 role rows), columns:
   role, family, test file path, test function name, owning worker id. One role → exactly one test.
2. `scripts/check_test_uniqueness.py`: fails when (a) two test files define the same test function name,
   (b) a role in the table has no test, (c) a test covers a role that is not in its owner's bucket, (d)
   a test file exists that the map does not list. Wire it into `scripts/gate.sh`.
3. Only then dispatch. Each worker's brief carries its bucket, its exact file paths, and the sentence:
   "you may create or edit only the files listed here; a test outside your paths is a defect you
   report, not a file you edit."

## Buckets to dispatch (6 workers, disjoint paths)

| Worker | Roles | Test paths |
|---|---|---|
| OPT-A | attention: flash_mla sparse prefill/decode, flashinfer MLA SM90, the torch reference | `tests/server/kernels/numerics/test_attn_*.py` |
| OPT-B | moe + gate: mega_moe, grouped FP8/BF16 gemm, topk gate, DeepEP dispatch/combine | `tests/server/kernels/numerics/test_moe_*.py` |
| OPT-C | indexer: candidate, decode, sparse logits, topk remap, kpool compress | `tests/server/kernels/numerics/test_index_*.py` |
| OPT-D | small ops: rmsnorm, rope, fp8 quant, kv insert, situ_and_mul, causal_conv1d | `tests/server/kernels/numerics/test_small_*.py` |
| OPT-E | cache and glue: paged KV write/read, mhc, engram, absorb_einsum, sampling/argmax | `tests/server/kernels/numerics/test_cache_*.py` |
| OPT-F | harness and registry: the uniqueness checker, the numerics report script, the map itself | `scripts/`, `docs/kernel-test-map.md`, `tests/server/kernels/test_registry.py` |

## Test rules (state them in every brief)

- Numerics only: each test compares the engine's selected kernel against a float32 torch reference on
  small deterministic inputs, asserts a tolerance declared in a fixture with a one-line justification,
  and prints the observed error.
- No CUDA on the runner: mark `@pytest.mark.numerics` and skip cleanly when no device, so the suite runs
  on a laptop and the same tests run on H200.
- A test must fail on the old code where the code it covers changed; if it cannot, say why.
- No network, no downloads, no venv, no `vendor/` edits.

## Integration

Merge in bucket order, gate after each merge, and re-run `scripts/check_test_uniqueness.py` on the
merged tree. Report the counts: roles covered / 74, tests added, duplicates refused, and the final gate
line.

## Report

`docs/reports/opt-tests.md`: the map's counts, the six worker results with commit hashes, the uniqueness
checker's output, the gate line after each merge, and every role that has no test with the reason.
