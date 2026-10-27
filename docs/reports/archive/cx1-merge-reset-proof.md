# CX1: merge main and verify the greedy request reset on CPU

The merge retains one `target_plan`, one `dry_run(protocol, world=...)`, and one
`device_problem(bytes, cards=...)`. Smoke, base bench and DSpark use the shared
planning/rehearsal path. Existing fixture selection, caller-supplied alpha,
`bind_runtime` rank binding and full-output drift reporting are preserved.
The CPU runtime keeps both this branch's Engram operations and main's shared
`rank_tensor`/`LOAD_DTYPES` implementation. The default one-card fixture has no
Engram module; the refusal test supplies an explicit Engram config.

The original task and its three discriminators were read from
`/home/ckl/agents/q-cx1/done/12.md`. No GPU was rented or used for these checks.

## CPU requests: all three discriminators

Run from the merged working tree, before the merge commit:

```sh
export TMPDIR=/data/tmp
export PATH="$PWD/.venv/bin:$PATH"
export CUDA_VISIBLE_DEVICES=''
export SUPERINFER_RUN_GPU=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m superinfer.mpk.adapters.mirage.determinism --dry-run \
  --output /data/tmp/cx1-merge-determinism
```

Exit **0**. The actual CPU runtime executes the four-layer, eight-expert packed
tiny synthetic, with the same seeded 2048-token prompt and 256 greedy outputs.
The process1 worker runs A then B on the same runtime, closes/deletes/collects it,
rebuilds and reloads the runtime, and runs A again. A second worker process loads
the same checkpoint and runs A. All captures contain 256 IDs and finite original
logits. This is CPU evidence, not H200 kernel-determinism acceptance.

| Discriminator | Different IDs | First differing output position |
|---|---:|---|
| Same process, same runtime, A then B | 0/256 | none |
| Two separate processes, A vs A | 0/256 | none |
| Runtime destroyed/rebuilt between requests, A vs A | 0/256 | none |

There is no divergence at which to compute a logit margin.
The diagnostic's `commit` field is the pre-merge HEAD `9f94976`; it executed
with the merged working tree. [source.json](../artifacts/cx1-merge-reset/source.json)
records both merge parents and hashes of the executed sources.
[comparison.json](../artifacts/cx1-merge-reset/comparison.json) and
[requests.json](../artifacts/cx1-merge-reset/requests.json) retain the comparisons,
all four full ID arrays, paths to the original logits and their SHA256 hashes.
The raw logits remain under `/data/tmp/cx1-merge-determinism/`.

Consecutive request A output IDs (all 256, prompt excluded):

```text
[18111, 23479, 25435, 26952, 30709, 5427, 30343, 11831, 24093, 16933, 29286, 24696, 5536, 2801, 14737, 996, 20372, 10964, 17220, 11018, 8398, 9628, 10098, 11107, 16357, 19578, 9432, 31155, 22998, 1770, 22967, 12151, 4763, 17646, 1669, 27472, 15895, 13804, 27472, 28413, 3794, 8082, 22338, 4564, 19298, 4411, 12583, 17646, 13714, 18159, 7903, 20368, 26595, 28045, 32088, 17527, 31475, 21688, 24010, 25365, 11947, 15639, 6860, 31717, 32270, 24732, 32270, 24557, 28468, 27709, 10342, 11429, 31147, 13055, 26339, 11479, 12590, 9738, 12998, 25834, 21759, 19214, 4415, 22523, 32336, 9349, 13527, 17685, 18765, 12590, 442, 14667, 31850, 1912, 19189, 9660, 14857, 9218, 6347, 32756, 8998, 26094, 25151, 20593, 24808, 23979, 24808, 23979, 21454, 28151, 10258, 29212, 25012, 18043, 22041, 5603, 14434, 24209, 28415, 27068, 31777, 721, 4952, 13387, 7954, 96, 12886, 7001, 8248, 4423, 10572, 14992, 29850, 30959, 7290, 23922, 16372, 2328, 10096, 17564, 17821, 28800, 2262, 5292, 30506, 16791, 5740, 9560, 22571, 29050, 23304, 13969, 17407, 31803, 579, 21355, 20359, 31897, 8766, 7695, 6153, 14125, 16683, 12146, 8889, 32062, 28602, 2617, 19452, 14397, 18482, 8088, 27125, 29561, 24888, 29572, 31393, 26248, 16353, 11779, 1846, 8245, 24125, 24390, 8079, 4190, 11264, 11284, 12342, 29537, 5130, 24621, 17885, 2171, 17254, 1153, 16266, 5745, 17590, 24196, 28822, 24160, 25663, 24160, 11619, 22533, 15701, 29029, 24140, 7331, 21107, 11718, 28151, 11335, 32339, 4133, 15443, 10253, 20461, 3283, 19495, 10569, 21076, 1292, 3827, 31035, 15274, 12176, 12269, 24440, 22734, 4278, 9070, 1842, 10966, 32338, 19037, 17075, 19319, 17075, 21797, 18926, 27902, 8760, 5121, 18964, 5089, 14645, 8312, 27399, 21491, 25926, 19534, 9498, 5559, 2379]
```

Consecutive request B output IDs (all 256, prompt excluded):

```text
[18111, 23479, 25435, 26952, 30709, 5427, 30343, 11831, 24093, 16933, 29286, 24696, 5536, 2801, 14737, 996, 20372, 10964, 17220, 11018, 8398, 9628, 10098, 11107, 16357, 19578, 9432, 31155, 22998, 1770, 22967, 12151, 4763, 17646, 1669, 27472, 15895, 13804, 27472, 28413, 3794, 8082, 22338, 4564, 19298, 4411, 12583, 17646, 13714, 18159, 7903, 20368, 26595, 28045, 32088, 17527, 31475, 21688, 24010, 25365, 11947, 15639, 6860, 31717, 32270, 24732, 32270, 24557, 28468, 27709, 10342, 11429, 31147, 13055, 26339, 11479, 12590, 9738, 12998, 25834, 21759, 19214, 4415, 22523, 32336, 9349, 13527, 17685, 18765, 12590, 442, 14667, 31850, 1912, 19189, 9660, 14857, 9218, 6347, 32756, 8998, 26094, 25151, 20593, 24808, 23979, 24808, 23979, 21454, 28151, 10258, 29212, 25012, 18043, 22041, 5603, 14434, 24209, 28415, 27068, 31777, 721, 4952, 13387, 7954, 96, 12886, 7001, 8248, 4423, 10572, 14992, 29850, 30959, 7290, 23922, 16372, 2328, 10096, 17564, 17821, 28800, 2262, 5292, 30506, 16791, 5740, 9560, 22571, 29050, 23304, 13969, 17407, 31803, 579, 21355, 20359, 31897, 8766, 7695, 6153, 14125, 16683, 12146, 8889, 32062, 28602, 2617, 19452, 14397, 18482, 8088, 27125, 29561, 24888, 29572, 31393, 26248, 16353, 11779, 1846, 8245, 24125, 24390, 8079, 4190, 11264, 11284, 12342, 29537, 5130, 24621, 17885, 2171, 17254, 1153, 16266, 5745, 17590, 24196, 28822, 24160, 25663, 24160, 11619, 22533, 15701, 29029, 24140, 7331, 21107, 11718, 28151, 11335, 32339, 4133, 15443, 10253, 20461, 3283, 19495, 10569, 21076, 1292, 3827, 31035, 15274, 12176, 12269, 24440, 22734, 4278, 9070, 1842, 10966, 32338, 19037, 17075, 19319, 17075, 21797, 18926, 27902, 8760, 5121, 18964, 5089, 14645, 8312, 27399, 21491, 25926, 19534, 9498, 5559, 2379]
```

## Reset-removal negative control

`test_two_complete_greedy_serving_requests_reset_state_and_relaunch` drives
`_generate_cpu` through the actual `MirageRuntime.prefill/decode/free` and
`WiredKernel.generate` methods. CPU tensors and a stateful launch double replace
the unavailable device; the double reads its output from the request buffer,
poisoned before the first request and dirtied by each launch. The test requires
both full greedy outputs to equal `[7, 8, 9]`, two kernel launches, and released
serving slot/history state. It does not execute CUDA tasks.

The isolated branch `scratch/cx1-reset-removed`, commit
`29d2a7af2a333c13d2d82386c58b3e2a3e614b11`, starts at `9f94976`, adds the exact
new test, and deliberately removes only the request-buffer zeroing loop from
`WiredKernel.generate`. The reset production sources `wire.py` and `bind.py`
in the merged tree are byte-identical to that parent. The merge branch retains
the reset.

In `/data/tmp/cx1-reset-removed`, using the same exported CPU environment:

```sh
python -m pytest \
  tests/mpk/test_request_reset.py::test_two_complete_greedy_serving_requests_reset_state_and_relaunch -q
```

Before removal: **1 passed**, exit **0**.
After removal: **1 failed**, exit **1**, with:

```text
assert first == second == [7, 8, 9]
assert [24, 25, 26] == [17, 18, 19]
At index 0 diff: 24 != 17
```

The transcripts are [reset-enabled.txt](../artifacts/cx1-merge-reset/reset-enabled.txt)
and [reset-removed.txt](../artifacts/cx1-merge-reset/reset-removed.txt).
All four request-reset tests passed with the reset enabled in the merged tree.

## Merge validation

With the same exported environment as above:

```sh
TMPDIR=/data/tmp python -m pytest tests -q
```

Exit **0**: **389 passed, 103 skipped, 2 warnings in 760.92s (12m40s)**.
`python` is the repository's existing `.venv` interpreter. The complete output
is [pytest.txt](../artifacts/cx1-merge-reset/pytest.txt). The warnings concern a
Starlette deprecation and PyTorch's non-writable source-buffer handling.
`git diff --check` and `git diff --cached --check` passed. Ruff `E9,F,I,B`
passed on the five changed Python files with inherited `B023,B905` excluded.
An AST check confirms one definition of each shared entry point and no
`bench_plan`, `bench_cpu`, `dry_run_cut`, `release_cut` or
`eight_card_device_problem` remains.
The pre-existing TMA lifetime edits and untracked launch-memory report/tests
are preserved, excluded from this merge commit, and present during the suite.
