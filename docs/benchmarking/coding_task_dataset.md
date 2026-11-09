# Coding Task Dataset for the Task Suite

`tools/benchsuite/data/code-edit.jsonl` supplies function-level Python coding
problems and hidden pytest checks for the `code-edit` workload. It is a
**deterministic MBPP+ slice**, not a random sample or a repository-edit benchmark.
The JSONL is committed, so running its checks needs neither network access nor a
GPU. The task runner and dataset builder are separate programs.

## Install and rebuild

From the repository root, using a Python 3.12 virtual environment:

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -r tools/benchsuite/requirements-code.txt
.venv/bin/python -I tools/benchsuite/build/build_code.py
```

The builder downloads the revision-pinned test source, contract source, and
license, verifies their SHA-256 digests, and considers the first **80 task IDs
sorted numerically**. A full semantic audit retains **69 tasks** and excludes
**11** with unspecified behavior or incorrect oracles; see the
[per-task audit](../../tools/benchsuite/data/code-edit-audit.md). All 8,711
serialized cases satisfy the explicit upstream preconditions, but those
preconditions do not establish correct output semantics by themselves.

Every candidate's hidden inputs are checked against its upstream contract, and
its canonical solution must pass the unchanged expanded oracle (pytest exit
code 0). Retained tasks must reject three bad answers with exit code 1: the
correct signature returning `None`, a wrong function name, and syntactically
invalid Python. Candidates failing any condition are dropped without
replacement. The output must contain 40–100 validated tasks or the build fails.

The builder writes `code-edit.jsonl`, `code-edit.manifest.json`,
`LICENSE-code-edit`, and `NOTICE-code-edit` under `tools/benchsuite/data/`.
The manifest records source and dataset hashes, retained/dropped counts, and the
reason for each dropped task. Canonical solutions are not included in task rows.

Optional arguments:

- `--source-file PATH`: use an already downloaded `MbppPlus-OriginFmt.jsonl.gz`.
- `--contract-file PATH`: use the same revision's `MbppPlus.jsonl.gz` preconditions.
- `--license-file PATH`: use the upstream `LICENSE` without downloading it.
- `--output PATH`: write the JSONL and its companion files to another directory.

Offline inputs must match the same pinned digests. They do not select a different
source or bypass validation. Downloaded inputs are data: run the builder from
the repository, not from a downloaded source directory.

## Task contract and dependencies

Coding rows omit `max_tokens` and inherit the workload's generation budget
(32768 in the shipped suite). No row imposes a lower coding-specific cap.

Each task includes its exact function signature, upstream input preconditions,
two original example assertions, and an instruction to return only Python code.
Appending the declared preconditions is an explicit change from stock MBPP
prompts. Oracle quirks are not turned into new requirements to justify keeping
a task. The runner writes
that answer to `solution.py` and the task's `files` to its temporary workspace,
then runs pytest on `reference="test_solution.py"`. The hidden test imports the
public function with `from solution import ...` **inside the test body**. Missing
functions and syntax errors in a model answer therefore fail the test instead of
causing a collection error that would exclude the answer from accuracy.

All tasks declare `requires=["pytest>=8,<10", "numpy==2.2.6"]`. Install these
requirements **on the client running pytest**, not just on the model server.
NumPy is used by every upstream test's numerical-comparison boilerplate;
retaining it preserves the original floating-point tolerances and expected
values. The generated test function otherwise preserves the upstream assertions.
The row's `license_file` and `license_notice` paths are relative to
`tools/benchsuite/`, not files that must be written into the task workspace.

The validation subprocess has a 45-second process deadline and a 30-second
per-test-function deadline for the entire input loop. Its generated `conftest.py` rejects Python-audited network
operations, subprocess launches, and writes outside the task workspace before
importing `solution.py`. These guards are **not an OS security sandbox**: execute
untrusted model output in an appropriately isolated client/container. The
per-test deadline uses POSIX signals, so these checks target Linux and macOS.

CPU-only regression checks:

```bash
.venv/bin/python -I -m pytest tools/benchsuite/test_build_code.py -q
```

## Provenance and limitations

The source is [EvalPlus MBPP+](https://github.com/evalplus/mbppplus_release),
`MbppPlus-OriginFmt.jsonl.gz`, revision
`dadf43da556a00f7bacd71cb154f2932757d9144`. Its Apache-2.0 license permits
redistribution. The full upstream license and MBPP/EvalPlus attribution are
shipped beside the JSONL; every task carries its source URL, source revision,
license identifier, and notice paths.

MBPP originates in *Program Synthesis with Large Language Models*
([Austin et al., 2021](https://arxiv.org/abs/2108.07732)); expanded tests come
from EvalPlus ([Liu et al., 2023](https://arxiv.org/abs/2305.01210)).
These public problems are old and may occur in model training data. The sorted
slice also includes MBPP's original few-shot-prompting examples. A high score is
therefore **not evidence of contamination-free generalization**. Expanded tests
reduce weak-oracle false positives but do not remove contamination or guarantee
complete correctness. Rejecting an always-`None` answer is a minimum check, not
an adversarial mutation-coverage claim.
