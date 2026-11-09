# Task-set data specification

This document defines the on-disk task format, how datasets are licensed and
pinned, and why each set is sized the way it is. The runner in `run_suite.py`
is the source of truth for scoring; this spec says what it is allowed to see.

The suite is **AA-shaped, not AA**. Its workloads proxy coding, science,
knowledge, and agentic categories from the Artificial Analysis Intelligence
Index v5, but they are not equally weighted, and knowledge remains NOT-RUN until
repo-qa data is supplied. It is a **paired regression guard for the serving
stack** — for example, "does speculative decoding change answers?" — not a
leaderboard or an AA index score. Absolute accuracy is reported per workload;
decisions come from comparing two configurations on the same tasks.

For running the combined suite, see the rendered
[Task Suite guide](../../docs/benchmarking/task_suite.md). The
[Coding Task Dataset guide](../../docs/benchmarking/coding_task_dataset.md)
describes MBPP+ validation and client dependencies. Recorded speed traces are a
separate, non-accuracy workload: see their
[provenance report](data/agentic-traces.md) and
[replay guide](data/agentic-traces-replay.md).

## Line format

Datasets are JSONL: one task per line, UTF-8, no blank lines required.

| field | type | required | meaning |
| --- | --- | --- | --- |
| `id` | string | yes | Unique within the set. Stable across rebuilds. |
| `category` | string | yes | `math`, `science`, `coding`, `repo-qa`, `tool-use`, … |
| `source` | string | yes | HF repo id, upstream dataset name, or `private` for locally fetched data. |
| `license` | string | yes | SPDX id of the source, or `unknown`. |
| `source_revision` | string | yes | Immutable source revision (HF commit sha, dataset version tag, or git sha). |
| `prompt` | string | one of `prompt`/`messages` | Single-turn user prompt. |
| `messages` | array | one of `prompt`/`messages` | Multi-turn `[{role, content}]` prefix. |
| `reference` | string / number / list | scorer-specific | Expected answer or accepted answers. For numeric checks, a decimal string. Tool-use rows use `expected_state` instead. |
| `check` | string | single-turn rows | `numeric`, `any-of`, or `pytest`. Tool-use uses its workload scorer and `expected_state`. |
| `max_tokens` | int | no | Per-task generation cap. Omit to inherit the workload default; set only when a task genuinely needs a lower cap. |
| `rel_tol` | float | no | Relative tolerance for `numeric` checks. When present, overrides the decimal-place comparison. |
| `files` | object | no | Code tasks only: `{relpath: file_content}` written before the model runs. `reference` is then the test relpath. |

The runner reads canonical row keys directly; the `fields` mapping in
`suite.json` is descriptive and maps to actual keys rather than literal check
values. Workload `category` identifies the AA v5 proxy; row `category` identifies
the source task family (for example math rows belong to the science proxy).

### Numeric references

`score_numeric` takes the **last** number on the final `ANSWER:` line (or the
last number in the response when no such line is present). By default it
compares that number with the reference after rounding both to the number of
decimal places written in the reference. Therefore:

* A numeric reference must match `^-?\d+(\.\d+)?$` after normalization and must
  survive `float()`.
* References are strings in the JSONL, so trailing zeros are meaningful: a
  reference of `0.01000` checks to five decimal places, `0.01` to two.
* Prompts ask for `ANSWER: <number>` on a final line. Units after the number
  are tolerated by the scorer but are not requested. Scientific notation is
  allowed (the runner accepts forms such as `1.27 × 10^6`).
* The builder asserts `score_numeric(reference, reference) is True` for every
  emitted task, so a reference the runner cannot score never ships.

If a task carries `rel_tol`, the runner compares with
`abs(got - reference) <= rel_tol * abs(reference)` instead. Science rows use
`rel_tol = 0.05`, the same value as SciBench's own grader
(`math.isclose(..., rel_tol=0.05)` in its `eval/eval_zero.py`), so our
pass/fail agrees with upstream. Reference strings keep the source precision;
they are not rounded. A relative tolerance has no scale at zero, so zero-answer
tasks are dropped, and the builder rejects a zero reference on any `rel_tol`
row. Math answers are exact integers and do not carry `rel_tol`.

### Science units

SciBench's `unit` field carries a power of ten as well as the physical unit,
while `answer_number` is the mantissa. The shipped reference is the **full
value** (mantissa × 10^k) and the prompt asks for the **base unit only**. For a
source unit of `10^13 C` and mantissa `-1.32`:

> Give the answer in units of C.

with reference `-13200000000000`. A dimensionless scaled unit such as `10^3`
becomes "Give the answer as a number." Rows keep `source_unit` (`10^13 C`),
`scale_exponent` (13) and `source_reference` (`-1.32`) for provenance.

This avoids the inverse trap where an obedient model writes `1.27 × 10^6` or
`1270000` against a mantissa reference and fails. With `rel_tol = 0.05`, all of
`1270000`, `1.27 × 10^6` and `1.27e6` pass. Every non-empty base unit is
rendered into the prompt, including the ones that are only implicit in the
problem text (atm, kg, kJ, Pa, μm, kJ/mol, …). The builder rejects a prompt that
omits the base unit or still asks for the scaled `source_unit`. For tasks
without a unit (mostly dimensionless statistics problems) the prompt says
"Give the answer as a number."

### Content validation and corrections

The builder rejects a science or math prompt that references a figure, table,
or previous problem/example, asks more than one question (ignoring a trailing
"What is m+n?" formatting question), or is in the manual drop list below.
Allowing the m+n formatting question keeps the four answerable AMC problems
that use it. It also cross-checks each SciBench `answer_number` against
`answer_latex` when the latter parses to a number, and rejects prompts whose
word-set Jaccard similarity with an already selected prompt in the same
subject exceeds 0.8.

Manual corrections shipped in the data (values below are SciBench mantissas;
the shipped reference is the full value after any scale):

| problem | correction |
| --- | --- |
| `stat 5.3-3` | reference `1.44` → `0.288` (upstream latex `36/125`) |
| `fund 4.06` | unit `m/s²` → `g`; reference `83.81` → `8.55` |
| `thermo 18.14` | reference `1.43×10^24` → `7410` disintegrations/min (recomputed) |
| `atkins e2.12(a)(b)` | reference `22` → `30` (constant-pressure Cp; the mangled Cv sibling is dropped) |
| `chemmc 1-37` | mantissa kept at `4.59` (full `4.59×10^17`); upstream latex `1.69` is incomplete |
| `chemmc 1-51` | prompt states the textbook convention `ΔE Δt ≈ h` |
| `amc 2023 12B/2` | LaTeX `$$43$` → `$43$` |
| `amc 2022 12B/22` | typo `thethe` → `the` |

Dropped as unanswerable or ambiguous: `atkins p1.31` (two questions),
`atkins e2.12(a)(a)` (mangled Cv sibling), `atkins p2.45(b)` (needs the
sibling's data), `class 2.18 B.` (previous problem), `class 2.54 B.`
(near-duplicate part B of the selected terminal-velocity problem), `chemmc 1-13` (truncated),
`chemmc 1-28` (two answers, one reference), `fund 21.67` (figure),
`matter 2.7(a)` (relativistic ambiguity), `matter 56.1` (missing data table),
`quan 15.57` (requires a quantum-chemistry calculation), `stat 5.6-9`
(references an example and is garbled), and `amc 2022 12B/13` (diagram).

Per-task `max_tokens` is optional and omitted from the numeric sets: they inherit
the workload default (32768), so reasoning models are not cut off on AIME.
Coding rows explicitly use 2048; see the coding guide linked above.

## Licence policy

Only data that the source license permits us to redistribute is committed
into this repository.

* **Committed** (`data/*.jsonl`): MIT, Apache-2.0, BSD, CC0, CC-BY. The license
  is recorded on every line and the source is listed in `data/manifest.json`.
* **Not committed**: gated, `unknown`-license, research-only, or otherwise
  non-redistributable sources are fetched **at run time** by a fetch script
  into `tools/benchsuite/data/private/`, which is gitignored. Only the fetch
  script, its expected sha256, and a provenance note are committed.
  GPQA is the canonical example: it is gated on Hugging Face and its terms do
  not allow redistribution of the question text.
* Never copy prompts or answers out of a private service's evaluation set.
  Never use a source whose terms prohibit benchmark use.
* If a source license is unclear, treat it as non-redistributable. Ask the
  upstream authors rather than guessing.
* Every dataset records source revisions and applicable file hashes in its
  manifest. Numeric datasets use `data/manifest.json`; coding, tool-use, and
  traces use their own `<dataset>.manifest.json` companion files.

## Contamination policy

Absolute scores are secondary for a paired guard, but contaminated tasks are
still poor regression probes because they can be memorized and then stop
responding to serving changes.

* Prefer problems published after common pretraining cutoffs. Prefer
  competition and textbook problems over widely mirrored eval sets.
* Do **not** ship GSM8K or MATH-500 in the regression sets: both are ubiquitous
  in pretraining corpora. They may be run as a separate sanity check, clearly
  labelled contaminated.
* Do not put source URLs in prompts; answers must not appear in the prompt,
  the files, or `reference`-adjacent metadata.
* Record the source publication year in the manifest. There is no formal
  contamination proof for open data; treat every open set as potentially seen.
* Adding a source requires a short note in the PR: what it is, when it was
  published, and what overlap with common training corpora is known.

## Sizing: why ~100 tasks per set

The primary comparison is **paired**: baseline and candidate answer the same
tasks, and the outcome per task is binary (pass/fail). The right test is
McNemar's test on the discordant pairs, not a comparison of two independent
proportions.

* At `n = 100`, the 95% confidence interval on a single task's pass rate is at
  most `±1.96 * sqrt(0.25/100) = ±9.8` percentage points. That is too wide for
  a leaderboard claim, which is not what this is for.
* The paired test only uses tasks where the two configurations disagree. With
  100 tasks, an all-one-way split of **6 vs 0** discordant tasks gives an exact
  two-sided McNemar p-value of `0.031` (5 vs 0 gives `0.0625`). So a systematic
  six-task swing across the set is detectable at `p < 0.05`; a five-task swing
  is not.
* If flips are uneven but not unanimous — e.g. 9 vs 1 — the exact two-sided
  p-value is `0.021`. Splits near 8 vs 2 (`p ≈ 0.11`) need more tasks or more
  repeats.
* With `repeats = 3` in `suite.json`, define the per-task outcome as the
  majority (or all-repeat) result before applying McNemar, so sampling noise
  from a single generation does not create false discordance.

Three points per task, 100 tasks, four workloads is a few GPU-hours at chat
lengths. That is the budget: enough power for a serving regression, small
enough to run on every candidate build. Multi-step tool-use stays smaller
because each task costs several requests.

## Sha pinning and determinism

* Every task carries `source_revision`, the immutable upstream revision.
* The builder hardcodes the sha256 of every source file it downloads. A cache
  hit is verified; a hash mismatch aborts the build.
* Numeric sampling is deterministic: candidates are ranked by
  `sha256(source_revision + problem text)` and selected by quota. Coding uses
  the first 80 numerically sorted MBPP+ task IDs, synthetic tool-use is generated
  deterministically, and speed traces use a frozen selection. Rebuilding from
  the same sources must produce byte-identical JSONL.
* Companion manifests pin output SHA256 and counts; numeric data uses
  `data/manifest.json`. Reviewers can diff the manifests to see data drift.
* `tools/benchsuite/test_build_numeric.py` re-validates the shipped files and
  every reference against the real `score_numeric`.

## Current numeric sets

Built by `build/build_numeric.py` (CPU-only, no GPU). Run:

```bash
HF_ENDPOINT=https://huggingface.co .venv/bin/python tools/benchsuite/build/build_numeric.py
.venv/bin/python tools/benchsuite/build/build_numeric.py --check-only
.venv/bin/python -m pytest tools/benchsuite/test_build_numeric.py -q
```

The builder honors `HF_ENDPOINT` (default `https://huggingface.co`). In
restricted networks use `HF_ENDPOINT=https://hf-mirror.com`; content is pinned
by source sha256, so the mirror does not change the output.

| set | source | license | revision | candidates | shipped | why |
| --- | --- | --- | --- | --- | --- | --- |
| `math.jsonl` | [`project-numina/aimo-validation-amc`](https://huggingface.co/datasets/project-numina/aimo-validation-amc) | Apache-2.0 | `69d78a4a2c84…` | 81 | 48 | AMC 2022-2023 (selected 26 from 2022, 22 from 2023), exact integer answers; figure/table problems are filtered out. |
| `math.jsonl` | [`project-numina/aimo-validation-aime`](https://huggingface.co/datasets/project-numina/aimo-validation-aime) | Apache-2.0 | `13f9e12f613e…` | 89 | 52 | AIME 2022-2024 (selected 18 from 2022, 20 from 2023, 14 from 2024), integer answers. |
| `science.jsonl` | [`xw27/scibench`](https://huggingface.co/datasets/xw27/scibench) | MIT | `93931252bc1b…` | 529 | 100 | College textbook problems across ten subjects with computed numeric answers; drops, near-duplicates and one exact-zero answer are filtered out. 2023 release, not a standard leaderboard set. |

The 48/52 math split follows the filtered candidate pools (81 AMC / 89 AIME),
not the raw source counts. Selection is stratified: math uses a proportional
AMC/AIME split; science uses a proportional subject split, so every subject
appears. Shipped science counts are: atkins 15, calculus 8, chemmc 7, class 9,
diff 9, fund 13, matter 8, quan 6, stat 13, thermo 12.

Contamination: the math rows are well-known public competition problems from
2022-2024 and the science rows are textbook problems from a 2023 dataset. Treat
them as seen by models trained on public data. That is acceptable for a paired
serving-regression guard, but these sets must not be used for absolute accuracy
claims.

Citations: AIMO validation sets derive from AoPS competition problems
(Apache-2.0, project-numina). SciBench: Wang et al., *SciBench: Evaluating
College-Level Scientific Problem-Solving Abilities of Large Language Models*,
ICML 2024; data MIT-licensed by the upstream authors.
