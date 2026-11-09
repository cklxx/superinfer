# Task-set data specification

This document defines the on-disk task format, how datasets are licensed and
pinned, and why each set is sized the way it is. The runner in `run_suite.py`
is the source of truth for scoring; this spec says what it is allowed to see.

The suite is **AA-shaped, not AA**. It has roughly the same category balance as
the Artificial Analysis Intelligence Index (four categories at 25% each) and is
used as a **paired regression guard for the serving stack** — for example,
"does speculative decoding change answers?" — not as a leaderboard. Absolute
accuracy is reported, but the decisions come from comparing two configurations
on the same tasks.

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
| `reference` | string / number / list | yes | Expected answer or accepted answers. For `numeric`, a decimal string. |
| `check` | string | yes | `numeric`, `any-of`, `pytest`, or `state`. |
| `max_tokens` | int | yes | Generation budget for this task. |
| `files` | object | no | Code tasks only: `{relpath: file_content}` written before the model runs. `reference` is then the test relpath. |

The runner currently reads `task["prompt"]` and `task["reference"]` directly;
the `fields` mapping in `suite.json` is descriptive. New datasets must use the
canonical names above.

### Numeric references

`score_numeric` takes the **last** number in the model output and compares it
with the reference after rounding both to the number of decimal places written
in the reference. Therefore:

* A numeric reference must match `^-?\d+(\.\d+)?$` after normalization and must
  survive `float()`.
* References are strings in the JSONL, so trailing zeros are meaningful: a
  reference of `0.01000` checks to five decimal places, `0.01` to two.
* Prompts must ask for a plain decimal answer on a final line, with no units
  and no scientific notation. Units after the number are tolerated by the
  scorer, but should not be requested.
* The builder asserts `score_numeric(reference, reference) is True` for every
  emitted task, so a reference the runner cannot score never ships.

Science answers are computed values and are rounded to **four significant
figures** before shipping. This keeps the decimal-place check meaningful across
magnitudes and gives roughly a `1e-4` relative tolerance. Math competition
answers are exact integers and are not rounded.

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
* Each build records source revision, file sha256, license, and citation in
  `data/manifest.json`; `DATASETS.md` carries the citations.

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
* Sampling is deterministic: candidates are ranked by
  `sha256(source_revision + problem text)` and selected by quota. Rebuilding
  from the same sources must produce byte-identical JSONL.
* `data/manifest.json` pins the sha256 and task count of each output JSONL, and
  the sha256 of every source file. Reviewers can diff the manifest to see data
  drift.
* `tools/benchsuite/test_build_numeric.py` re-validates the shipped files and
  every reference against the real `score_numeric`.

## Current numeric sets

Built by `build/build_numeric.py` (CPU-only, no GPU). Run:

```bash
HF_ENDPOINT=https://huggingface.co .venv/bin/python tools/benchsuite/build/build_numeric.py
.venv/bin/python -m pytest tools/benchsuite/test_build_numeric.py -q
```

| set | source | license | revision | candidates | shipped | why |
| --- | --- | --- | --- | --- | --- | --- |
| `math.jsonl` | [`project-numina/aimo-validation-amc`](https://huggingface.co/datasets/project-numina/aimo-validation-amc) | Apache-2.0 | `69d78a4a2c84…` | 83 | 48 | 2022 AMC problems with exact numeric answers; competition data is less mirrored than GSM8K. |
| `math.jsonl` | [`project-numina/aimo-validation-aime`](https://huggingface.co/datasets/project-numina/aimo-validation-aime) | Apache-2.0 | `13f9e12f613e…` | 90 | 52 | 2022 AIME problems, integer answers; recent enough to avoid classic MATH/GSM8K contamination. |
| `science.jsonl` | [`xw27/scibench`](https://huggingface.co/datasets/xw27/scibench) | MIT | `93931252bc1b…` | 580 | 100 | College textbook problems across ten subjects with computed numeric answers; 2023 release, not a standard leaderboard set. |

Selection is stratified: math uses a proportional AMC/AIME split; science uses
a proportional subject split (atkins, calculus, chemmc, class, diff, fund,
matter, quan, stat, thermo), so every subject appears.

Citations: AIMO validation sets derive from AoPS competition problems
(Apache-2.0, project-numina). SciBench: Wang et al., *SciBench: Evaluating
College-Level Scientific Problem-Solving Abilities of Large Language Models*,
ICML 2024; data MIT-licensed by the upstream authors.
