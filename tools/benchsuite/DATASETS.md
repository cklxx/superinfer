# Task-set data specification

This document defines the on-disk task format, how datasets are licensed and
pinned, and why each set is sized the way it is. The runner in `run_suite.py`
is the source of truth for scoring; this spec says what it is allowed to see.

The suite is **AA-shaped, not AA**. Its workloads proxy coding, science,
knowledge, and agentic categories from the Artificial Analysis Intelligence
Index v5, but they are not equally weighted. Knowledge uses three repo-QA
context buckets plus a paired closed-book control. It is a **paired regression
guard for the serving stack** — for example, "does speculative decoding change
answers?" — not a leaderboard or an AA index score. Absolute accuracy is
reported per workload; decisions come from comparing two configurations on the
same tasks.

For running the combined suite, see the rendered
[Task Suite guide](../../docs/benchmarking/task_suite.md). The
[Coding Task Dataset guide](../../docs/benchmarking/coding_task_dataset.md)
describes MBPP+ validation and client dependencies. Recorded speed traces are a
separate, non-accuracy workload: see their
[provenance report](data/agentic-traces.md) and
[replay guide](data/agentic-traces-replay.md). The fixed-length AA speed prompts
below are a third non-accuracy workload, built for `vllm bench serve`.

## AA Index v5.0.1 coverage

Snapshot 2026-11-09. Weights, task counts and output tokens per task are from
the AA methodology (see
[`docs/benchmarking/aa_methodology.md`](../../docs/benchmarking/aa_methodology.md));
the share and analogue columns are our ESTIMATE, not AA statements. The shares
are `w_i * output tokens per task_i / 138,962`; because AA derives Time per Task
as `sum_i w_i * tokens_i / speed`, the share is also each eval's share of AA's
time per task. This suite is not the Index and is not convertible to an Index
score.

| AA eval | Weight | Share of weighted output tokens | Our analogue | Access |
| --- | ---: | ---: | --- | --- |
| AA-Briefcase v1.1 | 15% | 21.8% | None: 500-turn sandbox knowledge work, office files, judged Elo | Private |
| AutomationBench-AA | 5% | 2.3% | Structural: `tool-use` function calling and final-state checks, but ≤18 turns and no guardrails | Private held-out split |
| GDP.pdf | 5% | 0.6% | Weak: repo-QA long text is not a PDF pipeline | Public source currently unavailable |
| FrontierCode 2.0 | 15% | 12.5% | Weak: `code-edit` is one function, not a repo agent loop | Private |
| Terminal-Bench 4.0 | 10% | 15.7% | None: terminal sandbox, ≤500 steps | Public, Apache-2.0 |
| Terminal-Bench-Science 0.1 | 15% | 34.7% | None: terminal sandbox, 1,000 steps | Public, Apache-2.0 |
| CritPt v2 (hard subset) | 10% | 8.6% | Weak: `math`/`science` are single-turn with no Python tool | Private hard subset |
| AA-Omniscience v1.1 | 15% | 0.16% | Structural for the 10% accuracy term: `repo-qa-closed`; no abstention/hallucination term | Private; 300-question public subset |
| HLE-Diamond | 10% | 3.7% | Structural: `math`/`science` single-turn reasoning, much easier | Public, MIT, gated |

Represented weight (ESTIMATE; "analogue" means the same structure class at any
difficulty):

| Class | Index weight | Share of weighted output tokens |
| --- | ---: | ---: |
| Structural analogue (easier) | 25% | 6.1% |
| Weak analogue (different structure) | 30% | 21.7% |
| No analogue | 45% | 72.2% |

The uncovered 45% is long-horizon agentic loops with real tool execution
(Briefcase, Terminal-Bench 4.0, Terminal-Bench-Science), plus the
hallucination/abstention term of Omniscience. Capabilities with no test here:
terminal and Docker sandboxes, context summarization, PDF/office inputs, images,
LLM-judge and rubric scoring, multi-repeat pass@1, and prompt-cache correctness
over long multi-turn contexts.

AA states that **60%** of the Index is private: "60% of the Index is now based
on evaluations with private test sets or held-out answers." No public dataset
closes Briefcase (15%), AutomationBench (5%), FrontierCode (15%), CritPt v2 hard
(10%) or the Omniscience private split. AA also warns that several adjacent
scores are **"not directly comparable"**: Omniscience v1.1 vs v1, HLE vs
HLE-Diamond, and GDP.pdf vs Surge. Do not compare one of our proxy workloads to
an AA per-eval score.

The token ratio `r` is "single-turn-dominated, applied to a 72%-agentic token
profile; transfer unverified". Report the per-arm cap-hit rate next to it; a
capped task is excluded from the paired ratio, and cap hits above 10% in either
arm make the comparison `NOT-COMPARABLE(token-ratio)`.

### Candidate additions after the paid session

These are follow-ups, not part of the current budget.

- **AA-Omniscience-Public v1.1**: Apache-2.0, revision `1f9cbcec`, 300
  questions, not gated. Needs a four-way grader and full answer persistence
  (the runner currently keeps only 200 characters of failing answers).
- **HLE-Diamond text-only**: MIT, revision `04eeb7ef`, gated. 728 of 1,000 rows
  are text-only (272 are images). Fetch at run time into `data/private/`,
  pin by SHA256, and do not commit. Multiple-choice rows can use the existing
  scorer; exact-match rows need an equality-checker judge.
- **Terminal-Bench 4.0**: Apache-2.0, pin 4.0.0 to match AA's 66 tasks. Needs
  Harbor plus a sandbox provider; use it for `r` and format/failure coverage,
  not paired accuracy power.
- **GDP.pdf: blocked.** AA cites `surgeai/GDP.pdf`; the official repository was
  not found on 2026-11-09, and the official license is UNKNOWN. Third-party
  re-uploads are not used.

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
| `files` | object | no | Code tasks only: hidden `{relpath: file_content}` written into the grading workspace after the model answers. `reference` is then the test relpath. |

The runner reads canonical row keys directly; the `fields` mapping in
`suite.json` is descriptive and maps to actual keys rather than literal check
values. Workload `category` identifies the AA v5 proxy; row `category` identifies
the source task family (for example math rows belong to the science proxy).

Datasets may add specific fields, documented with the dataset. The long-context
repo-qa rows add `bucket`, `depth`, `tokens`, `kind`, `entity`, `param`,
`needle_file`, `distractor_file`, `distractor_excerpt`, and `wrong_answer` for
provenance and validation; the runner ignores them.

### Numeric references

`score_numeric` takes the **last** number on the final `ANSWER:` line (or the
last number in the response when no such line is present). By default it
compares that number with the reference after rounding both to the number of
decimal places written in the reference. Therefore:

- A numeric reference must match `^-?\d+(\.\d+)?$` after normalization and must
  survive `float()`.
- References are strings in the JSONL, so trailing zeros are meaningful: a
  reference of `0.01000` checks to five decimal places, `0.01` to two.
- Prompts ask for `ANSWER: <number>` on a final line. Units after the number
  are tolerated by the scorer but are not requested. Scientific notation is
  allowed (the runner accepts forms such as `1.27 × 10^6`).
- The builder asserts `score_numeric(reference, reference) is True` for every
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
| `atkins e3.18(a)` | reference `12` → `13.48` kJ: ΔG = VΔp = `(35/0.789) × 2999 × 101325 × 1e-6 / 1000` = `13.4798208175` kJ; original value and computation retained in `reference_note` |
| `chemmc 1-37` | mantissa kept at `4.59` (full `4.59×10^17`); upstream latex `1.69` is incomplete |
| `chemmc 1-51` | prompt states the textbook convention `ΔE Δt ≈ h`; reference `7` → `6.626` (×10^-22 J): upstream rounds to one significant figure, outside the 5% tolerance of the exact value |
| `class 9.22` | prompt asks for the larger of the two final speeds that satisfy the kinematics (the reference) |
| `fund 3.01` | unit `m` → `km` (the reference is 4.8 km) |
| `matter 78.6(a)` | prompt states the vessel is a sphere and `λ = kT/(σp)`, the convention of the reference |
| `amc 2023 12B/2` | LaTeX `$$43$` → `$43$` |
| `amc 2022 12B/22` | typo `thethe` → `the` |

Dropped as unanswerable or ambiguous: `atkins p1.31` (two questions),
`atkins e2.12(a)(a)` (mangled Cv sibling), `atkins p2.45(b)` (needs the
sibling's data), `class 2.18 B.` (previous problem), `class 2.54 B.`
(near-duplicate part B of the selected terminal-velocity problem), `chemmc 1-13` (truncated),
`chemmc 1-28` (two answers, one reference), `fund 21.67` (figure),
`matter 2.7(a)` (relativistic ambiguity), `matter 56.1` (missing data table),
`quan 15.57` (requires a quantum-chemistry calculation), `stat 5.6-9`
(references an example and is garbled), `class 4.14` (about 30 iterations of a
chaotic map at 7+ digits: not solvable without the Python tool this workload
lacks), `atkins p1.27(b)` (no temperature is given, and no plausible one yields
the 0.72 atm reference), `class 2.6 B.` (needs part A's 30 m), and
`amc 2022 12B/13` (diagram).

The DeepSeek V4.1 Flash API run of 2026-11-10 found the last five corrections,
the last three drops above, and two tool-use wordings: calendar prompts now name
the new event's id and title separately, and file-tree prompts state that
contents are compared exactly (no separator or trailing newline added).

Per-task `max_tokens` is optional and omitted from the numeric sets: they inherit
the workload default (32768), so reasoning models are not cut off on AIME.
Coding rows also omit `max_tokens` and inherit the workload budget (32768),
without a lower coding-specific cap. Their prompts add the pinned upstream input
preconditions to stock MBPP, and a whole-task semantic audit excludes oracle
quirks rather than rewriting them. See the coding guide linked above.

## Licence policy

Only data that the source license permits us to redistribute is committed
into this repository.

- **Committed** (`data/*.jsonl`): MIT, Apache-2.0, BSD, CC0, CC-BY. The license
  is recorded on every line and the source is listed in `data/manifest.json`.
- **Not committed**: gated, `unknown`-license, research-only, or otherwise
  non-redistributable sources are fetched **at run time** by a fetch script
  into `tools/benchsuite/data/private/`, which is gitignored. Only the fetch
  script, its expected sha256, and a provenance note are committed.
  GPQA is the canonical example: it is gated on Hugging Face and its terms do
  not allow redistribution of the question text.
- Never copy prompts or answers out of a private service's evaluation set.
  Never use a source whose terms prohibit benchmark use.
- If a source license is unclear, treat it as non-redistributable. Ask the
  upstream authors rather than guessing.
- Every dataset records source revisions and applicable file hashes in its
  manifest. Numeric datasets use `data/manifest.json`; coding, tool-use, and
  traces use their own `<dataset>.manifest.json` companion files.

## Contamination policy

Absolute scores are secondary for a paired guard, but contaminated tasks are
still poor regression probes because they can be memorized and then stop
responding to serving changes.

- Prefer problems published after common pretraining cutoffs. Prefer
  competition and textbook problems over widely mirrored eval sets.
- Do **not** ship GSM8K or MATH-500 in the regression sets: both are ubiquitous
  in pretraining corpora. They may be run as a separate sanity check, clearly
  labelled contaminated.
- Do not put source URLs in prompts; answers must not appear in the prompt,
  the files, or `reference`-adjacent metadata.
- Record the source publication year in the manifest. There is no formal
  contamination proof for open data; treat every open set as potentially seen.
- Adding a source requires a short note in the PR: what it is, when it was
  published, and what overlap with common training corpora is known.

## Sizing: why ~100 tasks per set

The primary comparison is **paired**: baseline and candidate answer the same
tasks, and the outcome per task is binary (pass/fail). The right test is
McNemar's test on the discordant pairs, not a comparison of two independent
proportions.

- At `n = 100`, the 95% confidence interval on a single task's pass rate is at
  most `±1.96 * sqrt(0.25/100) = ±9.8` percentage points. That is too wide for
  a leaderboard claim, which is not what this is for.
- The paired test only uses tasks where the two configurations disagree. With
  100 tasks, an all-one-way split of **6 vs 0** discordant tasks gives an exact
  two-sided McNemar p-value of `0.031` (5 vs 0 gives `0.0625`). So a systematic
  six-task swing across the set is detectable at `p < 0.05`; a five-task swing
  is not.
- If flips are uneven but not unanimous — e.g. 9 vs 1 — the exact two-sided
  p-value is `0.021`. Splits near 8 vs 2 (`p ≈ 0.11`) need more tasks or more
  repeats.
- `suite.json` has eight workloads at `repeats = 1`. A multi-repeat run can
  define the per-task outcome as the majority (or all-repeat) result before
  applying McNemar, so sampling noise from a single generation does not create
  false discordance.

Eight workloads (499 tasks) at one repeat is a few GPU-hours at chat lengths.
That is the budget: enough power for a serving regression, small enough to run
on every candidate build. Multi-step tool-use stays smaller because each task
costs several requests.

For the bounded AA session, `data/task-subset-aa-session.json` pins 340 stable
IDs across **all eight workloads** and full SHA256 hashes of the shipped dataset
bytes (compressed bytes for gzip files). The independent CPU-only builder
`build_task_subset.py` uses seed `20261109` and
`max(20, floor(n * min(0.70, 250/359)))`: code 69→48, math 100→69, science
100→69, tool-use 50→34, and each repo context bucket 30→20. The closed-book
control is not independently sampled: 90→60, matched by exact question text and
checked references to the selected questions from all three context buckets,
not by assumed ID spelling. Every workload key is present; none is empty.
The ratio fits a ≤250-minute **proportional planning estimate**, based on the
coordinator's 359-minute full-pass estimate at 159.6 tokens/s. It is not a
measured runtime guarantee: task costs, context lengths, and tool turns vary.
The smaller per-workload counts also reduce statistical power.

Sampling preserves math source families (AMC/AIME), science textbook subjects
(encoded in shipped IDs), tool environment kinds, and repo question kind crossed
with needle depth. The single-source code set instead uses prompt UTF-8
byte-length rank tertiles as a deterministic length proxy, not measured
difficulty. Each nonempty stratum gets one seat, then remaining seats fill the
largest proportional deficit with lexical tie-breaking. Sorted stable IDs are
sampled with a separate seeded stdlib RNG per workload/stratum; final IDs are
sorted. Rare strata, including the lone 1K default question, remain represented.
No model outputs, timings, or accuracy labels influence selection. Rebuild or
validate without network, GPU, or tokenizer dependencies:

```bash
.venv/bin/python -I tools/benchsuite/build_task_subset.py
.venv/bin/python -I tools/benchsuite/build_task_subset.py --check-only
```

Normal mode writes the artifact; `--check-only` requires a byte-identical
artifact and never writes, including on failure. The artifact records the seed,
ratio, allocation, strata counts, and rationale for auditability.

## Sha pinning and determinism

- Every task carries `source_revision`, the immutable upstream revision.
- The builder hardcodes the sha256 of every source file it downloads. A cache
  hit is verified; a hash mismatch aborts the build.
- Numeric sampling is deterministic: candidates are ranked by
  `sha256(source_revision + problem text)` and selected by quota. Coding uses
  the first 80 numerically sorted MBPP+ task IDs, synthetic tool-use is generated
  deterministically, and speed traces use a frozen selection. Rebuilding from
  the same sources must produce byte-identical JSONL.
- Companion manifests pin output SHA256 and counts; numeric data uses
  `data/manifest.json`. Reviewers can diff the manifests to see data drift.
- `tools/benchsuite/test_build_numeric.py` re-validates the shipped files and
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

## Fixed-length AA speed prompts

`build/build_aa_prompts.py` builds three deterministic prompt sets from this
repository at the pinned commit `c6a7d08e4fb055e27d65198513c5897ffbc2a193`
(Apache-2.0). They replace random-token prompts in the AA performance cells, so
the input is real source text at a known length.

| file | prompts | input tokens | `output_tokens` | compressed bytes | uncompressed bytes |
| --- | --- | --- | --- | --- | --- |
| `aa-prompts-1k.jsonl.gz` | 64 | 1,000 | 1,000 | 63,967 | 257,080 |
| `aa-prompts-10k.jsonl.gz` | 32 | 10,000 | 1,500 | 283,300 | 1,283,996 |
| `aa-prompts-100k.jsonl.gz` | 16 | 100,000 | 2,000 | 1,383,958 | 6,478,279 |

Each row is the schema `vllm bench serve` accepts for
`--dataset-name custom`: `{"prompt": "...", "output_tokens": N}`. The prompt is
an instruction asking for an exhaustive engineering analysis followed by real
Apache-2.0 Python from `vllm/`, cut at an exact token boundary with the
DeepSeek-V4.1-Flash tokenizer. Every prompt is unique; the start file is
derived deterministically from the bucket and index. Windows containing a
DeepSeek special token (`<｜...｜>`, e.g. FIM or pad tokens that survive decode
with `skip_special_tokens=False`) are rejected and rebuilt at the next salted
start: hosted tokenizers re-encode them as control tokens, or reject them
outright as with `<｜deepseek_image｜>`. `output_tokens` is **our
fixed answer length**, chosen to make the three cells comparable; AA's current
methodology does not state 1000/1500/2000 answer-token minimums, so do not label
them as AA settings.

`CustomDataset` only accepts `.jsonl`, so decompress a file before handing it to
`vllm bench serve`. gzip is deterministic (`mtime=0`, no embedded filename,
level 9); the three files are 1.73 MB compressed versus 8.02 MB uncompressed.
superinfer-32's sweep driver already decompresses `.jsonl.gz` to a temporary
`.jsonl` path. Run a cell with:

```bash
gunzip -c tools/benchsuite/data/aa-prompts-1k.jsonl.gz > /tmp/aa-prompts-1k.jsonl
vllm bench serve --backend openai-chat --model <model> \
  --dataset-name custom \
  --dataset-path /tmp/aa-prompts-1k.jsonl \
  --custom-output-len 1000 --skip-chat-template --num-prompts 64
```

`--custom-output-len` overrides the row value; it agrees with `output_tokens`.
`--skip-chat-template` sends the prompt text unchanged, which is what the token
counts describe.

`aa-prompts.manifest.json` pins the source revision, tokenizer SHA256, the
compressed and uncompressed SHA256/byte size of every file, the tokenizer count
of every prompt, and a `prompts_sha256` of the concatenated prompt text.
`--check-only` verifies both hashes, re-gzips to prove determinism, and rebuilds
all prompts from the pinned revision.

```bash
.venv/bin/python tools/benchsuite/build/build_aa_prompts.py
.venv/bin/python tools/benchsuite/build/build_aa_prompts.py --check-only
.venv/bin/python -m pytest tools/benchsuite/test_build_aa_prompts.py -q
```

These sets measure serving speed, not accuracy; there is no scorer and no
reference answer.

## Long-context repo-qa set

`build/build_repo_qa.py` builds four gzipped files from this repository at the
pinned commit `bfcdbe3a76bcff129acc1a9d96f329278b5a59de` (Apache-2.0). Only
Python files under `vllm/` that carry an
`SPDX-License-Identifier: Apache-2.0` header are used as context, so every
committed excerpt is redistributable. No network is needed.

Each context task is one haystack plus one question whose answer is a short
value extracted from the needle source by `ast`:

- the default value of a named parameter in a named function,
- the value of a module-level constant,
- the name of the base class of a named class,
- the number of positional parameters of a named function (excluding
  `self`/`cls`).

The question names the entity but **not** the file. Each task includes a
distractor file with a similar-looking definition — the same parameter name in a
different function, a class whose name shares a prefix/suffix, or a constant
whose name shares a four-character suffix — and a different value. A naive
string search on the parameter or name fragment therefore returns several
candidates; the model must resolve the entity. The distractor's value is stored
as `wrong_answer` and must not appear in `reference`.

Answers are exact strings; `reference` holds raw and quoted variants. The
runner scores the last `ANSWER:` line when present (landed), so reasoning
models that add prose still pass; without that line, `exact-match` compares the
whole response. There is no judge model.

Validation (run by the builder and re-run in `--check-only` and the pytest):

- AST extraction from the needle section reproduces the reference;
- the entity is defined exactly once in the context (fillers that define the
  entity are excluded and the question never needs a file path);
- the distractor section does not define the entity;
- the distractor value is not in the reference list;
- the needle section is at the start, middle, or end of the file sections;
- the recorded token count equals a fresh tokenization of the prompt;
- the closed-book rows contain no context and the same reference as their
  with-context twin.

Contexts come in three buckets, 30 tasks each, with ten tasks at each depth
(`start`, `middle`, `end`):

| file | tasks | target tokens | token range | kinds (base/constant/default/param_count) |
| --- | --- | --- | --- | --- |
| `repo-qa-1k.jsonl.gz` | 30 | 1,000 | 999-1,001 | 10 / 10 / 1 / 9 |
| `repo-qa-10k.jsonl.gz` | 30 | 10,000 | 9,999-10,001 | 8 / 8 / 7 / 7 |
| `repo-qa-100k.jsonl.gz` | 30 | 100,000 | 99,999-100,001 | 8 / 8 / 7 / 7 |
| `repo-qa-closed.jsonl.gz` | 90 | n/a | short prompts | same questions, no context |

The 1K bucket is skewed toward base-class and constant questions because the
needle and distractor must both fit in 1K tokens; **default has only one task**.
Per-kind comparisons only make sense at 10K and 100K. Use the 1K bucket for the
overall long-context regression only. Needle files are included whole.
Distractor files are included whole when they fit the bucket budget, otherwise
the relevant definition is included as an excerpt (`(excerpt)` in its header).

`tokens` is the token count of the complete prompt (context plus question),
counted with the DeepSeek-V4.1-Flash tokenizer at
`~/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json`
(`BENCHSUITE_TOKENIZER` overrides the path).

### Closed-book control

`repo-qa-closed.jsonl.gz` repeats the same 90 questions with no context: the
question plus "answer from your knowledge of the vLLM codebase". vLLM source is
almost certainly in model training data, so a model can answer some of these
from memory without reading the haystack. The headline metric is therefore
**with-context accuracy minus closed-book accuracy**, per bucket and per kind,
not raw with-context accuracy.

This CPU-only build cannot measure closed-book accuracy (no model endpoint).
By inspection, the risk is not concentrated where it is usually assumed:
14 of 23 `param_count` answers are 0-2, and 11 of 15 `default` answers are small
integers, booleans, or common strings such as `tanh`; base-class answers are
mostly specific (5 of 26 generic, 3 of them `nn.Module`), and constants are
mostly specific (5 of 26 small integers). Treat every per-kind delta as suspect
until the closed-book run says otherwise.

### Files, sizes, and determinism

gzip is deterministic: `mtime=0`, no embedded filename, compression level 9.
`repo-qa.manifest.json` records the compressed and uncompressed sha256 and byte
sizes for every file, plus per-bucket counts, token statistics, and the source
and tokenizer revisions. Rebuilding from the same commit and tokenizer produces
byte-identical `.gz` files.

Source files containing a DeepSeek special token (`<｜...｜>`) are never used as
filler, and `validate_row` rejects any prompt that contains one. Hosted
tokenizers encode these as control tokens, and Together rejects
`<｜deepseek_image｜>` with a 400. The rule changed only `repo-qa-100k-10` and
`repo-qa-100k-15`: their filler had included
`vllm/models/deepseek_v4/common/mm_preprocess.py`. Their IDs, questions and
references are unchanged; the other 88 context tasks and the closed-book file
are byte-identical.

| file | tasks | compressed bytes |
| --- | --- | --- |
| `repo-qa-1k.jsonl.gz` | 30 | 33,094 |
| `repo-qa-10k.jsonl.gz` | 30 | 275,930 |
| `repo-qa-100k.jsonl.gz` | 30 | 2,661,929 |
| `repo-qa-closed.jsonl.gz` | 90 | 7,100 |

Total committed size is about 3.0 MB, versus 13.3 MB for the uncompressed JSONL.
The integrated runner reads `.jsonl.gz` directly and reports both compressed
and uncompressed SHA256 values in `SUITE-LOAD`. All four repo-QA workloads are
single-turn exact-match checks with one accuracy repeat.
