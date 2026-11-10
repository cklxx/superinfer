# AA benchsuite on the DeepSeek V4.1 Flash API, 2026-11-10

The full benchsuite (499 tasks) and all 93 agent sessions were run against
Together's `deepseek-ai/DeepSeek-V4.1-Flash-1017`. The goal was to check the
datasets before any GPU spend: find broken tasks, scorer mistakes, answer and
reasoning lengths per category, and timeouts. The raw results are in
[`data/aa-api-flash-2026-11-10/`](data/aa-api-flash-2026-11-10/).

- **Code:** `008993da6`, which is `aa/integration` plus the two scorer fixes
  below. The task data predates the fixes below.
- **Settings:** suite profile `default` (temperature 0, server-default
  reasoning, `max_tokens` 32768), one pass per task (each workload sets
  `repeats: 1`), 10 at a time. The replay ran closed-loop, `--natural-length`,
  8 at a time.
- **Prices:** profile `deepseek-v4.1-flash-1017` ($0.30 per M input, $0.006
  per M cached input, $1.20 per M output).
- **Cost:** suite $2.71, replay $3.87, total $6.58. The pilot and re-checks
  were about $1.30 more.
- **Failures:** no endpoint errors, timeouts or failed turns. The replay ran
  862 of 862 turns, and 93 of 93 sessions were valid.

## Per category

"Answer" is `completion_tokens - reasoning_tokens` (provider usage). The p50
and p90 columns are per task, and per turn for the sessions. A cap hit is
`finish_reason=length` at 32768.

| workload | tasks | pass | output mean / p50 / p90 / max | reasoning mean / p50 / p90 | answer mean / p50 / p90 | reasoning share | prompt-cache hit | cap hits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code-edit | 69 | 69 | 552 / 279 / 1,214 / 7,082 | 493 / 216 / 1,156 | 58 / 41 / 124 | 89% | 0% | 0 |
| math | 100 | 98 | 3,081 / 1,550 / 6,823 / 32,768 | 2,749 / 1,189 / 6,437 | 331 / 318 / 518 | 89% | 0% | 1 |
| science | 100 | 90 | 4,164 / 1,211 / 12,165 / 32,768 | 3,958 / 1,024 / 11,608 | 206 / 202 / 310 | 95% | 0% | 3 |
| tool-use | 50 | 45 | 280 / 250 / 439 / 593 | 38 / 18 / 109 | 242 / 228 / 347 | 14% | 37% | 0 |
| repo-qa-1k | 30 | 29 | 53 / 42 / 68 / 198 | 45 / 34 / 62 | 8 / 8 / 10 | 84% | 0% | 0 |
| repo-qa-10k | 30 | 30 | 76 / 52 / 114 / 285 | 69 / 44 / 107 | 8 / 8 / 10 | 90% | 3% | 0 |
| repo-qa-100k | 30 | 29 | 1,289 / 72 / 342 / 32,768 | 1,203 / 62 / 273 | 86 / 7 / 9 | 93% | 0% | 1 |
| repo-qa-closed | 90 | 21 | 6,431 / 1,765 / 32,768 / 32,768 | 6,424 / 1,757 / 32,768 | 7 / 7 / 9 | 100% | 0% | 12 |
| agent sessions (per turn) | 862 turns, 93 sessions | 93 valid | 796 / 138 / 1,587 / 25,815 | 704 / 64 / 1,512 | 92 / 66 / 107 | 88% | 87% | 0 |

Per agent session, output was 7,379 tokens on average (p50 2,549, p90
18,229, max 86,386). That is 2.4x the recorded traces (686k against 284k):
the model reasons where the trace's model did not.

Suite cap hits total 17 of 499 (3.4%). That is under the scorecard's 10%
`NOT-COMPARABLE(token-ratio)` limit, which pools the whole suite. Closed-book
alone is 13%: without its context, the model reasons until the cap trying to
recall code it has not seen.

## Broken tasks (12) and scorer mistakes (2)

Each item is fixed in `main` (`0ddb079bf`, `5528cfddd`, `8088e8307`,
`008993da6`), and each fix was checked by a re-run against the same API
([`rechecks/`](data/aa-api-flash-2026-11-10/rechecks/)). The science fixes
live in `build_numeric.py` (`SCIENCE_FIXES` / `SCIENCE_DROPS`), and the data is
rebuilt from the pinned SciBench revision.

| # | task (upstream id) | what was wrong | fix |
| --- | --- | --- | --- |
| 1 | science-chemmc-004 (chemmc 1-51) | Reference rounded to one significant figure (7e-22 J); the exact h/Δt = 6.626e-22 J is 5.3% off, outside the 5% tolerance | Reference 6.626e-22 |
| 2 | science-matter-004 (matter 78.6(a)) | The 0.195 Pa reference takes the vessel as a sphere and λ = kT/(σp) (no √2), and the prompt does not say so; the model used the standard √2 form (0.138 Pa) | Prompt states the convention |
| 3 | science-class-008 (class 9.22) | Two final speeds satisfy the kinematics (14.44 and 5.12 km/s); the reference is the larger, and the prompt does not say which | Prompt asks for the larger (now science-class-007) |
| 4 | science-class-006 (class 4.14) | About 30 iterations of a chaotic map at 7+ digits: not solvable by hand, and the workload has no Python tool; the model ran to the cap | Dropped |
| 5 | science-fund-004 (fund 3.01) | Prompt asks for metres; the reference 4.8 is kilometres (the model's 4837 m is right) | Unit km |
| 6 | science-atkins-011 (atkins p1.27(b)) | No temperature is given, and no plausible one gives the 0.72 atm reference (the real value at 11 km is about 0.22 atm) | Dropped |
| 7 | science-class-002 (class 2.6 B.) | The 0.68 s reference is 30 m at the plane's speed; the 30 m is in part A, which the prompt lacks; the model ran to the cap | Dropped |
| 8 | tool-use calendar-012 | "create e2 slot at 10:00" reads as the title "e2 slot"; the expected id is e2 and the title "slot" | "an event with id e2, titled slot" |
| 9 | tool-use calendar-008 | "create follow-up ... as new": the expected id is `new`, and the model used e2 | "an event with id new, titled follow-up" |
| 10 | tool-use filetree-002 | Byte-exact contents: the model wrote "one\ntwo\n" for "a.txt followed by b.txt" (expected "onetwo") | File-tree prompts state contents compare exactly, with no separator or trailing newline |
| 11 | tool-use filetree-006 | Same: "A\nB\nC\n" against "ABC" | Same |
| 12 | tool-use filetree-008 | Same: "ready\n" against "ready" | Same |
| S1 | repo-qa-10k-29 (pilot) | Answer `12_000` (as the source writes the constant) refused against 12000 | Exact-match reads digit groups (`12_000`, `12,000`) |
| S2 | repo-qa-1k-08 | Answer `0xFFFFFFFF` refused against 4294967295 | Exact-match reads hex literals |

Each of the three drops pulls the next ranked problem into its subject. Two
new tasks resulted: science-atkins-014 (atkins e3.13(a)(b), ΔS = ½ R ln 2 =
2.88 J/K) and science-class-008 (class 9.62, hover time 273 s). Both were
checked by hand, and the model passes both.

## Model errors (not task problems)

- **math-aime-023:** a wrong answer (110 against 144).
- **science-thermo-008:** wrong stoichiometry. The reaction makes 3 moles of
  gas per mole, not 2; with 3 the answer is 269 s, the reference.
- **science-chemmc-003:** the reduced mass is left out (5.11e17 against
  4.59e17 Hz).
- **Cap hits that are not broken tasks:** math-aime-046, science-matter-005,
  repo-qa-100k-08, and 12 closed-book rows. See the re-run below.

Leaving out the 12 broken tasks and the 2 scorer mistakes:

- **science:** 3 of 93 fail (2 wrong answers, 1 cap hit).
- **math:** 2 of 100 fail (1 wrong answer, 1 cap hit).
- **repo-qa:** 1 of 90 with context fails (a cap hit).
- **code-edit and tool-use:** nothing fails.
- **closed-book:** 69 of 90 fail. That is the expected result for the
  no-context control: 57 wrong guesses and 12 cap hits.

## Cap hits re-run at 131072

There were 17 cap hits. The 15 that are not dropped broken tasks were re-run
with `--max-tokens 131072` (4x the cap; Together accepts up to 262144) and
everything else unchanged. The cost was $0.78. The results are in
[`capped-131k/`](data/aa-api-flash-2026-11-10/capped-131k/).

| task | at 32768 | at 131072: tokens (finish) | result |
| --- | --- | --- | --- |
| math-aime-046 | cap, wrong | 43,874 (stop) | correct |
| science-matter-005 | cap, wrong | 16,567 (stop) | correct |
| repo-qa-100k-08 | cap, wrong | 132 (stop) | correct |
| repo-qa-closed-1k-18 | cap, wrong | 1,262 (stop) | correct |
| 7 other closed-book rows | cap, wrong | 347 to 13,663 (stop) | wrong |
| repo-qa-closed-10k-03, 10k-22, 100k-03, 100k-23 | cap, wrong | 131,072 (length) | cap again |

- **Only one task needed more than 32k.** math-aime-046 used 43,874 tokens
  and was right.
- **Ten finished well under 32k this time** (132 to 16,567 tokens). Their
  earlier cap hits were runaway reasoning that did not recur. Temperature 0
  on this endpoint is not deterministic.
- **The four that hit 131072 again are repetition loops.** For example,
  10k-22 spent 405k characters (5,613 lines, only 71 distinct) guessing
  which vLLM file defines a function it was never shown. They cost $0.63 of
  the $0.78; a larger cap only makes them more expensive.

So a higher cap would have fixed 4 of 17 failures (+1 math, +1 science, +1
repo-qa-100k, +1 closed-book) and cut cap hits from 17 (3.4%) to 4 (0.8%).
But 3 of those 4 fixes are re-roll luck, not budget. If the cap is raised,
64k is enough for math (the largest finished answer used 43.9k). For
closed-book, a loop detector, or keeping 32k, bounds the cost of the loops.
