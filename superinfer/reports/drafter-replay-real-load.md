# Suffix-lookup drafter on the real agent load, 2026-11-07

First `DRAFTER-REPLAY` number on the recorded agent histories. CPU only, no device time. Every
number below is labelled MEASURED (with the command that produced it) or MODEL (with its formula).
Nothing here is an end-to-end claim: this is an offline replay of a proposer against recorded
continuations, so it bounds acceptance and says nothing about tok/s that was not modelled.

The 2% bar and the verdict rules are in [optimization-rules.md](../docs/optimization-rules.md).

## 1. What was replayed

Input `superinfer/reports/data/real-load/histories.json.gz`: 93 SWE-smith agent trajectories,
`{role, content}` text, the same trajectories the 862-request real-load runs (23 / 24 / 29) were
drawn from. Tokenizer: the V4.1 `tokenizer.json` from the drafter survey
(`DeepSeek-V4.1-Flash.json`, 1283 added tokens, DeepSeek `<|User|>` / `<|Assistant|>` markers).

Split, as planned: prompt = everything before each trajectory's last assistant turn, output = that
turn. One record per trajectory.

```bash
.venv/bin/python superinfer/bench/drafter_replay/histories_to_trace.py \
  superinfer/reports/data/real-load/histories.json.gz \
  --tokenizer ~/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json \
  --out /tmp/si-trace/real-load-k5.jsonl
# TRACE-BUILD: records=93 prompt_p50=79444 prompt_max=177970 output_p50=26 output_total=1918
```

The prompt lengths match the recorded profile (`selection.txt`: ISL p50 74210, max 157115) to
within the chat-template rendering, which is the check that the rendering is not wildly wrong.

**The sample is thin and that is the headline caveat.** 1918 output tokens is 0.8% of the 236469
output tokens the 862-request load covers, because the *last* assistant turn of an agent
trajectory is short (median 26 tokens). §4 shows acceptance varies by a factor of 2.6 across
output-length buckets, so the aggregate is a weighted average over a distribution that is not the
served one.

## 2. The number

```bash
.venv/bin/python superinfer/bench/drafter_replay/suffix_lookup.py \
  /tmp/si-trace/real-load-k5.jsonl --k 5
```

MEASURED, 3 min 50 s single core:

```
DRAFTER-REPLAY: k=5 steps=1918 drafts=1707 acceptance_length=0.782 accept_rate=0.176
per_position=[662, 390, 229, 134, 84]
```

| Quantity | Value |
| --- | ---: |
| Steps | 1918 |
| Steps that produced a draft | 1707 (89.0%) |
| Draft tokens proposed | 8535 |
| Draft tokens accepted | 1499 |
| Accepted draft tokens per step | 0.782 |
| **Acceptance length, served convention** | **1.782** |
| Accept rate (accepted / proposed) | 0.176 |

**Convention, because the two numbers are not the same thing.** `suffix_lookup.py` reports
`acceptance_length = accepted_draft_tokens / steps`, which excludes the always-emitted bonus token.
The served AL in the optimization log counts it. So the comparable figure is `1 + 0.782 = 1.782`
against the served DSpark **3.88** (run 23, MEASURED), and the 211 steps that produced no draft at
all still emit their one token. Everything below uses the served convention.

Per-position acceptance, conditional on reaching the position:

| Position | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Suffix lookup (MEASURED, this run) | 0.388 | 0.589 | 0.587 | 0.585 | 0.627 |
| Served DSpark (run 23, MEASURED) | 0.858 | 0.822 | 0.785 | 0.780 | 0.769 |

The shape differs from the drafter's, not just the level: position 1 is the cliff (0.388), and a
proposal that survives it then continues at a roughly flat 0.59. A suffix match is either on the
right occurrence or it is not; the DSpark head instead decays smoothly. This means draft length is
not the binding knob — see §3 on `--max-suffix`.

## 3. `--max-suffix` is inert on this load

MEASURED: `--max-suffix` 4, 16 and 32 give byte-identical totals (1499 accepted,
`per_position=[662, 390, 229, 134, 84]`). That is not a wiring bug. On 12 records the two settings
propose *different* tokens at 35 of 241 steps, and on all 35 the accepted count is the same:
where they diverge, both are already wrong. Long suffix matches do occur (the longest-match length
distribution on record 1 runs up to 21 tokens), but the most recent occurrence of a short suffix is
usually the same occurrence the long suffix finds, and when it is not, neither continuation matches
the truth.

So the only knob the script exposes does not move acceptance here, and there is no cheap tuning
path to recover the gap in §5.

## 4. Acceptance is strongly output-length dependent

MEASURED, same replay bucketed by the record's output length:

| Output length | Records | Steps | Accepted | Served AL |
| --- | ---: | ---: | ---: | ---: |
| 1-15 tokens | 41 | 417 | 856 | 3.053 |
| 16-63 | 49 | 1288 | 604 | 1.469 |
| 64-255 | 3 | 213 | 39 | 1.183 |

Acceptance *falls* as the turn gets longer, the opposite of the usual prompt-lookup intuition.
Short final turns in these trajectories are formulaic — a tool call that repeats an earlier one
almost verbatim, which the suffix index copies wholesale. Longer turns carry novel content. The
aggregate 1.782 is dominated by the 16-63 bucket (1288 of 1918 steps).

Two consequences. First, the served distribution of output lengths is not this one (236469 tokens
over 862 requests, mean 274), and the 64-255 bucket here holds 3 records, so the aggregate should
not be read as the served figure. Second, the bucket trend points the wrong way for a serving
win: the regime with the most output tokens to save is the regime where this drafter is weakest.

## 5. Break-even against the served 3.88

MODEL, from the step budget in
[decode-bottlenecks-2026-11-01.md](decode-bottlenecks-2026-11-01.md) §1 and §3 (run 24, MEASURED):
step 8215 µs = verify graph 7094 + post-forward graph 1077 + 44 outside, and throughput = AL / step.
Of the post-forward graph, 874 µs is drafting, 141 µs is the target head plus rejection, 108 µs is
next-step prep.

A host-side suffix lookup removes the drafting but keeps the verify graph (still k=5, 6 rows) and
the target head. Break-even AL is what the cheaper step must earn to match today's throughput:

| Scenario | Step (µs) | Break-even AL | Measured 1.782 is short by |
| --- | ---: | ---: | ---: |
| Drafting removed (874 µs) | 7341 | 3.467 | 1.686 |
| Whole post-forward graph removed (1077 µs), most generous | 7138 | 3.371 | 1.590 |

Even crediting the drafter's *entire* graph to the lookup — which over-credits it, since the target
head and rejection still have to run — suffix lookup needs AL 3.371 and measures 1.782. The gap is
1.59 AL, or 20× the 0.078 AL that the 2% bar asks for. No plausible tuning, and no plausible
correction for the thin sample in §1, closes a gap that size: the best single bucket in §4 (3.053,
417 steps) is still below both break-even rows.

The host cost is additionally not free, and is not modelled above. The Python replay took 81 ms per
step; the step budget is 8.2 ms. A serving implementation would need an indexed lookup roughly three
orders of magnitude faster than this prototype just to fit in the step at all.

## 6. Which no-training options deserve a device run

**None of the three.** The acceptance lever stays where §4 of the bottlenecks report left it: the
drafter fine-tune is the only open arm.

- **Suffix lookup: no device run.** MEASURED 1.782 vs a break-even of 3.371-3.467 (§5). Fails by
  1.59 AL. `--max-suffix` cannot move it (§3) and the length trend runs the wrong way (§4).
- **n-gram / prompt-lookup: already closed, and this does not reopen it.** The log row
  (10-30, AL −8 to −21% vs DSpark, run 15 replay) implies AL 3.07-3.57, which sits close to the
  3.467 break-even and is far above the 1.782 here. The two are *not* comparable and the
  difference should not be read as suffix-lookup-vs-n-gram: run 15's defaults are 413.2, the
  synthetic-gate lineage, while the real agent trace runs at 431.0-458.7 (run 23 onward), and the
  real-load replay kit only landed 10-31 (amd #13), the day after that row was written. So run 15's
  n-gram number is on a different, more repetitive load. Re-running the n-gram arm on *this* trace
  would be the apples-to-apples comparison, and it is cheap (CPU, hours) — but §5 means it would
  have to clear 3.467 to matter, and the closest evidence we have on real content is 1.782.
- **Block verification: already closed, unchanged.** Run 24, 862 paired: AL 3.9169 vs 3.9042,
  +0.0127 against a 0.078 threshold. It is a verification change, not a proposer, so nothing in
  this replay bears on it.

## 7. The one measurement that would settle the arm

If the owner wants the suffix-lookup arm closed on the served distribution rather than on 1918
tokens: rebuild the trace with *every* assistant turn instead of the last one (862 records,
≈236K output tokens, the served mix), and re-run §2. Cost is CPU-only, roughly 5-6 core-hours at
the current O(n)-scan lookup, and the deliverable is one number — served-convention AL at k=5
against the 3.467 break-even. On the §4 trend it should come in *below* 1.782, not above.

## 8. Reproducing

```bash
uv venv --python 3.12 && uv pip install tokenizers
.venv/bin/python superinfer/bench/drafter_replay/histories_to_trace.py \
  superinfer/reports/data/real-load/histories.json.gz \
  --tokenizer ~/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json \
  --out /tmp/si-trace/real-load-k5.jsonl
.venv/bin/python superinfer/bench/drafter_replay/suffix_lookup.py \
  /tmp/si-trace/real-load-k5.jsonl --k 5
```

The 45 MB trace JSONL is derived data and is not committed; the build step above is deterministic
given the two inputs. `histories.sha256` pins the histories.
