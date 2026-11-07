# Suffix lookup as a drafter, replayed on the recorded real-load traces

**Result: a pure suffix lookup earns served AL 1.417 at k=5 on our real agent traces (MEASURED, run
`cpu-replay-6d90e9a2`), against 3.86–3.88 for the served DSpark drafter (runs 23 / 24 / 29). Break-even
for a host-side lookup is AL 3.37–3.47 (MODEL). No no-training drafter option gets a device run.**

CPU only, no device time. Every number is MEASURED (with its run id) or MODEL (with its formula).
Nothing here is an end-to-end claim: the replay is exact about acceptance on recorded continuations
and says nothing about latency.

Run ids name the trace: `cpu-replay-<first 8 hex of sha256(trace.jsonl)>`. The trace is derived
data (≈45 MB) and is not committed; the build is deterministic given `histories.json.gz`
(`histories.sha256` 7d2d64ec…) and `DeepSeek-V4.1-Flash.json` from the drafter survey.

## What was run

```bash
uv pip install tokenizers   # build-time only; the replay is stdlib
.venv/bin/python superinfer/bench/drafter_replay/build_trace.py \
  superinfer/reports/data/real-load/histories.json.gz \
  ~/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json /tmp/trace.jsonl
# TRACE-BUILD: PASS records=93 prompt_tokens=8361419 prompt_p50=79444 prompt_max=177970
#   output_tokens=1918 max_prompt=0 max_output=0          sha256 6d90e9a2…
for k in 3 5 6; do
  .venv/bin/python superinfer/bench/drafter_replay/suffix_lookup.py /tmp/trace.jsonl --k $k
done
```

Prompt = every message before the last assistant turn, rendered with the DeepSeek chat markers and
ending at `<｜Assistant｜>`; output = that turn's content. One record per history. The prompt is
whole: p50 79,444 tokens, against ISL p50 74,210 / max 157,115 for the 862-request load drawn from
the same histories (`superinfer/reports/data/real-load/selection.txt`); the difference is the chat
rendering and the last-turn split.

## Measured (run `cpu-replay-6d90e9a2`)

```
k=3 DRAFTER-REPLAY: k=3 steps=1918 drafts=1707 acceptance_length=0.668 verify_steps=1401 served_al=1.369 accept_rate=0.250 per_position=[662, 390, 229]
k=5 DRAFTER-REPLAY: k=5 steps=1918 drafts=1707 acceptance_length=0.782 verify_steps=1354 served_al=1.417 accept_rate=0.176 per_position=[662, 390, 229, 134, 84]
k=6 DRAFTER-REPLAY: k=6 steps=1918 drafts=1707 acceptance_length=0.801 verify_steps=1354 served_al=1.417 accept_rate=0.150 per_position=[662, 390, 229, 134, 84, 37]
```

**Two conventions, and only one compares with DSpark.** `acceptance_length` drafts at every output
position and averages the accepted prefix, so one long match is credited once per position it spans,
and it excludes the bonus token. `served_al` simulates the served loop instead: each verify step
emits the accepted drafts plus one token and moves past them, so it is tokens / verify steps, the
quantity the spec-decode counters report. `1 + acceptance_length` (1.782) is *not* the served AL; it
overstates it by 0.365 on this load.

Per-position acceptance, conditional on reaching the position (every-position replay, MEASURED):

| Position | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Suffix lookup, `cpu-replay-6d90e9a2` | 0.388 | 0.589 | 0.587 | 0.585 | 0.627 |
| Served DSpark, run 23 | 0.858 | 0.822 | 0.785 | 0.780 | 0.769 |

Position 1 is the cliff; a proposal that survives it continues at a roughly flat 0.59. k=6 leaves
the served AL unchanged at 1.417.

### What moves it, and what does not (all MEASURED)

| Variation | Run | served AL, k=5 |
| --- | --- | ---: |
| Whole prompt (the result above) | `cpu-replay-6d90e9a2` | 1.417 |
| Prompt cut to its last 1024 tokens (`--max-prompt 1024`) | `cpu-replay-ca3f838d` | 1.168 |
| `--max-suffix` 4 or 32 instead of 16 | `cpu-replay-6d90e9a2` | 1.417 (byte-identical counts) |

- **Context length matters, `--max-suffix` does not.** The first version of this report replayed
  the 1024-token tail with plain `[role]` tags and quoted 0.131 accepted tokens per position; that
  number measured the truncation and the missing assistant cue, and is withdrawn.
- **Acceptance falls with turn length** (`cpu-replay-6d90e9a2`, bucketed by output length):

  | Output length | Records | Tokens | Verify steps | served AL |
  | --- | ---: | ---: | ---: | ---: |
  | 1–15 | 41 | 417 | 162 | 2.574 |
  | 16–63 | 49 | 1288 | 1000 | 1.288 |
  | ≥ 64 | 3 | 213 | 192 | 1.109 |

  Short final turns are formulaic (a tool call that repeats an earlier one), which the index copies;
  longer turns carry new content. The regime with the most tokens to save is where the lookup is
  weakest, and even the best bucket is below break-even.

**The sample is thin.** 1918 output tokens is 0.8% of the 236,469 the 862-request load covers,
because the last assistant turn of a trajectory is short (median 26 tokens). Given the length trend,
the served mix (mean 274 output tokens) should score lower, not higher.

## Break-even against the served drafter (MODEL)

DSpark reference: AL 3.86–3.88 on the 862-request real agent trace, stack A (runs 23 / 24 / 29,
MEASURED; run 23's 3.881 with the step split below). This is not the B-base real160 figure, which is
3.065 (run 58 rk5); B's step has no drafting split yet, so the arithmetic is done on A.

Run 24 step (MEASURED, [decode-bottlenecks-2026-11-01.md](../../superinfer/reports/decode-bottlenecks-2026-11-01.md)
§1/§3): 8215 µs = verify graph 7094 + post-forward graph 1077 + 44; of the post-forward graph, 874 µs
is drafting. Throughput = AL / step, so a cheaper step needs AL ≥ 3.88 × step′ / 8215:

| Scenario | Step′ (µs) | Break-even AL | served 1.417 is short by |
| --- | ---: | ---: | ---: |
| Drafting removed (−874 µs) | 7341 | 3.467 | 2.050 |
| Whole post-forward graph removed (−1077 µs), most generous | 7138 | 3.371 | 1.954 |

The host lookup's own cost is not modelled and would only raise the bar.

## Which no-training options deserve a device run

**None.**

- **Suffix lookup: no.** served 1.417 against a break-even of 3.37–3.47; the gap is ~2 AL, 25× the
  0.078 the 2% bar asks for, and no knob or bucket closes it.
- **n-gram / prompt lookup: no, already closed.** The 10-30 row (AL −8 to −21% vs DSpark, run 15
  replay) was on the synthetic-gate lineage, a more repetitive load. To matter it would have to
  clear 3.467 on this trace; a re-run here is CPU-only if anyone wants the apples-to-apples row.
- **Block verification: no, already closed.** Run 24, 862 paired: AL 3.9169 vs 3.9042, +0.0127
  against a 0.078 threshold. It changes verification, not proposals, so this replay does not bear on
  it.

The acceptance lever stays the drafter fine-tune, as in `decode-bottlenecks-2026-11-01.md` §4.
