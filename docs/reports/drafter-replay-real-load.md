# Suffix lookup as a drafter, replayed on the recorded real-load traces

**Result: a pure suffix lookup accepts 0.13 tokens per step on our real agent traces, against 3.86
for the served DSpark drafter.** The no-training drafter arm is closed by measurement, not by
opinion.

## What was run

| Step | Command | Output |
|---|---|---|
| Build the token trace | `python3 superinfer/bench/drafter_replay/build_trace.py superinfer/reports/data/real-load/histories.json.gz <tokenizer.json> /tmp/si-real-trace.jsonl` | `TRACE-BUILD: PASS records=93 prompt_tokens=95232 output_tokens=1918` |
| Replay | `python3 superinfer/bench/drafter_replay/suffix_lookup.py /tmp/si-real-trace.jsonl --k 5` | one `DRAFTER-REPLAY:` line |

Corpus: `superinfer/reports/data/real-load/histories.json.gz`, 93 recorded agent histories
(`{role, content}`), the same corpus the serving harness replays. Prompt = every message before the
last assistant turn, truncated to its last 1024 tokens; output = that last assistant turn, capped at
256 tokens. Tokenised with the V4.1 `tokenizer.json` (`pip install tokenizers`).

## Measured

```
k=3  DRAFTER-REPLAY: steps=1918 drafts=1004 acceptance_length=0.129 accept_rate=0.082 per_position=[190, 51, 7]
k=5  DRAFTER-REPLAY: steps=1918 drafts=1004 acceptance_length=0.131 accept_rate=0.050 per_position=[190, 51, 7, 3, 0]
k=6  DRAFTER-REPLAY: steps=1918 drafts=1004 acceptance_length=0.131 accept_rate=0.042 per_position=[190, 51, 7, 3, 0, 0]
```

Readings:

- **Acceptance length is 0.129–0.131 and flat in k.** Drafting more tokens cannot help when the
  second position already fails: of the 1,004 steps that produced a draft, 190 matched at position
  1, 51 at position 2, 7 at position 3, and 3 at position 4.
- **Only 52% of steps draft at all** (1,004 of 1,918), because the tail suffix has no earlier
  occurrence in a 1k-token context.
- **Against the served drafter**: DSpark's real-sampler acceptance on the same kind of load is
  **3.86** (run 56/58, real160), and block verification measured 3.9169 in run 24. The lookup earns
  **3.4%** of that — 29× less.

## What this closes, and what it does not

- Closed: prompt-lookup / suffix-array drafters as a *replacement* for DSpark at batch 1. They would
  need an acceptance length near 3.5 to pay for their launch and verify cost, and they earn 0.13 on
  this traffic. The optimization log already recorded AL −8 to −21% for n-gram drafts against DSpark
  (run 15 replay); this is the absolute number behind that row.
- Not closed: suffix lookup as a *cheap second opinion* inside the trained drafter (for example, to
  extend a confident DSpark draft), or on workloads with heavy verbatim repetition (code edits,
  repeated tool output). Both need their own trace: this corpus is 93 SWE-smith agent histories.
- Not measured here: any device-time number. The replay is exact about acceptance and says nothing
  about latency.

## Reproduce

```
pip install tokenizers                    # build-time only; the replay itself is stdlib
python3 superinfer/bench/drafter_replay/build_trace.py \
  superinfer/reports/data/real-load/histories.json.gz \
  <path to>/tokenizer.json /tmp/si-real-trace.jsonl
for k in 3 5 6; do python3 superinfer/bench/drafter_replay/suffix_lookup.py /tmp/si-real-trace.jsonl --k $k; done
```
