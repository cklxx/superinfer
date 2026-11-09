# Agentic speed traces: SWE-smith sessions

**What this is.** Recorded SWE-smith agent trajectories (generated bug tasks), replayed
as multi-turn sessions. These are CPU-counted corpus facts, not serving measurements.
They describe the *shape* of the workload; they say nothing about model speed or
accuracy.

**What this is not.** Live traffic, an AA headline, or a task-success benchmark. The
selection is length-stratified (long-context tail first), not a traffic-frequency
sample. Never execute commands embedded in the corpus.

## Provenance

| Input | SHA256 |
| --- | --- |
| `histories.json.gz` (93 histories, MIT; 10,665 messages through the last turn) | `7d2d64ec4e8ccf21c4d36606bb24861785b325240fe1cb5dad171ac4c57291b2` |
| frozen selection `manifest.json` | `64e99c9077a338e992900b10b99f14c99f449fa6f28e8d683b63fb25847290db` |
| tokenizer (`DeepSeek-V4.1-Flash.json`) | `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b` |
| native encoder (`vllm/tokenizers/deepseek_v41_encoding.py`) | `d648d7bdfe6fb22708b0bc0e4f7a2083b2b1a30a713ffc29fbe4f5f081044814` |
| **output `agentic-traces.jsonl`** (278,216 bytes) | **`8021d0914c0fb05326ef3e7eb0d48d50c22a8a6f7dd00e13234f092a4984fb02`** |

Dataset `SWE-bench/SWE-smith-trajectories` at revision
`08e109b4a59eaeebf80e4675cd125d42e7ac99a4`, MIT dataset card. The encoder reproduces
all 862 frozen prompt hashes and input token counts; the build fails
closed otherwise. The manifest pins a different encoder file revision
(`477f22ac250b43c12bd19bb3c93f934d6637b06410b8cb7ccba0862d1049dee8`); the in-repo file is used because it
reproduces that revision's framing exactly on this corpus.

## Corpus shape

| Quantity | min | p50 | p90 | max | sum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Turns per session (93 sessions) | 1 | 8 | 18 | 31 | 862 |
| Input tokens per turn (862 turns) | 19,996 | 74,210 | 109,620 | 157,115 | 69,036,456 |
| Output tokens per turn (recorded) | 32 | 83 | 924 | 4,300 | 283,500 |
| Input tokens per session (all turns) | 65,564 | 604,968 | 1,425,810 | 2,834,829 | 69,036,456 |
| New input tokens per session (minus prefix reuse) | 65,564 | 78,916 | 129,609 | 157,131 | 8,159,073 |
| Output tokens per session (recorded) | 33 | 2,187 | 7,482 | 13,249 | 283,500 |
| Replay output per session (recorded length) | 33 | 2,187 | 7,482 | 13,249 | 283,500 |
| Acceptance output per session (1024 cap) | 33 | 2,093 | 5,538 | 9,874 | 236,469 |
| Processed tokens per session (input + output) | 66,224 | 607,656 | 1,428,518 | 2,841,758 | 69,319,956 |

Percentiles are linear-interpolated over the 93 sessions or
862 turns. "Input" is the native V4.1 framing of the full message prefix,
tokenized with the pinned tokenizer. "Output" is the recorded assistant message content.

Input-token bands across turns: 0-16,383: 0, 16,384-32,767: 11, 32,768-65,535: 10, 65,536-99,999: 722, 100,000-131,071: 89, 131,072-199,999: 30, 200,000-262,144: 0.

Output-token bands across turns: 0-31: 0, 32-127: 496, 128-511: 181, 512-1,023: 112, 1,024-4,095: 71, 4,096-16,384: 2.

## Prefix reuse

A turn's input is the previous turn's input plus the intervening messages. Across all
862 turns, **88.2% of input tokens are shared with the previous
turn's input** (60,877,383 of 69,036,456 tokens).
The remaining 8,159,073 tokens are the actual new prefill work when
adjacent turns keep their prefix in cache. Turn 1 of each session has no earlier
turn, so it is never shared.

Per session, the median prefix reuse is
86.5% of input tokens. This is an upper
bound on cacheability: it assumes the previous turn's prefix is still resident, with
no eviction. It does **not** count the previous turn's generated output, because a
replay cannot know that the model will generate the recorded text.

## Comparison with AA's agentic output volume

| Quantity | Tokens per session |
| --- | ---: |
| Our recorded output, p50 | 2,187 |
| Our recorded output, p90 | 7,482 |
| Our recorded output, max | 13,249 |
| AA performance benchmark v5, median output per agentic task | 59,000 |
| Ratio, AA median / our p50 | 27.0x |

AA reports a median of 59,000 output tokens per task for its multi-turn agentic
workload. These SWE-smith sessions are far shorter: even our longest session
(13,249 output tokens) is about 0.22x AA's
median. **Do not read a time per session from this corpus as an AA-comparable
number.** It measures per-turn speed and prefix reuse on real long-context agent
histories; AA's agentic task duration is a different, much larger workload. The
corpus also has 15 single-turn session(s), which carry no
multi-turn behavior.

The speed replay uses the recorded output length (`replay_max_tokens`). The existing
acceptance hook additionally caps a turn at 1024 output tokens
(`acceptance_max_tokens`), which lowers the total from
283,500 to 236,469 tokens;
73 of 862 turns exceed the cap. The uncapped length
is the work definition for these traces.

## Files and reproduce

- `agentic-traces.jsonl` — one session per line; each turn's input is
  `histories[traj_id][:message_index]`, and `messages_source` names the pinned archive.
- `agentic-traces.manifest.json` — input and output SHA256 pins, counts,
  replay fields.
- `agentic-traces-replay.md` — the replay loop, per-turn metrics, and
  fail-closed checks.

```bash
.venv/bin/python tools/benchsuite/build/build_agentic_traces.py \
    --tokenizer ~/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json
```

The build re-renders every turn, asserts each frozen input count, prompt SHA256 and
recorded output length, and fails closed on any mismatch. It does not need a GPU.
