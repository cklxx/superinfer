# Replay design: agentic speed traces

**Status:** design note. No client or GPU code relies on this yet, and no serving number
has been measured. The only numbers in the companion report are CPU-counted corpus facts.

The trace file is `tools/benchsuite/data/agentic-traces.jsonl`; its counts, hashes and
caveats are in `tools/benchsuite/data/agentic-traces.md` and
`tools/benchsuite/data/agentic-traces.manifest.json`.

## What one session is

Each line is one recorded SWE-smith trajectory. `turns[k]` is a recorded assistant
message at `message_index` in `histories[traj_id]`. Its input is the full message prefix
before it:

```text
input_messages(k) = histories[traj_id][: turns[k].message_index]
```

`turns[k].input_tokens` and `turns[k].input_sha256` are the native V4.1 framing of that
prefix, so a client can prove it sent the frozen input even though the trace stores the
prefix by reference rather than duplicating the text. Each session line carries
`messages_source` (the archive path and SHA256), so the prefix can be resolved from the
line alone as well as from the sidecar manifest. `turns[k].output_tokens` is the
recorded assistant length and `turns[k].replay_max_tokens` equals it: the recorded
length is the work definition for a speed trace. `turns[k].acceptance_max_tokens =
min(1024, output_tokens)` is the cap the existing real-load acceptance hook applies; the
speed replay does not apply it. `prefix_shared_tokens` is the exact common token prefix
with the previous turn's input (0 for the first turn).

Turns are already ordered. The client must not reorder, drop, or add them: a later
turn's prefix includes messages that earlier turns did not, and the frozen counts are
tied to that order.

## The replay loop

For each session, with `concurrency=1`:

1. Take `messages = histories[traj_id]` from the SHA256-pinned archive.
2. For each turn `k` in order:
   - Send `messages[: turns[k].message_index]` to `/v1/chat/completions` with
     `max_tokens=turns[k].replay_max_tokens` (the recorded output length),
     `ignore_eos=true`, `stream=true`,
     `stream_options.include_usage=true`, `n=1`, and the server's default sampling
     (omit `temperature` and `top_p`; the real-load contract uses server defaults).
   - Record `t_send(k)`, `t_first(k)` (first streamed content token), and `t_last(k)`
     (last streamed token). Record `usage.prompt_tokens` and
     `usage.completion_tokens` from the final usage chunk.
   - **Wait for turn `k` to complete before sending turn `k+1`.** The next request is
     only valid once the previous response has ended; sending earlier would turn the
     session into concurrent load, which is a different workload and would corrupt the
     per-turn TTFT.
3. Do not substitute the model's generated text for the recorded assistant message in
   the next request. Sending the recorded prefix keeps every turn's ISL fixed and
   comparable between repeats and between stacks. This is the conservative choice; a
   closed-loop variant that appends generated text makes later prefixes depend on
   sampling and is a separate workload, not this trace.
4. No artificial think-time is inserted between turns. Inter-turn client sleep is a
   separate scenario axis, not part of the recorded session.

Run each session as a unit. Do not interleave turns from different sessions in the same
concurrency slot. Repeat each session `N` times and keep repeats separate; report the
median and the spread, never pool stacks or configurations.

### Fail-closed checks per turn

A turn is `INVALID` (and its session is not scored) if any of these fail:

- `usage.prompt_tokens != turns[k].input_tokens` — the server rendered a different
  prefix (tokenizer/chat-template drift).
- `usage.completion_tokens != turns[k].replay_max_tokens` — `ignore_eos` or the cap was
  not honored, so the work amount changed.
- the stream ended without a usage chunk, or the response errored/timed out.

An invalid turn is never counted as a fast turn or a zero. This mirrors
`tools/benchsuite/run_suite.py` and the real-load hook.

## Metrics that fall out

Per turn:

| Metric | Definition | Use |
| --- | --- | --- |
| `ttft_ms` | `1000 * (t_first - t_send)` | AA-comparable TTFT for the request |
| `end_to_end_ms` | `1000 * (t_last - t_send)` | the user-visible turn wait |
| `output_tokens` | `usage.completion_tokens` (= `replay_max_tokens`) | work amount |
| `decode_speed_tok_s` | `(output_tokens - 1) / (t_last - t_first)` | AA output speed: decode only, excludes TTFT |
| `first_chunk_tokens` | token count in the first streamed chunk | if it is not 1, use `(output_tokens - first_chunk_tokens) / (t_last - t_first)`; do not assume one token per chunk |
| `inclusive_speed_tok_s` | `output_tokens / (t_last - t_send)` | user-perceived speed; includes the TTFT wait |
| `new_input_tokens` | `input_tokens - prefix_shared_tokens` | prefill work if the previous prefix is still cached |

Report TTFT for turn 1 separately from turns 2..K. Turn 1 pays the session's cold
prefill; averaging it with cache-warm later turns hides both effects. If the server
reports cached prompt tokens, record them and compare the actual cache hit with
`prefix_shared_tokens`; do not assume the trace's reuse was realized.

Per session:

| Metric | Definition |
| --- | --- |
| `session_wall_ms` | `1000 * (t_last(K) - t_send(1))`; the serial sum of turn waits (no client think-time) |
| `session_output_tokens` | sum of `usage.completion_tokens` over turns |
| `session_output_speed_tok_s` | `session_output_tokens / (t_last(K) - t_send(1))` |
| `turns` | number of turns actually replayed |

Time per session is measured, not `tokens / headline speed`: `session_wall_ms` includes
every TTFT, every inter-token gap, and the sequential wait between turns. Aggregating
sessions uses the median and p90 over sessions; aggregating turns uses the median over
turns, with turn-1 and later turns kept separate.

## What this does and does not match

- **AA comparison.** AA's time per task is `tokens per task / output speed`, with output
  speed averaged over single requests and multi-turn agentic workloads. Our corpus facts
  are per-session output lengths; the replay design produces the speed terms. But these
  sessions have a median of roughly 2.2k recorded output tokens, versus AA v5's reported
  median of 59k per agentic task. A time-per-session from this corpus is therefore not
  an AA time-per-task and must not be published as one. Report the speed terms and the
  measured session time separately, labelled with the trace SHA.
- **Content.** `ignore_eos` fixes the number of tokens, not their content. The trace
  measures serving speed on real prefill prefixes; it does not reproduce the recorded
  conversation or task success. The speed replay uses the full recorded output length;
  the existing acceptance replay caps each turn at 1024 tokens
  (`acceptance_max_tokens`), which changes the work amount and must not be mixed with
  these traces without saying so.
- **Cache.** `prefix_shared_tokens` is an upper bound on reuse: it assumes the previous
  turn's prefix is resident and not evicted, and it excludes the previous turn's
  generated output (which a replay cannot know in advance). A session's median reuse is
  in the companion report; a run's realized cache hit is whatever the server reports.
- **Population.** The corpus is length-stratified and has 15 single-turn sessions. It is
  not a traffic-frequency sample, so report per-band results rather than one pooled
  headline.
- **Safety.** The corpus contains recorded shell commands. Never execute them; only send
  the recorded text to a model endpoint.
