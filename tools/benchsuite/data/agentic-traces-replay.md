# Replay design: agentic speed traces

**Status:** the client is `tools/benchsuite/replay_traces.py`; it has CPU tests against
a local fake SSE endpoint. It supports closed-loop sessions (the default) and the older
open-loop trace replay, per-session prompt-cache and cost accounting, AA v3 failure
semantics, and a request/whole-run deadline. No serving number has been measured. The
only numbers in the companion report are CPU-counted corpus facts, and the full-replay
estimate below is labelled MODEL.

The verdict lines are prefixed `AA-SHAPED`, not `AA`: the replay uses temperature 0.6 by default (`--temperature` overrides),
`ignore_eos`, fixed trace output lengths, an unpublished concurrency and the trace's
`reasoning_effort=high`, while AA uses its own sampling, concurrency and (for this
model) max reasoning effort. Each run prints one deviation header line.

The trace file is `tools/benchsuite/data/agentic-traces.jsonl`; its counts, hashes and
caveats are in `tools/benchsuite/data/agentic-traces.md` and
`tools/benchsuite/data/agentic-traces.manifest.json`. The client's `--dry-run` prints
the request plan and token totals without sending anything; `--no-verify` skips the
per-turn render check but still checks the archive and trace SHA256 pins.

Every request sends `User-Agent: superinfer-benchsuite/0.1`; some hosted edges
(Cloudflare error 1010 in front of Together) reject urllib's default `Python-urllib`
user agent with a 403, which the client classifies as a client-invalid failure.

`--api-key-env NAME` reads a bearer token from that environment variable and sends
`Authorization: Bearer ...`; the token is never printed, written to an output file, or
placed in argv (the flag carries the variable name only). A missing or empty variable
fails closed before any request.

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

Two modes are supported. `closed-loop` is the default:

1. Take `source = histories[traj_id]` from the SHA256-pinned archive. Turn 1 sends
   `source[: turns[0].message_index]`.
2. For each turn `k` in order:
   - **closed-loop:** send the current conversation, which is the trace's
     system/user/tool messages plus the server's actual assistant replies for earlier
     turns.
   - **open-loop:** send `source[: turns[k].message_index]`, the recorded prefix.
   - Use `max_tokens=turns[k].replay_max_tokens` (the recorded output length),
     `ignore_eos=true`, `stream=true`, `stream_options.include_usage=true`, `n=1`, and
     `temperature=0.6` by default; `--temperature` overrides it.
   - `--natural-length` instead sends `max_tokens=65536` and **omits `ignore_eos`**, so
     each turn ends at the model's own EOS. The model's output length and reasoning
     length then become measurable. Together's documented chat parameters do not list
     `ignore_eos` (a vLLM engine flag), and its 400s name unsupported parameters, so
     the hosted-API pilot must use natural-length rather than the fixed-length path.
     Natural length does not check completion length; `shape_ok` is `None` and
     per-session `output_tokens`/`reasoning_tokens` are the measured values.
   - Record `t_send(k)`, `t_first(k)` (first streamed content token), and `t_last(k)`
     (last streamed token). Record `usage.prompt_tokens`, `usage.completion_tokens`,
     `prompt_tokens_details.cached_tokens`, and
     `completion_tokens_details.reasoning_tokens` from the final usage chunk. A
     missing field stays `None`; it is never guessed.
   - **Wait for turn `k` to complete before sending turn `k+1`.** The next request is
     only valid once the previous response has ended; sending earlier would turn the
     session into concurrent load, which is a different workload and would corrupt the
     per-turn TTFT.
   - **closed-loop:** append the server's assistant message, then
     `source[turns[k].message_index + 1 : turns[k+1].message_index]`. The trace's
     recorded assistant message at `message_index` is replaced, not sent. A failed turn
     ends the session because there is no trustworthy reply to append.
   - **open-loop:** continue with the next recorded prefix after a failed turn.
3. No artificial think-time is inserted between turns. Inter-turn client sleep is a
   separate scenario axis, not part of the recorded session.

Run each session as a unit. Do not interleave turns from different sessions in the same
concurrency slot. Repeat each session `N` times and keep repeats separate; report the
median and the spread, never pool stacks or configurations.

`--mode open-loop` reproduces the conservative workload: every input is frozen to the
trace and the realized cache hit is a lower bound. `closed-loop` is the workload a real
session sees and makes the prompt-cache measurement meaningful; later input tokens
depend on the model's output, so only turn 1 is checked against the trace.

### Fail-closed checks per turn

A turn is `FAILED` if any of these hold:

- `usage.prompt_tokens != turns[k].input_tokens` on a checked turn (open loop: every
  turn; closed loop: turn 1) — the server rendered a different prefix
  (tokenizer/chat-template drift).
- `usage.completion_tokens != turns[k].replay_max_tokens` — `ignore_eos` or the cap was
  not honored, so the work amount changed.
- the stream ended without a usage chunk, produced no TTFT, errored or timed out.
- `cached_tokens > prompt_tokens`.

Per AA v3, a failed turn contributes **zero output tokens**, and a multi-turn session
counts as one request: if any turn fails, the session's output speed is **zero** and it
stays in the aggregate denominator as a zero. Failures are split:

- `endpoint_error_rate` covers endpoint-side failures: HTTP 5xx, 408 and 429,
  timeouts, connection resets, network errors and broken/malformed streams. It is
  endpoint-failed sessions / all sessions.
- `client_invalid_rate` covers the rest: shape miss, prompt mismatch, missing usage or
  TTFT, cache inconsistency and HTTP 4xx. It is client-invalid sessions / all sessions.
- `error_rate` remains the diagnostic failed turns / attempted turns.

`--max-error-rate` (default 0.0) is the allowed `endpoint_error_rate`. If it is
exceeded, or if there are zero valid sessions, the run prints `status=FAILED` and exits
3. Otherwise any failed session makes the run `PARTIAL` (exit 0); an all-valid run is
`MEASURED`. Outputs never print `MEASURED` next to `PARTIAL` or `FAILED`. Per-turn usage
from a failed turn is recorded and charged when the provider returned it; a failed turn
with no usage is priced at $0 and labelled.

Closed-loop history keeps the server's `reasoning_content` as well as its text and tool
calls. The pinned histories contain no `tool` role, so there is no recorded tool result
with a stale `tool_call_id`; if a future closed-loop trace does contain one, the client
stops that session with `tool_history_mismatch` instead of sending a mismatched id.

`--timeout` is a real per-request deadline, not only a socket timeout. On timeout the
client closes the response so the server handler and the daemon request thread stop;
the turn is recorded as an endpoint timeout. `--deadline-min` is a whole-run deadline.
On deadline or SIGINT the client stops sending, lets in-flight turns abort, writes
`turns.jsonl`, `sessions.jsonl` and `summary.json`, and exits nonzero (1). Those outputs
carry `metrics_status=ABORTED` and the stop reason.

With `--natural-length` the client also streams `answers.jsonl.gz`: one JSON row per
attempted turn with `session_id`, `session_index`, `traj_id`, `turn`, `message_index`,
`answer_text`, `reasoning_text`, `tool_calls`, `finish_reason`, `max_tokens`, `cap_hit`,
`completion_tokens`, `reasoning_tokens` and `capture_complete`. Rows are written under a
lock and flushed per turn; the archive contains no request headers, so the API key
cannot appear in it.

In natural-length mode a turn with `finish_reason=length` is a cap hit
(`cap_hit=true`). Each session records `cap_hit_turns` and `degenerate`; `summary.json`
adds `cap_hit_turns`, `cap_hit_sessions`, `degenerate_sessions` and
`degenerate_session_ids`, and the `REPLAY-SESSION` line prints
`cap_hits=N degenerate=<bool>`. A session is `degenerate` when any capped turn reports
reasoning under 10% of its output tokens — the signature of the pilot's repetition
runaway. The scorecard's class-A token ratio drops a capped turn and every later turn
of that session.

## AA-SHAPED output

Each verdict run starts with one line of the form:

```text
AA-SHAPED: replay deviations=temperature=0.6,ignore_eos=true,max_tokens=replay_max_tokens,concurrency=<c>(unpublished),reasoning_effort=high(trace; suite aa=max),output_len=fixed; not AA methodology
```

`AA-SHAPED` means the definitions are AA-like, not an AA measurement. The deviations
are temperature 0.6 by default (the AA reasoning-model profile) instead of AA's per-workload sampling, `ignore_eos` with a fixed
per-turn output length from the trace, an unpublished concurrency, and the trace's
pinned `reasoning_effort=high` instead of the suite's AA profile of `max`.

Reasoning effort: the trace's `input_sha256` values were rendered with
`thinking_mode="thinking"` and `reasoning_effort="high"`. The replay verifies those
rendered prompts, so it must serve high effort. A max-effort replay needs a trace
rebuilt with that effort (or an explicit override that disables the frozen prompt
check); do not compare a high-effort replay to a max-effort AA number.

## Metrics that fall out

Per turn:

| Metric | Definition | Use |
| --- | --- | --- |
| `ttft_ms` | `1000 * (t_first - t_send)` | first-token latency. AA calls the same quantity TTFT, but our sampling, reasoning effort and concurrency differ, so do not call it AA-comparable without those caveats. |
| `end_to_end_ms` | `1000 * (t_last - t_send)` | the user-visible wait to the last token |
| `output_tokens` | `usage.completion_tokens` (= `replay_max_tokens`) | work amount |
| `decode_speed_tok_s` | `(output_tokens - 1) / (t_last - t_first)` | **ours:** decode-only, excludes TTFT. AA output speed includes TTFT and uses the full request duration. |
| `first_chunk_tokens` | token count in the first streamed chunk | if it is not 1, use `(output_tokens - first_chunk_tokens) / (t_last - t_first)`; do not assume one token per chunk |
| `inclusive_speed_tok_s` | `output_tokens / (t_last - t_send)` | user-perceived speed to the last token; the session speed below uses stream end |
| `cached_tokens` | `usage.prompt_tokens_details.cached_tokens` | provider-reported cache hit; `None` when absent |
| `uncached_tokens` | `prompt_tokens - cached_tokens` | prefill actually computed, from usage |
| `new_input_tokens` | `input_tokens - prefix_shared_tokens` | trace-side upper bound on reuse |

Report TTFT for turn 1 separately from turns 2..K. Turn 1 pays the session's cold
prefill; averaging it with cache-warm later turns hides both effects. The cache hit
rate is the share of cacheable input tokens served from the prompt cache, as reported
by the provider: `sum(cached_tokens) / sum(prompt_tokens)` over the session. It is
`None` when any turn omits `cached_tokens`; never fill the gap with the trace's
`prefix_shared_tokens`.

Per session:

| Metric | Definition |
| --- | --- |
| `wall_s` | sum of `request_s` (`t_send` to stream end) over every attempted turn, valid or failed |
| `output_tokens` | sum of `usage.completion_tokens` over attempted turns |
| `scored_output_tokens` | sum over valid turns; failed turns contribute zero |
| `output_speed_tok_s` | `scored_output_tokens / wall_s` for a valid session; **0** if any turn failed (AA counts the session as one request) |
| `prompt_tokens`, `cached_input_tokens`, `uncached_input_tokens` | from usage; uncached is `None` if any turn omits usage or cached tokens |
| `cache_hit_fraction` | `cached_input_tokens / prompt_tokens`, or `None` |
| `cost_usd` | reported usage priced with the profile; see below |
| `cost_status`, `cost_assumptions` | `MEASURED`, `UPPER_BOUND` or `PARTIAL`, with the exact assumption labels |
| `ok`, `endpoint_failure` | AA's session-as-one-request success and endpoint-failure flags |
| `answered_requests`, `answered_output_tokens`, `answering_time_s`, `answering_speed_tok_s` | failed sessions count only answered requests; `answering_time_s` excludes unanswered turns |
| `started_at`, `ended_at` | session start and end monotonic timestamps; `summary.json` reports their span as `wall_clock_s` and `node_throughput_tok_s` = scored output / wall clock |
| `turns_attempted`, `turns_total`, `skipped_turns` | closed-loop stops after a failed turn; open loop attempts every turn |

Time per session is measured, not `tokens / headline speed`: `wall_s` uses the full
request duration from send to stream end for every attempted turn, so it includes every
TTFT, inter-token gap, the final usage chunk and failed turns' request time, but excludes
client-side think-time. Aggregating sessions uses the median and p90 over sessions;
aggregating turns uses the median over turns, with turn-1 and later turns kept separate.

Cost uses the suite price profile `deepseek-v4.1-flash-1017` by default: $0.30 input,
$0.006 cached input, $1.20 output per Mtok. Cache-write price is `UNKNOWN` and is not
charged. Every session is in the cost denominator: reported usage is summed even when a
session fails, a failed turn with no usage is priced at **$0** (`missing_usage_priced_at_0`),
and a turn that reports prompt/output usage but no cached tokens is priced at the input
rate as an **upper bound** (`missing_cached_tokens_priced_at_input`). `cost_usd` is never
`None` when a profile is set; `UNPRICED` is printed when every price is zero. The run
reports the mean over **all sessions** as well as p50/p90, and labels any partial or
upper-bound cost. Cost per task is cost per session, because one session is the replayed
task.

## What this does and does not match

- **AA comparison.** AA's time per task is `tokens per task / output speed`, with output
  speed averaged over single requests and multi-turn agentic workloads. Our corpus facts
  are per-session output lengths; the replay design produces the speed terms. These
  sessions have a median of roughly 2.2k recorded output tokens; the 59k figure often
  quoted is the AA **Intelligence Index v5 median output tokens per task across the
  whole index**, not an agentic-task number (see `PLAN.md`). A time-per-session from
  this corpus is therefore not an AA time-per-task and must not be published as one.
  Report the speed terms and the measured session time separately, labelled with the
  trace SHA.
- **Content.** `ignore_eos` fixes the number of tokens, not their content. Closed-loop
  replay sends the model's own replies into the next turn, but it still does not
  reproduce the recorded conversation or task success. The speed replay uses the full
  recorded output length; the existing acceptance replay caps each turn at 1024 tokens
  (`acceptance_max_tokens`), which changes the work amount and must not be mixed with
  these traces without saying so.
- **Cache.** In closed loop the realized cache hit is exactly what the provider reports
  in usage; the client does not infer it from the trace. In open loop
  `prefix_shared_tokens` is only an upper bound on reuse: it assumes the previous
  prefix is resident and not evicted, and it excludes the previous turn's generated
  output (which a replay cannot know in advance).
- **Population.** The corpus is length-stratified and has 15 single-turn sessions. It is
  not a traffic-frequency sample, so report per-band results rather than one pooled
  headline.
- **Safety.** The corpus contains recorded shell commands. Never execute them; only send
  the recorded text to a model endpoint.

## Closed-loop limitation and the AA multi-turn figure

The trace histories are plain `user`/`assistant` text: there is no `tool` role
and no `tool_call_id`, so replacing the recorded assistant message cannot leave
a dangling tool call. But the trace's next user message is an OBSERVATION
written in response to the **recorded** assistant turn, not to the model's
actual reply. Closed loop appends the server's reply and then that recorded user
message. The session therefore measures serving behaviour on a real growing
prefix — the model's own output is cached and its prefix is reused — but it is
**not a faithful agent trajectory**: the observation no longer answers what the
model just said, and each turn's output length is the model's, not the trace's.

For the AA multi-turn speed figure, the GPU plan should use **closed loop with
`max_tokens=replay_max_tokens` and `ignore_eos=true`**. The prefix is real, so
the provider's `cached_tokens` is meaningful; fixing each turn's output length
to the recorded length keeps the work per turn comparable across stacks and
repeats. The generated text is still the model's, not the trace's. Open loop
remains the conservative control: every input is frozen to the trace, but the
cache hit is a lower bound because the model's own replies never enter the next
request. Neither mode is a faithful SWE-smith task replay, and neither should be
published as one.

## MODEL: full-replay wall time on the served 4×H200 stack

**This is a MODEL, not a measurement.** It combines the trace's token totals with rates
measured in other runs on the same 4×H200 SXM serving stack. No replay has been run
against a GPU yet.

| Input | Value | Source |
| --- | ---: | --- |
| New input tokens, perfect prefix reuse | 8,159,073 | `agentic-traces.md` (88.2% reuse) |
| Input tokens, no reuse | 69,036,456 | `agentic-traces.md` (all turns) |
| Output tokens | 283,500 | `agentic-traces.md` (recorded output) |
| Turns / sessions | 862 / 93 | `agentic-traces.md` |
| Prefill rate | 17,820 computed tokens/s | MEASURED, `superinfer/reports/h200-back-half-serving-2026-10-29.md`: 36.12 s / 643,666 computed tokens, baseline server metrics |
| Decode rate | 606.4 output tokens/s | MEASURED, `superinfer/reports/b-base-ks1-2026-11-07.md`: rk5 decode 1.649 ms/token, TTFT excluded |
| Prefill scale at c=8 | 1.61× | MEASURED ratio, `docs/reports/sweep-1k-10k-100k.md`: 100K-c1 TTFT p50 2,076.85 ms vs 100K-c8 10,340.69 ms → (8/10.34069)/(1/2.07685) |
| Decode scale at c=8 | 1.28× | same table: 100K-c8 98.61 vs 100K-c1 76.82 aggregate output tok/s |
| Host overhead | 0.05 s/turn | ASSUMPTION, the same overhead used by the real-load selection |

Formula, with `f(1) = 1`:

```text
wall(c) = P / (R_prefill * f_prefill(c)) + O / (R_decode * f_decode(c)) + N * H / c
GPU-hours = wall * 4
```

| Case | Wall at c=1 | GPU-h at c=1 | Wall at c=8 | GPU-h at c=8 |
| --- | ---: | ---: | ---: | ---: |
| Perfect prefix reuse (P = 8.16M) | 16.1 min | 1.08 | 10.9 min | 0.73 |
| No prefix reuse (P = 69.0M) | 73.1 min | 4.87 | 46.4 min | 3.09 |

At c=1 with perfect reuse the components are prefill 7.6 min, decode 7.8 min and host
overhead 0.7 min; at c=8 they are 4.7, 6.1 and 0.1 min. Use the reuse row as the
expected case and the no-reuse row as the conservative SXM session-budget bound.

Caveats: the two rates come from different runs and prompt mixes (back-half serving for
prefill, the rk5 real160 arm for decode); the c=8 factors are borrowed from the 100K
sweep cells and the output ratio includes TTFT and prefill, so c=8 is a throughput
bound, not a schedule. The 93 sessions range from 1 to 31 turns and 33 to 13,249 output
tokens, so the makespan at c=8 may be set by the longest session. Server
startup/compilation and the CPU-only verification pass are excluded.

The plan is closed loop (see above). The input totals in this table are the recorded
trace prefixes, so actual closed-loop input can differ slightly when the model's
replies re-tokenize differently from the recorded assistant text; `max_tokens` and
`ignore_eos` keep the per-turn output work fixed.
