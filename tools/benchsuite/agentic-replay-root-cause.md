# Agentic replay: root cause notes

**Resolved in `0843e46f5`** (on top of the initial closed-loop work in
`e19b0632b`/`12b572fd2`/`2ab516df9`).

Short notes on the gaps found while adding closed-loop replay. Line numbers are
for `tools/benchsuite/replay_traces.py` at `c6a7d08e4` (the branch base).

## Open loop only

- `replay_session` sends `messages[:turn["message_index"]]`
  (`replay_traces.py:266-275`), so every turn replays the recorded prefix. The
  model's own assistant output never enters the next request, and the realized
  cache hit is a lower bound on what a real session would get.
- `stream_turn` consumes the SSE deltas only to timestamp the first and last
  token (`replay_traces.py:220-227`). It discards `delta.content`, so a
  closed-loop client cannot append the server's actual assistant message.
- There is no `--mode` switch (`replay_traces.py:561-581`); open loop is the only
  behavior.

## Cache and cost

- `prompt_tokens_details.cached_tokens` is extracted correctly, including
  `None` when absent (`replay_traces.py:237-243`), and stored per turn
  (`replay_traces.py:317-330`).
- But there is no per-session cumulative cached/uncached input accounting and no
  cost. `summarize` only divides total cached by total prompt over valid turns
  (`replay_traces.py:450-462`). There are no pricing arguments
  (`replay_traces.py:561-581`) and no cost fields in the summary.

## Failure semantics

- A failed turn is recorded and the session continues (`replay_traces.py:277-306`),
  which is fine for open loop but cannot build a closed-loop history.
- `_turn_valid` marks a turn invalid on any error, missing usage, shape miss,
  prompt mismatch, or missing TTFT (`replay_traces.py:354-362`).
- `summarize` restricts speed/wall metrics to valid sessions
  (`replay_traces.py:393-394`, `428-436`) and suppresses every aggregate if
  anything failed (`replay_traces.py:424-426`). This contradicts AA v3: failed
  turns count as zero speed and stay in the denominator; a session with any
  failed turn is a failed session.

## Timeouts, deadline and signals

- `urllib.request.urlopen(..., timeout=timeout_s)` (`replay_traces.py:206`) is a
  socket timeout, not a request deadline. A server that trickles bytes can keep
  a turn alive past `--timeout`.
- There is no whole-run `--deadline-min` and no SIGINT handler
  (`replay_traces.py:560-581`).
- Outputs are written only after every future completes (`replay_traces.py:626-670`);
  `write_outputs` (`replay_traces.py:545-557`) is never reached on interruption.
- 429s are caught as a generic `HTTPError` (`replay_traces.py:228-234`) with no
  status or error kind, so they cannot be reported distinctly.

## Prompt sets

- The AA performance cells still use `random`. `vllm bench serve` custom
  datasets require a JSONL file (`.jsonl`, not `.gz`) with `prompt`, optional
  `output_tokens`, and `--skip-chat-template` to avoid reshaping the text
  (`vllm/benchmarks/datasets/datasets.py:2425-2548`). There is no fixed,
  deterministic 1K/10K/100K-token prompt set in `tools/benchsuite/data/`.
