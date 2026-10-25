# Audit brief — PD separation and logging sufficiency

Repo: `~/projects/superinfer`, `main` at `2cd5b51`. Read-only audit: you write one report file and
change no code.

## Questions the owner asked

「PD 是否分离清楚」 and 「log 是否够用」.

## Part 1 — PD separation

1. Map what exists: `superinfer/disagg/transfer.py`, `orchestrate.py`, the PD role hooks in
   `superinfer/engine/deepinfer_adapter.py`, and the `DisaggSpec`/`KVLayout` seam. For each, say
   whether it is real transport, an in-process simulation, or an interface with no implementation.
2. Answer directly: is prefill and decode separated as two processes that could run on two nodes
   today? What exactly prevents it, file:line and function name.
3. The KV handoff: what is transferred, in what layout, who owns the room, what happens on abort or
   timeout, and whether the layout can carry per-request first-token metadata. Name the change
   request that already flags the gap (`docs/CHANGE-REQUESTS.md`) and say whether it is sufficient.
4. Failure modes that are untested: partial transfer, decode dies mid-stream, duplicate room id,
   version skew between prefill and decode instances. For each, whether a test exists.
5. A verdict: 分离程度 as a table of the five requirements (separate processes, wire protocol,
   KV layout, room lifecycle, failure handling) with 有/无/半 per row and a file:line.

## Part 2 — logging

1. Today: `grep -rn "logging" superinfer/` returns 0. Confirm and state it plainly.
2. What a serving layer must log to be operable, at minimum: request id and its lifecycle stages,
   queue/prefill/decode time split, tokens in and out, KV/prefix reuse, batch size, error code and
   the request's fate, plus per-instance health. For each, say which field already exists on
   `EngineInfo`, `TokenDelta`, `GenerateChunk` or nowhere.
3. Propose the smallest structured schema that covers those, as a table: field, type, where it is
   produced (file:line of the seam), and whether DeepInfer can supply it today.
4. Say where logging must not go: inside the per-token hot path, inside the scheduler loop, in the
   engine worker's device thread. Give the reason in one line each.
5. A verdict: how many numbers a single request must emit to be debuggable, and which of them
   superinfer cannot produce yet.

## Output

`docs/reviews/pd-logging.md` in this worktree, English, tables, every claim with file:line. Commit
it on your branch.
