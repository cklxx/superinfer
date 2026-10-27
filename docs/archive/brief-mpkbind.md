# Brief — execute the V4.1 GraphPlan on the copied Mirage runtime (worker MPKBIND)

Today `MPKEngine.start()` refuses with "builder has no bind_runtime(); no runtime executes its GraphPlan yet".
`superinfer/mpk/builders/deepseek_v4_1.py` builds a `GraphPlan` (ops, kernel names, shapes, bytes) but nothing runs it,
and `superinfer/mpk/runtime/` holds the copied Mirage runtime (mpk.py, engine/, models/, include/).

Deliver:

1. `bind_runtime(plan, *, runtime_root=None, device="auto", weights=None) -> BoundRuntime` in
   `superinfer/mpk/builders/bind.py`. It turns a GraphPlan into something with two methods:
   `run_decode(token_ids: list[int]) -> list[int]` (greedy, one step) and `metrics() -> dict`.
2. Two implementations behind that one entry: `MirageRuntime` (uses superinfer/mpk/runtime, needs CUDA) and
   `FakeRuntime` (no device: deterministic arithmetic on the plan's shapes, returns token ids derived from the
   input, so the whole serving path can be exercised). `device="auto"` picks Mirage only when a CUDA device and the
   runtime both import; otherwise FakeRuntime, and `metrics()` says which one ran.
3. `superinfer/engine/mpk.py`: call `bind_runtime` in `_create_backend` so `--engine mpk` starts. Keep `step()` and
   `execute_step()` as they are; a refusal may only remain for a missing checkpoint or a missing builder, never for
   "no runtime".
4. Tests, black box, at most three: engine starts with the fake runtime and returns one TokenDelta per request; the
   returned ids are stable across two runs with the same seed; `metrics()` names the runtime that ran.

Rules: no hand-written scheduler, no changes under `superinfer/mpk/runtime/` (that is copied upstream code, header line
intact). Do not edit `deepinfer/`. GPU-only paths are marked and their command recorded in `docs/mpk-v41-run.md`.
Branch `mpk-bind`. Commit small. Do not push, do not merge.
