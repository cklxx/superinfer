# Architecture page brief — one o55 session, one self-contained HTML page

Repo `~/projects/superinfer`, work from `main`. You are the architecture agent for this round: you
write one page and one review. You do not refactor code.

## Owner's ask, in his words

「画一个完整的整体的架构图…单网页的形式…完全讲清楚，从全局式层次的视角看，以及分各个局部的视角看，
分别的那个规划是什么。然后，也让他看一下那 API 啊，有没有什么多的，或者说重复的，或者说越界的。」

## Deliverable 1 — `docs/site/index.html`

One file. Self-contained: inline CSS, inline SVG or CSS-drawn diagrams, no CDN, no external font, no
JS framework. It must open correctly with no network.

Reader: the owner, who has dyslexia. Rules for the page:

- One idea per block. Short lines. Blank space between blocks.
- Every diagram label is a real path or a real symbol from this repo, not a generic box name.
- Numbers on the page come from real commands; run them and paste the count (tests, routes, files,
  kernel rows, stubs). No invented figures.
- No dark-background-only design: support both a light default and a `prefers-color-scheme: dark`
  variant.

Sections the page must carry, in this order:

1. **Global layered view.** One diagram, top to bottom: client → HTTP routes → protocol
   conversions → tokenizer/manager → router & balance → engine seam (`Engine`) → adapter/IPC →
   DeepInfer engine → kernel layer (`deepinfer/kernels.toml`) → hardware. Each layer shows its
   real entry symbol and its file path, plus the direction data flows (request, KV, cancel).
2. **The contract in one table.** The `Engine` protocol methods, who calls them, and what a
   non-DeepInfer implementation must do (this is why MPK and the stub both fit).
3. **Local view per layer.** One small diagram each for: server routes, text pipeline, scheduler /
   router, PD (prefill/decode/KV transfer), kernel resolution (three axes → kernel table),
   observability. Each diagram names the file that implements it and the test file that pins it.
4. **The three axes.** `Precision` / `KernelSet` / `CacheFormat`, what each may read, and how
   `platform × family × checkpoint` resolves to one row of `deepinfer/kernels.toml`.
5. **What runs where.** What a CPU-only laptop can prove, what the local SM89 box can prove, what
   only an H200 can prove — with the exact command for each.
6. **API audit** (see Deliverable 2) — the table goes on the page, findings summarized.

## Deliverable 2 — `docs/reports/api-review.md`

Audit the eight external routes in `docs/openapi.yaml` against the frozen contract in
`docs/api.md` and `docs/internal-api.md`. For every route answer three questions with a verdict:

1. **Is it necessary?** What breaks if it is deleted?
2. **Is it duplicated?** Name the other route or the internal call that already does this job.
3. **Does it cross a boundary?** Does it expose engine internals (KV block ids, worker pids,
   scheduler state), or let a client do something that belongs to the operator?

Known candidates to judge explicitly, with a recommendation of keep / merge / remove / move:

- `POST /generate` (native) vs `POST /v1/completions` (OpenAI-shaped).
- `POST /cache/flush` — is global cache flushing a client's business or an operator's?
- `GET /server_info` — how much internal state leaks, and should it be two routes?
- `POST /requests/{request_id}/abort` — should abort be a sub-resource of the request rather than a
  top-level command with an id in the path?
- `GET /v1/models` — one model per instance today; does the shape survive a router in front?
- `GET /health` — liveness only, or does it need a readiness split?

Every recommendation carries the reason in one line and, if it changes the contract, the
`docs/CHANGE-REQUESTS.md` entry it needs.

## Constraints

- Do not change the route table or any source file in this round. The audit is advice.
- `scripts/gate.sh` must still be green when you finish, because you only add docs.
- Commit both deliverables on `main`. The page must be readable at 1200 px width without
  horizontal scrolling.

## Report

`docs/reports/arch-page.md`: the sections built, the commands you ran for the numbers, the API audit
verdict counts (keep / merge / remove / move), and the one place where the architecture does not fit
its own layers cleanly.
