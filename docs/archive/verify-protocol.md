# Verification protocol — how every claim in docs/okr.md is proven

You are an independent verifier. You do not fix code. You run things, read code, and write one
report. A claim is proven only by a command you ran in this worktree on this machine plus its real
output, pasted verbatim.

## Evidence bar (all four, for every item you grade)

1. **Code completeness.** For the paths that item owns, list every remaining gap:
   `grep -rn "NotImplementedError\|TODO\|FIXME" <paths>`. Also count public symbols with empty or
   trivially-stub bodies. A `NotImplementedError("group X")` anywhere is an automatic 部分 or
   未开始, never 完成.
2. **Tests actually ran here.** Run the item's acceptance command yourself. Paste the last 3 lines.
   Report the exact pass/skip/fail counts. Do not quote a number from `docs/reports/`.
3. **Public API end to end.** For anything that serves HTTP, start the server yourself on a free
   port (`--engine stub` when no GPU is needed), then call every route with a real request:
   GET /health, GET /server_info, GET /v1/models, POST /generate, POST /v1/completions,
   POST /v1/chat/completions, POST /requests/{id}/abort, POST /cache/flush.
   For each: the status code, whether it streamed, and one line of body. Also call two negative
   cases and record the exact error code. Paste the raw curl output.
4. **Freshness.** `git rev-parse --short HEAD` and `git status --short` at the start and end. If the
   tree is dirty, say so.

## Grading

- **完成**: all four hold, zero stubs in owned paths, every acceptance command green here.
- **部分**: it runs but something in the four is missing — name it in one line.
- **未开始**: no working path, or the acceptance command needs hardware this machine does not have.

Never upgrade a grade because a document says so. A `@pytest.mark.gpu` skipped test is not evidence
of anything on a machine with no H200: call it unverified.

## Report

`docs/verify/<ID>.md`, English, in this shape:

```
# Verify <ID> — <name>
HEAD: <hash>   dirty: <yes/no>
## Claimed status in docs/okr.md
## What I ran            (command + real output tail, one block per command)
## Code completeness     (gap list with file:line, counts)
## Public API check      (only for serving items: route table with status codes)
## Verdict: 完成 / 部分 / 未开始
## Why not higher       (the single blocking fact)
## Proof index           (the commands a reader can rerun, in order)
```

Commit the report on your branch. Change no source file.
