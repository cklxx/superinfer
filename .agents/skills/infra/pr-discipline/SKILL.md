---
name: pr-discipline
description: "Use before this work becomes a pull request, or when a session refuses to open one. Decides what must hold first and who signs for it."
version: 1.0.0
---

# Look at the mutant log, not the unit log: `4 passed` beside `4 failed` is the only evidence the test bites ← MEASURED

`AGENTS.md` forbids pure code-agent PRs → a human submitter must understand and defend every changed line ← the repo's own policy, `AGENTS.md` §1.
A session asked to "open a PR for each" → parks on that policy question and asks for a reviewer ← MEASURED.
Owner has already said 「你来做」 ? the owner IS the reviewer: write the PRs, keep every artefact CPU-only with a verdict line, label every number MEASURED or MODEL : do not spend turns negotiating policy with the session.

The description must carry: why this is not duplicating an open PR, the test commands and their results, model-eval results when output or serving changes, and a statement that AI assistance was used.
Duplicate-work check before proposing: `gh pr list --repo vllm-project/vllm --state open --search "<area keywords>"`.
One-off tiny edits → refused as busywork unless bundled with substantive work.
`pr-checklist` must run before opening or re-requesting review ← `AGENTS.md` §1.

## Trap

The passing unit log reads as a green gate → a merge is not a pass: run the gate and read the tail line.
"Some numbers came out" passes a broken harness → the correctness pack is proven by its mutant log FAILING, not by its unit log passing; the pair is `unit.log` beside `unit_mutant.log` ← MEASURED(4 passed beside 4 failed).
Only the passing half pulled → name the missing half; do not call it green.

## Boundary

No human who will read every changed line → do not open the PR.
An offline gate for a GPU question ships with a verdict line, an exit code, and a test that mutates the implementation and requires the gate to go red; without the mutant it is not a gate.
A test count without the path that produced it → not a count.

## Depth

why a test count needs its path, and reviewing stacked agent PRs as a set: `references/reviewing-a-set-of-agent-prs.md`
