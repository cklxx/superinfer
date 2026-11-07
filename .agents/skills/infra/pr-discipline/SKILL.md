---
name: pr-discipline
description: "Use before this work becomes a pull request, or when a session refuses to open one. Decides what must hold first and who signs for it."
version: 1.0.0
---

# The repo refuses a PR the submitter cannot defend

`AGENTS.md` forbids pure code-agent PRs → a human submitter must understand and defend every changed line ← the repo's own policy, `AGENTS.md` §1
a session asked to "open a PR for each" → parks on that policy question and asks for a reviewer ← MEASURED
owner has already said 「你来做」 ? the owner IS the reviewer: write the PRs, keep every artefact CPU-only with a verdict line, label every number MEASURED or MODEL : do not spend turns negotiating policy with the session

the description must carry: why this is not duplicating an open PR, the test commands and their results, model-eval results when output or serving changes, and a statement that AI assistance was used
duplicate-work check before proposing: `gh pr list --repo vllm-project/vllm --state open --search "<area keywords>"`
one-off tiny edits → refused as busywork unless bundled with substantive work
`pr-checklist` must run before opening or re-requesting review ← `AGENTS.md` §1

## A gate earns its place only by failing

gate → the test command that must pass before a merge
a merge is not a pass → run the gate and read the tail line
an offline gate for a GPU question ships with a verdict line, an exit code, and a test that mutates the implementation and requires the gate to go red
otherwise a broken harness passes on "some numbers came out"
a correctness pack is proven by its mutant log FAILING, not by its unit log passing → the pair is `unit.log` beside `unit_mutant.log` ← MEASURED(4 passed beside 4 failed is the evidence the test bites)
only the passing half pulled ? name the missing half : do not call it green

## Depth

why a test count needs its path, and reviewing stacked agent PRs as a set:
`references/reviewing-a-set-of-agent-prs.md`
