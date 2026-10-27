# Audit how much code we added, what it does, and what does not belong

You are the auditor. kailun's question is literal: 「看一下我们新增的代码有多少做了什么有什么非目标的代码」. Answer it with
numbers, not adjectives.

Work in this worktree, branch `codex-audit`. Read only — do not fix things; write findings.

## Scope

Everything this project added on top of upstream DeepInfer. Establish the baseline first, then measure:

```
git log --oneline --reverse | head -1                 # first commit of the fork
git log --oneline 5066503..HEAD                       # the W4A8 / MPK push
git diff --stat <baseline>..HEAD
```

Use `pygount` or `git diff --numstat` for the numbers: added lines, deleted lines, files, and split them by area
(`superinfer/mpk/`, `superinfer/engine/`, `superinfer/server/`, `deepinfer/`, `scripts/`, `tests/`, `third_party/`,
`docs/`).

## The three questions

1. **How much**: added/deleted lines per area, with the test-to-code ratio. One table.
2. **What it does**: one line per module that carries real logic — its job and the one caller that needs it. Group the
   rest as "scaffolding" with a count.
3. **What is not on the goal**: the goal is *DeepSeek-V4.1-Flash running on MPK with W4A8 weights, single card then eight
   cards, with DSpark as the scheduled-verification mode*. Flag code that serves none of those, with file:line and the
   number that makes it non-goal (no caller, no test, only used by a doc, duplicate of another module).

Known suspects to confirm or dismiss with evidence, not opinion:

- `scripts/check-mirage-packed.py`, `scripts/convert-w4a8.py` (the release is already W4A8: `0 requantised groups`),
  `scripts/bench_eight_w4a8.py`'s copy mode, `superinfer/mpk/builders/kv_reuse.py`,
  `superinfer/mpk/builders/engram_subset.py`, the spec-mode fields in `single_card.report_metrics`.
- Anything under `scripts/` that only prints numbers for a document and is not used by a verdict.

## Deliverable

`docs/reports/code-audit-2026-10-27.md`, at most 120 lines:

- the table from (1), with the baseline commit hash it was measured from;
- the module list from (2);
- the non-goal list from (3), each with file:line, the disqualifying number, and a one-word verdict
  (delete / move / keep-with-reason);
- a final line `AUDIT: <n> added lines, <m> non-goal lines (x%), <k> modules not on the goal`.

Every number must come from a command you ran; put the command next to the table.
