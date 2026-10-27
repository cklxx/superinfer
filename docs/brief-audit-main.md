# Audit: does the merged code hold the line, or did the workers leave junk behind?

You are the reviewer. main is the branch under review; you do not commit to it. Work in this worktree on
branch `audit-main`, and commit only the audit report (`docs/reports/audit-main-<date>.md`) plus small
fixes you are certain about, each on its own branch.

## Why this exists

kailun's words: 「审核下代码是否边界清晰没有多余的东西，没有额外写一些跟主线不相关的辅助函数等，GPT 喜欢
产出无用的垃圾」. Two AI workers (o55 and Codex) wrote a large amount of code in one day. Your job is to find
what does not belong, not to praise what does.

## Scope

Everything merged into main today, from `5066503` (the W4A8 packed-operand merge) to HEAD. Start with
`git log --oneline 5066503..HEAD` and `git diff --stat 5066503..HEAD`, then read the diff of every file that
touches `superinfer/`, `scripts/`, or `tests/`.

## What counts as junk (be strict, with a number per finding)

1. **A public symbol nobody calls.** For every new `def`/`class` in `superinfer/`, grep the whole repo for
   callers outside its own module and its own test. No caller and no test → dead. Count them.
2. **A second implementation of something that already exists.** The day already produced one: `FusedLoader`
   vs `PlanWeightBuffers` for the same defect-1 fix. Look for the same pattern elsewhere (weight loading,
   the step poller, timing, the fixture writer, the REPORT schema).
3. **Analysis scaffolding inside the library.** A module whose only consumer is its own test and whose job is
   to print numbers for a document belongs in `scripts/` or outside the repo, not in `superinfer/`.
4. **Test-only helpers promoted to production modules**, and production helpers duplicated in tests.
5. **Docstring claims the code contradicts.** Pick the five strongest claims in today's `docs/reports/*.md`
   (numbers, file:line citations) and check them against the code. Report mismatches with both sides.
6. **Boundary bleed.** The engine seam, the adapter, and the builders each own something specific
   (`docs/convergence.md`, `docs/interface-surface.yaml`). Name any file that now reaches across a boundary
   it did not before.

## Deliverables

- `docs/reports/audit-main-<date>.md`: findings grouped by the six categories, each with file:line, the
  number that makes it a finding (callers found, lines duplicated, bytes claimed vs measured), and a
  one-line verdict: keep / move / delete / fix-doc.
- A short "no finding" list for the areas you checked and found clean, so the absence is recorded too.
- If you find something you are certain is junk, delete it on its own branch `audit-cuts-<n>` with the
  tests still green, and say so in the report.

## Rules

- `export TMPDIR=/data/tmp` in every command. No GPU rental.
- Do not reformat code. Do not rename for taste. Only boundaries, duplication, dead code, and false claims.
- Do not touch `superinfer/mpk/adapters/mirage/runtime/` (pinned upstream).
- Every verdict carries a command in the document that reproduces it.
