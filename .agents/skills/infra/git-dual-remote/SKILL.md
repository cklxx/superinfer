---
name: git-dual-remote
description: "Use when pushing superinfer work, or when asked whether the code is on main. Decides what counts as proof that a push and a merge happened."
version: 1.0.0
---

# Look at `git ls-remote <remote> refs/heads/<branch>` against local `rev-parse`: `push -q` prints nothing on success and nothing on a queued failure

`origin` = `git@github.com:cklxx/superinfer.git`; `amd` = `git@github.com:metalopscloud/superinfer.git` (the organisation); `upstream` = `https://github.com/deepseek-ai/DeepInfer.git` — read-only, never pushed.
"Double push" → always `origin` and `amd`.
A branch push does not send tags → `git push --tags <remote>` per remote when the tree carries archive tags.
`! [rejected] main -> main (non-fast-forward)` → a rebase, not a force: `git pull --rebase -q origin main`, then push both.

## Trap

`git push -q` returning silence reads as success → it prints nothing on a queued failure too; the remote SHA is the proof.
Both pushes answering `Everything up-to-date` → another session pushed first; report `rev-parse --short` for `main`, `origin/main`, `amd/main` with ahead/behind counts instead of implying a push happened.
A clean double push says nothing about main → MEASURED **0** commits on main in 11 hours against **11** on other branches and **92** branches ahead: everything pushed, none of it on main.

## Boundary

`ahead > 0` on the branch you call done → not on main; answer with the three counts, not "pushed".
This work is about to become a PR ? infra/pr-discipline : stay.

## Depth

the Mac's `gh` route, HTTP/2 retries, and the heredoc that survives fish: `references/pushing-from-the-mac-and-remote-heredocs.md`
the three counts that answer 「代码都在 main 分支吗」: `references/pushed-is-not-merged.md`
