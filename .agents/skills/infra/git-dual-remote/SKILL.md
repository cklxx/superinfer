---
name: git-dual-remote
description: "Use when pushing superinfer work, or when asked whether the code is on main. Decides what counts as proof that a push and a merge happened."
version: 1.0.0
---

# Two remotes carry every commit, and three hashes report it

`origin` = `git@github.com:cklxx/superinfer.git`
`amd` = `git@github.com:metalopscloud/superinfer.git` (the organisation)
`upstream` = `https://github.com/deepseek-ai/DeepInfer.git` — read-only, never pushed
"double push" → always `origin` and `amd`
a branch push does not send tags → `git push --tags <remote>` per remote when the tree carries archive tags

## A push is proved by the remote, not by silence

`git push -q` prints nothing on success and nothing on a queued failure
`git ls-remote origin refs/heads/<branch>` returning your SHA → the proof
both pushes answering `Everything up-to-date` → the other session pushed first; report `rev-parse --short` for `main`, `origin/main`, `amd/main` with ahead/behind counts instead of implying a push happened
`! [rejected] main -> main (non-fast-forward)` → a rebase, not a force: `git pull --rebase -q origin main`, then push both

## Route

this work is about to become a PR ? infra/pr-discipline : stay

## Depth

the Mac's `gh` route, HTTP/2 retries, and the heredoc that survives fish: `references/pushing-from-the-mac-and-remote-heredocs.md`
the three counts that answer 「代码都在 main 分支吗」: `references/pushed-is-not-merged.md`
