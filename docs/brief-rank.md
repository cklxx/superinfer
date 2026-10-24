# Worker brief — RANK: best-per-role kernel ranking for SM90, with evidence

Repo `~/projects/superinfer`, worktree cut from `main`. Documentation only; no code changes.

Read `docs/kernel-lab-brief` material in `docs/brief-kernel-lab.md` (deliverable 2), `docs/kernels.md`,
`deepinfer/kernels.toml`, `docs/research/research-sm90-opts.md`, `docs/research/research-glm53.md`,
`docs/research/research-kimi-k3.md`.

## Your job

Write `docs/kernels-ranking.md`. One row per role in `deepinfer/kernels.toml`, today's SM90 choice,
the best known SM90 implementation, its source repo + path + commit, a delta class, and what it would
take. Rules:

- "better" needs a published number or a first-principles bound and a source URL.
- "not-ported" needs the file that proves the absence (e.g. no `sm90/` directory at that symbol).
- Order the work: attention and absorb_einsum first (both are plain-torch today), then moe, then the
  indexer roles.
- For every role, answer one extra question: **can this be called from Python without editing the
  kernel library?** yes / needs a vendored adapter / needs a new kernel.

Then add `docs/kernels-selection.md`: for each role with more than one viable option, the ordered
options and the call facts (`M`, batch, context, EP size) that should pick between them, in the
`when:` schema the table already supports. Name any fact that no caller produces today.

## Acceptance

```sh
scripts/gate.sh
```

plus a check that every role in `kernels.toml` appears exactly once in the ranking:
`python - <<'PY' ... PY` — write that check as `tests/server/kernels/test_ranking.py` so it stays true.

## Report

`docs/reports/kernels-ranking.md`: row counts by delta class (equal / better / not-ported), the
number of roles callable from Python as-is, and the single highest-value port with its LOC estimate.
