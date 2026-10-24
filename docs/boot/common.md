# Boot round — common rules for every worker (read first)

Lead brief: `docs/brief-boot.md`. Verifier evidence: `docs/verify/V1.md` … `V4.md`.
Your worktree is your current directory, cut from `main` at the commit named in your brief.
Work only here, on your branch. Commit in small steps. Never push, never merge, never touch
`/home/ckl/projects/superinfer` (the main checkout) or another worktree.

## Environment

- `$PYTHON` is the shared venv (no torch). Use `$PYTHON -m pytest`, and `PYTHON=$PYTHON scripts/gate.sh`.
- CPU torch exists only in `TORCH_PY=/home/ckl/projects/superinfer-wt/SM90/.venv/bin/python`.
  Run it from your worktree root with `-p no:cacheprovider`; it imports this worktree's code.
- Do not install anything. Python 3.12. No GPU work: this machine has an RTX 4070 Ti (SM89), not an H200.
- No network calls from code or tests. The real checkpoint configs are already checked in at
  `tests/server/models/checkpoints/{deepseek_v4_1,glm_5_3,kimi_k3}/config.json` (see the README there).

## Rules

- Own only the paths your brief lists. If you must touch anything else, stop and write one line
  in `docs/CHANGE-REQUESTS.md` explaining why, then work around it.
- `deepinfer/` edits only inside D-19's allowlist (`docs/brief-sm90.md`), unless your brief grants a file.
- Every fix carries a test that fails on the old code. Prove it in a throwaway worktree of the base
  commit (`git worktree add /tmp/<name> <base>`), never with `git stash`: every worktree shares one
  `refs/stash`, and two workers' stashes crossed in this round. Paste the failure line into your report.
- Delete, do not deprecate. No aliases, no dead code, no new `TODO` except `TODO(h200)` naming the
  exact hardware check.
- Never claim hardware behaviour you did not run. Say "unverified on H200" where it applies.
- `scripts/gate.sh` must be green on your branch before you report.

## Report

Write `docs/reports/boot-<NAME>.md` in your worktree and commit it, containing:
1. What you changed, file by file, with line counts (`git diff --stat main`).
2. Every new test by node id, and the stashed-fix failure line for each.
3. `scripts/gate.sh` tail (real output) and any other acceptance command you were given, with exit codes.
4. Anything you could not do, and what exactly it needs.
