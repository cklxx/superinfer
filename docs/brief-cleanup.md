# Brief — clean the repository and the machine (worker CLEANUP)

The owner wants the tree spotless before the rental: 「开个worker 都清理干净 我有洁癖」. Delete and consolidate; do not
refactor behaviour. Anything that still explains a live decision stays; anything that only records a finished round goes
to one archive dir.

Do this, in order, and commit per section:

**1. Git hygiene**

- Delete every local branch that is already merged into `main`, and every branch whose work is superseded. Target: only
  `main` plus at most one working branch remains. Print the count before and after.
- Remove every worktree except the main checkout (`git worktree list`, then `git worktree remove --force`). Confirm the
  list afterwards has one entry.
- `git gc --prune=now` once at the end. Print `.git` size before and after.

**2. Files we do not read**

- Repo root: nothing but the project itself. Move every loose `*.md` that is not `README.md`, `NOTICE`, `LICENSE`,
  `CHANGELOG.md` or a policy file into `docs/`.
- Delete `__pycache__`, `.pytest_cache`, stray `*.log`, `*.orig`, `*.rej`, editor droppings. Add them to `.gitignore` if
  a pattern is missing.
- Look for files with no referent: a python module or script that nothing imports and no doc names. Print each candidate
  with the command you used to prove it is unowned, then delete it. Do not delete `scripts/gate.sh`, `scripts/boot-*`,
  `scripts/launch-*`, `scripts/fetch-*` (if present) or anything under `superinfer/mpk/runtime/`.

**3. Docs consolidation**

- Create `docs/archive/` and move every one-off brief (`docs/brief-*.md`) and every report whose round is closed
  (`docs/reports/*.md`) into it, keeping filenames. `docs/` at the top level then holds only: `okr.md`, `vocabulary.md`,
  `testing-policy.md`, `vllm-seam.md`, `boot-plan.md`, `boot-execution.md`, `mpk-v41-run.md`, `internal-api.md`,
  `api.md`, `server-architecture.md`, `experiments.md`, `CHANGE-REQUESTS.md`.
- Write `docs/README.md`: one line per remaining doc saying what it decides and who reads it. No table of contents
  beyond that, no history.
- Grep the tree for `third_party`, `mirage_mpk`, `draft群`, `TODO(research)` and fix or archive each hit. The only allowed
  remainders are inside `superinfer/mpk/runtime/` headers.


**Exception — keep these alive**

- Do not remove the worktree `/home/ckl/projects/superinfer-wt/V41LEAD` nor the branch `node-rehearsal`; the lead is
  actively writing the boot sheet there. Remove everything else.
- Do not remove the worktree `/home/ckl/projects/superinfer-wt/CLEANUP` itself.

**4. Prove it is clean**

```sh
git worktree list | wc -l          # 1
git branch | wc -l                 # 1 or 2
git status --porcelain | wc -l     # 0
ls *.md 2>/dev/null | wc -l        # small, and each named in docs/README.md
.venv/bin/python -m pytest -q tests  # green, count unchanged
bash scripts/gate.sh               # green
```

Rules: no behaviour change, no test deleted, no file moved out of `superinfer/`'s import path without updating imports.
Commit small, message states the count removed. Branch `cleanup`. Do not push, do not merge.
