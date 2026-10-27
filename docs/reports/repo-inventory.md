# Repository inventory — 2026-10-27

Snapshot before cleanup, against `main` at `36bc44a8784b905718315f83698d3f055fedc874`. Concurrent workers may advance after this snapshot.

## Commands and counting

- `git worktree list --porcelain` — registered worktrees and their HEADs.
- `git -C <path> status -s | wc -l` — tracked/untracked status rows (ignored files excluded).
- `git rev-list --left-right --count <main-snapshot>...<tip>` — behind, ahead; ahead=0 means reachable from main.
- `git show -s --format=%cI <tip>` — last commit date (committer date).
- `du -sh <path>` — directory disk use; symlink targets are not followed.
- `git for-each-ref --format="%(refname:short)" refs/heads` and `git log --oneline <main-snapshot>..<branch>` — local branch inventory and unmerged work.

## Worktrees

| Path | Branch / HEAD | Status rows | Ahead / behind | Last commit date | Disk | Action |
|---|---|---:|---:|---|---:|---|
| `/home/ckl/projects/superinfer` | `main` / `36bc44a` | 0 (clean) | 0 / 0 | 2026-10-27T10:12:19+08:00 | 2.5G | keep: protected active tree |
| `/data/tmp/cx1-reset-removed` | `scratch/cx1-reset-removed` / `29d2a7a` | 0 (clean) | 1 / 79 | 2026-10-26T23:51:06+08:00 | 17M | keep: unmerged HEAD |
| `/data/tmp/lead3-supervisor/review-integration` | `detached` / `b7d3e5f` | 0 (clean) | 1 / 127 | 2026-10-26T19:24:02+08:00 | 20M | keep: unmerged HEAD |
| `/data/tmp/wt-g5py` | `lead3-g5-python` / `3404e23` | 0 (clean) | 8 / 11 | 2026-10-27T09:31:28+08:00 | 17M | keep: unmerged HEAD |
| `/data/tmp/wt-gate` | `gate-diagnostic` / `fe9fd88` | 0 (clean) | 1 / 56 | 2026-10-27T01:50:58+08:00 | 16M | keep: unmerged HEAD |
| `/data/tmp/wt-merge3` | `lead3-main2` / `d830d28` | 0 (clean) | 7 / 11 | 2026-10-27T09:27:57+08:00 | 239M | keep: unmerged HEAD |
| `/data/tmp/wt-o55lead` | `o55-lead` / `64e3ddd` | 0 (clean) | 1 / 0 | 2026-10-27T11:22:53+08:00 | 52M | keep: protected active tree |
| `/data/tmp/wt-o55plan` | `o55-engram` / `ea4519f` | 0 (clean) | 2 / 0 | 2026-10-27T11:22:53+08:00 | 291M | keep: protected active tree |
| `/data/tmp/wt-ready16` | `lead3-ready16` / `d830d28` | 0 (clean) | 7 / 11 | 2026-10-27T09:27:57+08:00 | 262M | keep: unmerged HEAD |
| `/data/tmp/wt-si-clean` | `si-clean` / `36bc44a` | 0 (clean) | 0 / 0 | 2026-10-27T10:12:19+08:00 | 17M | keep: protected active tree |
| `/data/tmp/wt-si-green` | `si-green` / `64e3ddd` | 0 (clean) | 1 / 0 | 2026-10-27T11:22:53+08:00 | 21M | keep: protected active tree |
| `/data/tmp/wt-si-manifest` | `si-manifest` / `36bc44a` | 0 (clean) | 0 / 0 | 2026-10-27T10:12:19+08:00 | 23M | keep: protected active tree |
| `/data/tmp/wt-si-preflight` | `si-preflight` / `36bc44a` | 0 (clean) | 0 / 0 | 2026-10-27T10:12:19+08:00 | 18M | keep: protected active tree |
| `/data/tmp/wt-si-world4` | `si-world4` / `36bc44a` | 0 (clean) | 0 / 0 | 2026-10-27T10:12:19+08:00 | 18M | keep: protected active tree |
| `/home/ckl/projects/superinfer-wt/AUDIT` | `audit-main` / `1f36acc` | 0 (clean) | 1 / 116 | 2026-10-27T11:22:53+08:00 | 17M | keep: unmerged HEAD |
| `/home/ckl/projects/superinfer-wt/CX1` | `cx1-g4-tma-plan-fix` / `4babbbb` | 0 (clean) | 2 / 43 | 2026-10-27T11:22:53+08:00 | 280M | keep: unmerged HEAD |
| `/home/ckl/projects/superinfer-wt/CX2` | `cx2-integrate-main` / `7d129b8` | 0 (clean) | 1 / 62 | 2026-10-27T11:22:53+08:00 | 499M | keep: unmerged HEAD |
| `/home/ckl/projects/superinfer-wt/CX3` | `cx-engram-plan-audit` / `d554ed9` | 0 (clean) | 1 / 71 | 2026-10-27T11:22:54+08:00 | 236M | keep: unmerged HEAD |
| `/home/ckl/projects/superinfer-wt/CX4` | `cx-runpreflight-prior-ef75283` / `00fac89` | 0 (clean) | 1 / 138 | 2026-10-27T11:22:54+08:00 | 17M | keep: unmerged HEAD |

The detached `b7d3e5f` is **not** reachable from main (ahead=1): its unmerged commit is `Merge reviewed Engram refusal and explicit subset run records`. Keep for comparison; do not remove as if merged.

## Local branches

| Branch | Tip | Ahead / behind | Merged into main? | Archive tag |
|---|---|---:|---|---|
| `audit-main` | `1f36acc` | 1 / 116 | no | `archive/audit-main` |
| `cx-engram-plan-audit` | `d554ed9` | 1 / 71 | no | `archive/cx-engram-plan-audit` |
| `cx-runpreflight-prior-ef75283` | `00fac89` | 1 / 138 | no | `archive/cx-runpreflight-prior-ef75283` |
| `cx1-g4-tma-plan-fix` | `4babbbb` | 2 / 43 | no | `archive/cx1-g4-tma-plan-fix` |
| `cx2-integrate-main` | `7d129b8` | 1 / 62 | no | `archive/cx2-integrate-main` |
| `fix/v41-ownership-coverage` | `63987c6` | 1 / 154 | no | `archive/fix/v41-ownership-coverage` |
| `gate-diagnostic` | `fe9fd88` | 1 / 56 | no | `archive/gate-diagnostic` |
| `lead3-g5-python` | `3404e23` | 8 / 11 | no | `archive/lead3-g5-python` |
| `lead3-main2` | `d830d28` | 7 / 11 | no | `archive/lead3-main2` |
| `lead3-ready16` | `d830d28` | 7 / 11 | no | `archive/lead3-ready16` |
| `main` | `36bc44a` | 0 / 0 | yes | none needed |
| `o55-engram` | `ea4519f` | 2 / 0 | no | protected; no tag |
| `o55-lead` | `64e3ddd` | 1 / 0 | no | protected; no tag |
| `refactor-5-old` | `5564e5d` | 1 / 107 | no | `archive/refactor-5-old` |
| `refactor-6-old` | `7db1f56` | 2 / 107 | no | `archive/refactor-6-old` |
| `refactor-7-old` | `b055683` | 3 / 107 | no | `archive/refactor-7-old` |
| `scratch/cx1-reset-removed` | `29d2a7a` | 1 / 79 | no | `archive/scratch/cx1-reset-removed` |
| `si-clean` | `36bc44a` | 0 / 0 | yes | protected; no tag |
| `si-green` | `64e3ddd` | 1 / 0 | no | protected; no tag |
| `si-manifest` | `36bc44a` | 0 / 0 | yes | protected; no tag |
| `si-preflight` | `36bc44a` | 0 / 0 | yes | protected; no tag |
| `si-world4` | `36bc44a` | 0 / 0 | yes | protected; no tag |

## Unmerged work and disposition

Suggestions below are review decisions, not merges or deletions performed by this cleanup.

### `audit-main`

Audit/refactor handoff briefs only. Suggestion: **keep as historical audit context**.

```text
1f36acc handoff: 2 file(s) left in the tree when the sessions were closed
```

### `cx-engram-plan-audit`

KV reuse task brief only. Suggestion: **keep until the reuse work is reconciled**.

```text
d554ed9 handoff: 1 file(s) left in the tree when the sessions were closed
```

### `cx-runpreflight-prior-ef75283`

DSpark tile oracle, its tests/report, and Engram/DSpark briefs. Suggestion: **merge selected oracle work only after review against current DSpark**.

```text
00fac89 handoff: 5 file(s) left in the tree when the sessions were closed
```

### `cx1-g4-tma-plan-fix`

Packed-codegen/bootstrap diagnostics, node environment checks, tests and report; merge of main. Suggestion: **merge selected fixes after comparison with current preflight work**.

```text
4babbbb handoff: 6 file(s) left in the tree when the sessions were closed
41ff5db Merge main into cx1-g4-tma-plan-fix
```

### `cx2-integrate-main`

DSpark tiles, Engram subset and rank task briefs only. Suggestion: **keep as historical design context**.

```text
7d129b8 handoff: 3 file(s) left in the tree when the sessions were closed
```

### `fix/v41-ownership-coverage`

Full-checkpoint ownership coverage and independent audit. Suggestion: **merge only coverage gaps still missing from current ownership code**.

```text
63987c6 Fix full-checkpoint ownership coverage and record independent audit
```

### `gate-diagnostic`

Turns the packed-codegen failure into a warning to collect node diagnostics. Suggestion: **drop after diagnosis; do not weaken the production gate**.

```text
fe9fd88 Diagnostic: the packed codegen gate warns instead of failing, so a node can answer whether codegen works
```

### `lead3-g5-python`

Native build check ordering/interpreter fixes, checkout-venv fallback, launch integration and historical STATUS updates. Suggestion: **merge only missing interpreter fixes; omit stale STATUS snapshots**.

```text
3404e23 G5: --check-env falls back to the checkout's .venv when /workspace/v312 is absent
d830d28 STATUS v8 at 222fcb7: o55-launch merged and reviewed, G1 901/901, portable 155 passed, native build green with libz3 shipped; G7/G8 still money-blocked
222fcb7 Merge o55-launch into lead3-ready16: launch guards, node/desktop preflight, libz3 shipped beside the core, TMPDIR off /data, refuse a rank cache inside the snapshot, link the shards instead of copying them. Conflict in build-mirage-native resolved to one honest check after the install, with the repo interpreter; the duplicate trailing check dropped.
ade137a STATUS v7 at 140f5db: the native build is green on main plus the lead3 fix, G7 plan half 4 passed, and the card is now a money block (credit 0.00)
140f5db Merge branch 'main' into lead3-ready16
c70872c STATUS: G8 dry-run measured at ab5d2ea, device half still needs eight cards
494a844 STATUS: gates re-measured at ab5d2ea, the native build is green and G7 plan half passes
ab5d2ea build-mirage-native: run the packed-codegen check after the install, with the repo interpreter
```

### `lead3-main2`

Native build check ordering/interpreter fixes, launch integration and historical STATUS updates. Suggestion: **keep until build fixes reconciled; same tip as lead3-ready16**.

```text
d830d28 STATUS v8 at 222fcb7: o55-launch merged and reviewed, G1 901/901, portable 155 passed, native build green with libz3 shipped; G7/G8 still money-blocked
222fcb7 Merge o55-launch into lead3-ready16: launch guards, node/desktop preflight, libz3 shipped beside the core, TMPDIR off /data, refuse a rank cache inside the snapshot, link the shards instead of copying them. Conflict in build-mirage-native resolved to one honest check after the install, with the repo interpreter; the duplicate trailing check dropped.
ade137a STATUS v7 at 140f5db: the native build is green on main plus the lead3 fix, G7 plan half 4 passed, and the card is now a money block (credit 0.00)
140f5db Merge branch 'main' into lead3-ready16
c70872c STATUS: G8 dry-run measured at ab5d2ea, device half still needs eight cards
494a844 STATUS: gates re-measured at ab5d2ea, the native build is green and G7 plan half passes
ab5d2ea build-mirage-native: run the packed-codegen check after the install, with the repo interpreter
```

### `lead3-ready16`

Native build check ordering/interpreter fixes, launch integration and historical STATUS updates. Suggestion: **keep until build fixes reconciled; same tip as lead3-main2**.

```text
d830d28 STATUS v8 at 222fcb7: o55-launch merged and reviewed, G1 901/901, portable 155 passed, native build green with libz3 shipped; G7/G8 still money-blocked
222fcb7 Merge o55-launch into lead3-ready16: launch guards, node/desktop preflight, libz3 shipped beside the core, TMPDIR off /data, refuse a rank cache inside the snapshot, link the shards instead of copying them. Conflict in build-mirage-native resolved to one honest check after the install, with the repo interpreter; the duplicate trailing check dropped.
ade137a STATUS v7 at 140f5db: the native build is green on main plus the lead3 fix, G7 plan half 4 passed, and the card is now a money block (credit 0.00)
140f5db Merge branch 'main' into lead3-ready16
c70872c STATUS: G8 dry-run measured at ab5d2ea, device half still needs eight cards
494a844 STATUS: gates re-measured at ab5d2ea, the native build is green and G7 plan half passes
ab5d2ea build-mirage-native: run the packed-codegen check after the install, with the repo interpreter
```

### `o55-engram`

Four host-resident Engram ops plus handoff report. Suggestion: **keep; active Engram work, coordinator owns integration**.

```text
ea4519f handoff: 1 file(s) left in the tree when the sessions were closed
d82c1bb Engram, host-resident: four ops wired for SM90 with tables in pinned host memory, no NVSHMEM
```

### `o55-lead`

Controller brief and status/code-review handoff. Suggestion: **keep; protected coordinator worktree**.

```text
64e3ddd handoff: 3 file(s) left in the tree when the sessions were closed
```

### `refactor-5-old`

Unifies device eligibility checks under device_problem. Suggestion: **drop after confirming equivalent refactor is already on main**.

```text
5564e5d single_card: one device_problem(cards, need_bytes); eight_card_device_problem is gone
```

### `refactor-6-old`

Unifies device checks and bench dry_run(world). Suggestion: **drop after confirming equivalent refactor is already on main**.

```text
7db1f56 single_card: bench_plan and bench_cpu merge into dry_run(world); one target check for smoke and bench
5564e5d single_card: one device_problem(cards, need_bytes); eight_card_device_problem is gone
```

### `refactor-7-old`

Device/dry-run refactors plus layout-verdict documentation and reuse citations. Suggestion: **drop after confirming equivalent code/docs are already on main**.

```text
b055683 docs: the bench verdict names its layout; kv-block-reuse citations follow the code since 5066503
7db1f56 single_card: bench_plan and bench_cpu merge into dry_run(world); one target check for smoke and bench
5564e5d single_card: one device_problem(cards, need_bytes); eight_card_device_problem is gone
```

### `scratch/cx1-reset-removed`

Negative control removes the Mirage request-buffer reset. Suggestion: **drop after experiment; never merge the negative control**.

```text
29d2a7a Negative control: remove Mirage request buffer reset
```

### `si-green`

Starts from the controller handoff commit. Suggestion: **keep; active test-gate worker**.

```text
64e3ddd handoff: 3 file(s) left in the tree when the sessions were closed
```

## Cleanup performed

- 19 registered worktrees; 0 dirty at the snapshot; 0 eligible for removal. All inactive worktrees have unmerged commits; every reachable clean tree is explicitly protected.
- Removed **0** worktrees. No `git worktree remove` command was warranted.
- Created **14** local lightweight `archive/<branch>` tags at the exact inactive unmerged tips listed above. `git -c tag.gpgSign=false tag archive/<branch> <tip>` avoids the local signing default; tags were not pushed.
- Other `si-*` worktrees, `o55-engram`, `o55-lead`, and the main checkout were not modified; this worker changes only its own `si-clean` worktree. No branch was deleted or merged.
- `git worktree prune --dry-run --verbose` and `git worktree prune --verbose` both produced no output: no stale registrations.
- Dirty worktrees, if any appear after this snapshot, remain outside cleanup authorization.

## Documentation organisation

Moved 14 documents to `docs/archive/`: ten completed briefs (`audit-code`, `fixserve`, `glue6`, `moe-grid`, `mpkbind`, `mpklogcmp`, `mpkweight`, `nofake`, `rope-tables`, `tma-align`), the dated MORNING snapshot, and three relay notes (`20261027T0139`, `20261027T0325`, `20261027T0350`). Active manifest/crosscheck, plan41, eight-card planning/automation and launch briefs remain at root, as do all plan/runbook/kernel/API/launch documents. `brief-mpkwire.md` stays at root because code references it; no files outside `docs/` changed. Reports stay in `docs/reports/`; only citations to moved files change. `docs/README.md` indexes all 46 retained root documents and the evidence directories.

## Validation

- `export TMPDIR=/data/tmp; .venv/bin/python -m pytest tests -q -k doc -p no:cacheprovider` — `1 passed, 1 skipped, 613 deselected, 1 warning in 8.58s`; log `/data/tmp/si-clean-doc-tests.log`.
- The MPK pytest run was stopped by the coordinator when the 12:20 testing rules changed to black-box-only verification (exit 144); no completed gate result is claimed. It will not be restarted.
- `git diff --check` — exit 0, no output.
- Python check over `git ls-files`: all 14 old moved-file paths absent from file contents; no moved filename referenced outside `docs/`. README link targets all exist (56 links), and its links cover all 46 root files other than README itself.
- `git rev-parse refs/tags/archive/<branch>` compared against the recorded branch tip for each of the 14 tags — all match.
