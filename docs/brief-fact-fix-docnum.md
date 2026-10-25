Repo `~/projects/superinfer`, worktree cut from `main`. Read `docs/brief-common.md`,
`docs/vocabulary.md` and `docs/facts-fix-plan.md` first. Your rows of that plan are your whole scope;
do not touch another owner's rows.

Rules that decide acceptance:

- Every number in a document is produced by a command, never typed. Add the generator or the test that
  recomputes it.
- The three verdict words are `LOCAL-CHECK`, `SERVICE-GATE`, `RENTAL`. The bare token `GO` may appear
  only inside `NO-GO`.
- `scripts/gate.sh` green after your change; quote its line.

# Brief — DOCNUM: rows 1, 2, 3, 5

1. **Verdicts.** Rewrite every producer and every document so the word matches the meaning: the laptop
   script prints `LOCAL-CHECK: PASS|FAIL`, `docs/readiness-to-boot.md` carries `SERVICE-GATE: n/6` and
   one final `RENTAL: GO|NO-GO` line, `docs/reports/boot-readiness.md` stops asserting a rental verdict.
   Add a test that the only `RENTAL:` line in the repo is the authoritative one and that no file emits a
   bare `GO`.
2. **Probe counts.** Make the probe's own `--summary` print `N kernel rows + M role rows`, and make the
   documents quote those numbers. Add a test that recomputes both from `deepinfer/kernels.toml` and the
   probe and fails when `docs/kernels.md`, `docs/okr.md`, `docs/readiness-to-boot.md` or
   `docs/reports/arch-page.md` disagree.
3. **Role counts.** Fix `docs/kernels-ranking.md`'s header to the real split and extend
   `tests/server/kernels/test_ranking.py` so a wrong header fails.
5. **Engine status.** Rewrite the engine table in `docs/internal-api.md` with `implemented` /
   `partial` / `no backend`, include `RouterEngine`, and add a test comparing the table against a list
   the code produces.

Report `docs/reports/fact-docnum.md`.
