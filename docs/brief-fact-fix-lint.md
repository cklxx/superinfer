Repo `~/projects/superinfer`, worktree cut from `main`. Read `docs/brief-common.md`,
`docs/vocabulary.md` and `docs/facts-fix-plan.md` first. Your rows of that plan are your whole scope;
do not touch another owner's rows.

Rules that decide acceptance:

- Every number in a document is produced by a command, never typed. Add the generator or the test that
  recomputes it.
- The three verdict words are `LOCAL-CHECK`, `SERVICE-GATE`, `RENTAL`. The bare token `GO` may appear
  only inside `NO-GO`.
- `scripts/gate.sh` green after your change; quote its line.

# Brief — LINT: row 6

Implement `scripts/check_vocabulary.py` and wire it into `scripts/gate.sh`:

- banned: the bare word `GO` outside `NO-GO`; `stub` used for anything but `StubEngine`; `kernel 矩阵`
  without naming kernel rows or role rows; `mpk` used as a family name outside `deepinfer/kernels.toml`;
  a `model_family` string that is not one of the three enum values.
- required: any document that quotes a count from a table names the table and the count kind.
- Output: one line per violation with `file:line` and the rule id, and a `VOCABULARY: CLEAN` line when
  clean.

Then run it over `docs/`, `scripts/` and the Python tree, and hand the violation list to the DOCNUM and
FACTS owners in your report rather than fixing their files yourself. Allowed files: the script, the
gate, and `docs/reports/fact-lint.md`.
