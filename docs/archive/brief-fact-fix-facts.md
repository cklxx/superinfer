Repo `~/projects/superinfer`, worktree cut from `main`. Read `docs/brief-common.md`,
`docs/vocabulary.md` and `docs/facts-fix-plan.md` first. Your rows of that plan are your whole scope;
do not touch another owner's rows.

Rules that decide acceptance:

- Every number in a document is produced by a command, never typed. Add the generator or the test that
  recomputes it.
- The three verdict words are `LOCAL-CHECK`, `SERVICE-GATE`, `RENTAL`. The bare token `GO` may appear
  only inside `NO-GO`.
- `scripts/gate.sh` green after your change; quote its line.

# Brief — FACTS: row 4

The `attention` role declares `facts = []` (`deepinfer/kernels.toml:60`) while
`docs/kernels-selection.md:41` requires `["phase"]`. Decide from the code, not from either document:
`deepinfer/model_executor/layers/attention_backend.py:130,185` are two entry points (prefill varlen and
decode MQA). Then make one of them true:

- preferred: add `facts = ["phase"]`, give each option the `when` conditions the code can actually
  satisfy, and add a resolver test that picks different options for prefill and decode where the table
  says so;
- or, if the code cannot supply the fact, remove the claim from the selection doc and say in one line
  why.

Either way the table and the doc must end up agreeing, and a test must fail if they diverge again.
Report `docs/reports/fact-facts.md` with the diff, the resolver output for both phases, and the line you
changed in each document.
