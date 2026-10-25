# Fact-consistency task list

Every item is one defect from the audit, with the fix and the command that proves it. Order is
cheapest-and-most-quoted first.

| # | Defect | Evidence now | Fix | Acceptance | Owner |
|---|---|---|---|---|---|
| 1 | `GO` means three things | `readiness-to-boot.md:229` NO-GO, `boot-check.sh` prints `BOOT-CHECK: GO`, old report prints service 6/6 GO | use the three verdict words from `docs/vocabulary.md`; every producer prints its own word | `grep -rn "\bGO\b" docs scripts superinfer` returns only `NO-GO`/`LOCAL-CHECK`/`SERVICE-GATE` forms; a test asserts the rental verdict line is the only one containing `RENTAL:` | DOCNUM |
| 2 | probe counts 56/57/58, and the real emission is 141 lines | `test_table.py:165,237` pin 58 kernel rows; `okr.md` 57; `readiness-to-boot.md` 56; probe emits 141 lines (58 kernel + 83 role) | docs quote `58 kernel rows + 83 role rows`; add a generator that writes the numbers into the docs | a test recomputes both numbers from the table/probe and fails when a doc disagrees | DOCNUM |
| 3 | role counts wrong | `kernels-ranking.md:3` says 37 (8/15/14); toml has 39 (10/16/13) | fix the header; extend the existing ranking test to check the header counts | `pytest -q tests/server/kernels/test_ranking.py` fails on a wrong header | DOCNUM |
| 4 | `attention` facts disagree | `kernels.toml:60` `facts = []`; `kernels-selection.md:41` requires `["phase"]` | decide from the code: `attention_backend.py:130,185` are separate prefill and decode entry points, so `phase` is a real call fact — add it, add `when` conditions per phase, or strike the claim from the doc | resolver test picks a different option for prefill vs decode where the table says so | FACTS |
| 5 | engine status table stale | `internal-api.md:115` DeepInfer = stub, `:116` MPK = stub | rewrite with `implemented` / `partial` / `no backend`, and add `RouterEngine` | a test reads the table and compares against a list the code produces | DOCNUM |
| 6 | overloaded words | role/probe/stub/mpk/model_family/engine/GO | `docs/vocabulary.md` (written) plus a lint | `scripts/check_vocabulary.py` fails on a banned usage; wired into the gate | LINT |
