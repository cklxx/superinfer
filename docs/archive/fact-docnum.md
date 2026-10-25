# Report: DOCNUM, fact-consistency rows 1, 2, 3, 5

Brief: `docs/brief-fact-fix-docnum.md` (in the main checkout, untracked). Plan: `docs/facts-fix-plan.md`
rows 1, 2, 3, 5. Words as in `docs/vocabulary.md`. Branch `docs`, cut from `main` at `fbabbed`.
Rows 4 (FACTS) and 6 (LINT) were not touched.

## Row 1: verdicts

| Producer | Before | After |
|---|---|---|
| `scripts/boot-check.sh` | `BOOT-CHECK:` followed by the bare approval word, or `BOOT-CHECK: NO-GO — …` | `LOCAL-CHECK: PASS — 7/7 checks passed` / `LOCAL-CHECK: FAIL — k/7 failed: …` |
| `docs/readiness-to-boot.md` | `VERDICT: NO-GO — …; service gate 6/6 green.`, and a prose section using the bare approval word | `SERVICE-GATE: 6/6` after the criteria table; last line `RENTAL: NO-GO — kernel gate K1–K6 open (docs/boot-gate-kernel.md); SERVICE-GATE: 6/6.` |
| `docs/reports/boot-readiness.md` | asserted the bare approval word in bold for "6/6 rows" | cites `SERVICE-GATE: 6/6`, says it makes no rental decision and points to the one `RENTAL:` line |

Also reworded so no bare approval word is left: `docs/boot-plan.md`, `docs/boot/DRY.md`, `docs/brief-boot.md`,
`docs/brief-program-lead.md`, `docs/reports/boot-DRY.md`. The two historical reports pasted the old
verdict line from their own runs. That line now reads `LOCAL-CHECK: PASS — 7/7 checks passed`, with a
note under each block saying the line was printed under the old word.

The §3 console block in `docs/readiness-to-boot.md` was replaced with a fresh run of
`scripts/boot-check.sh` on this branch (exit 0, `LOCAL-CHECK: PASS — 7/7 checks passed`).

Test `tests/server/test_verdicts.py` (3 tests) scans every `.md/.py/.sh/.yaml/.yml/.toml/.txt/.html`
file under `docs/ scripts/ superinfer/ tests/`, plus the root `*.md`:
- `test_the_only_rental_line_is_the_last_line_of_readiness`: exactly one line in those files starts
  with `RENTAL:`. It is the last line of `docs/readiness-to-boot.md` and reads `RENTAL: NO-GO — …` or the approving form.
- `test_service_gate_counts_the_passing_criteria`: the one `SERVICE-GATE: n/6` line equals the number
  of **PASS** rows in criteria 1–6. Any `SERVICE-GATE` on the rental line agrees with it. A rental
  approval needs 6/6.
- `test_no_file_emits_a_bare_go`: the approval token appears only inside `NO-GO`. The one exception is an approving
  authoritative `RENTAL:` line. Exempt as quotations of the rule: `docs/vocabulary.md`,
  `docs/facts-fix-plan.md` and `docs/brief-fact-fix-*.md`. The last three files sit untracked in the
  main checkout and quote the ban; I checked them against the test by copying them in temporarily.

`tests/server/test_boot_check.py` now asserts the `LOCAL-CHECK` lines.

Mutation checks, each reverted afterwards: a stray bare approval word appended to `docs/boot-plan.md` and a
second `RENTAL:` line appended to `docs/api.md` failed two tests. `SERVICE-GATE: 5/6` failed the gate
count test.

## Row 2: probe counts

`python -m superinfer.kernels.probe --summary` prints one line:

```console
$ .venv/bin/python -m superinfer.kernels.probe --summary
58 kernel rows + 83 role rows
$ .venv/bin/python -m superinfer.kernels.probe | wc -l
141
```

`main()` keeps its frozen signature `def () -> None` (`docs/interface-surface.yaml`, checked by
`test_interface_freeze`). It reads `--summary` from `sys.argv`, and the formatter is the private
`_summary`.

Documents now quote that line: `docs/kernels.md` (§ intro), `docs/okr.md` (O-row and the decision
command), `docs/readiness-to-boot.md` (V2 defect row) and `docs/reports/arch-page.md` ("probe rows" and
"probe statuses"). arch-page also carries the kernel-row family split `25 + 18 + 14 + 1`, from
`probe_rows()`. The old text said 57 = 24 + 18 + 14 + 1.

Test `tests/server/kernels/test_probe.py::test_docs_quote_the_probe_summary` runs the probe without
torch. It counts kernel and role lines, checks them against `len(probe_rows())` (the `[[probe]]`
entries of `deepinfer/kernels.toml`) and `len(probe_roles())`, and checks that `--summary` prints the
same pair. Then, for each of the four documents, it requires:
- the summary line verbatim;
- every `N kernel rows` and every `N role rows` equal to those counts;
- no bare `N probe rows`;
- any `kernel rows a + b + …` split equal to the per-family counts.

Mutation check: `57 kernel rows` in `docs/okr.md` failed with
`docs/okr.md: \`57 kernel rows\`, probe --summary says \`58 kernel rows + 83 role rows\``.

## Row 3: role counts

The header of `docs/kernels-ranking.md` now reads
`(39 roles: DeepSeek-V4.1 10, GLM-5.3 16, Kimi-K3 13)`; before, it was `(37 roles: … 8, … 15, … 14)`. The same
stale 37 was in `docs/reports/kernels-ranking.md`, where it is now `(39 roles)` and
`**34 of 39 roles**` (34 = rows with `callable` = `yes`).

New test: `tests/server/kernels/test_ranking.py::test_header_counts_match_table`. It rebuilds the
header from the `deepinfer/kernels.toml` roles per family. In both files, every `(N roles` must equal
the toml total, and `**Y of N roles**` must equal (callable `yes`, total). Mutation check: putting back
the old 37/8 header failed with `'(37 roles: …' == '(39 roles: …'`.

## Row 5: engine status

`superinfer/server/launch.py` holds `_ENGINE_STATUS`, one `_EngineStatus(engine, cls, status, missing)`
per `--engine` value. `launch.py` is the one module that knows every implementation. The names are
private so the frozen interface surface does not change.

| `--engine` | Class | Status | Missing |
|---|---|---|---|
| `--engine stub` | `StubEngine` | implemented | — |
| `deepinfer` | `DeepInferEngine` | partial | prefix reuse (C-1), PD roles (C-2) |
| `mpk` | `MPKEngine` | no backend | MPK device backend is not configured |
| `router` | `RouterEngine` | implemented | — |

`docs/internal-api.md` §2 now has this table with the frozen signatures, module, group, status and
missing columns. The status column now says implemented, partial or no backend. Its StubEngine paragraph now cites the conformance
suite it passes, replacing the stale "does not yet enforce items 2 and 6".

Test `tests/server/test_engine_status.py` (5 tests):
- `_ENGINE_STATUS` covers exactly `server.args.ENGINES`;
- each class imports;
- the document table equals the list;
- `MPKEngine` constructs, and its `start()` raises with the `missing` text;
- `_make_native_engine` raises `C-1` with `DeepInferEngineConfig.prefix_cache=True` and `C-2` for a PREFILL role.
  The current engine-boundary tests supply these settings as constructor arguments.

Mutation check: changing `mpk`'s status to `partial` in the doc failed the table test.

## Tests and gate

- Test counts: `pytest -q tests/server` gave 1155 passed, 224 skipped at `fbabbed` (run in a temporary
  worktree), and 1165 passed, 224 skipped here. The +10: verdicts 3, engine status 5, probe summary 1,
  ranking header 1.
- `scripts/gate.sh`, exit 0, final run with this report committed: `1165 passed, 224 skipped, 1 warning in 39.64s`
  (60 modules, 8 routes).
- `scripts/boot-check.sh`, exit 0: `LOCAL-CHECK: PASS — 7/7 checks passed`.

The first gate run on this branch failed `test_interface_freeze`: the new public symbols and the
changed `main` signature. My change caused it, and commit `dfbf209` fixed it.

## Left, outside these four rows

- `docs/site/index.html` still says 57 probe rows (`24 / 18 / 14 / 1`) in five places. The brief names
  four documents and the page is not one of them, so the test does not cover it.
- `docs/reports/arch-page.md` has other snapshot numbers that are now stale, for example roles
  `8 / 16 / 13` and options `67`. Only its probe rows were in scope.
- `docs/readiness-to-boot.md` §1 pastes `openapi: OK (8 paths, 32 schemas)` from the earlier run. The
  re-run in §3 prints 34 schemas. §1 is not a verdict or probe number, so it is not re-run here.
- Dated reports (`docs/verify/V2.md`, `V4.md`, `docs/reports/ortho.md`, `group-ORT-B.md`,
  `kernel-einsum.md`, `attn-sm90.md`) keep the 56/57 counts of their own date.

Files changed: 21 files, +309 −67 before this report (`git diff --stat fbabbed..f332aeb`).

The first draft of this report failed `test_no_file_emits_a_bare_go` seven times, because it quoted
the old lines verbatim. It now describes them instead.
