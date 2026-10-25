# Convergence report

The reassigned worker's complete evidence is in [cx-conv.md](cx-conv.md).
Baseline: `e37b28f`, branch `cx-conv`, 2026-10-25. All requested documentation and
the guard are present; the cleanup plan is unexecuted and production source is unchanged.

**Census: 781 source contracts; keep 430, merge 3, hide 344, delete 4.**
Scope: 490 superinfer, 94 lab, 197 consumed native contracts. Exact package counts and
per-symbol reasons are in [interface-census.md](../interface-census.md); the YAML separates
keep from finite, signature-checked migration debt.

Actual guard runs (negative tree restored byte-for-byte):

```text
$ .venv/bin/pytest -q --tb=short tests/server/test_interface_freeze.py::test_interface_freeze
E     undeclared public symbol: superinfer.engine.base.convergence_probe_public_symbol
1 failed, 1 warning in 0.90s
# exit 1, deliberate added symbol

$ .venv/bin/pytest -q tests/server/test_interface_freeze.py
11 passed, 1 warning in 1.27s
# exit 0, real tree
```

Real signature-change and vanished-symbol mutations also failed as required; full output
and the mutation details are in the CX-CONV report. No production change remains.

`bash scripts/gate.sh` exited 1 both before and after the work:

```text
5 failed, 1070 passed, 142 skipped, 1 warning in 40.17s
5 failed, 1081 passed, 142 skipped, 1 warning in 38.39s
```

The same five toxicity source-anchor tests fail in both runs; there are no new failing
IDs. The brief's green-gate requirement is therefore **not met** on this inherited baseline.
Its docs/test-only scope prevents repairing the unrelated production benchmark here.
Both runs import 54 modules and expose 8 routes; skips are not GPU proof.

The ordered plan estimates **6,500 changed LOC** (5,850 debt retirement; 650 conditional
wire-boundary review), covering all 351 debt symbols exactly once. It is for later execution,
after the unrelated baseline gate repair. The measured document-retirement floor is 2,539 lines.

The awkward noun is observability; refuse a seventh noun and retain it as private Request
path decoration, never a new Engine protocol. Current backward wire imports are documented
debt. MPK remains inside the frozen Engine with one private backend and capability differences
as internal data; no routes, request fields, Surface callbacks or Mirage boundary types.
V5 verification is absent, and no native/GPU validation is claimed.
