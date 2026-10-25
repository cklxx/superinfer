# Testing policy — black box only (owner decision 2026-10-25)

Directive: 「测试太多了 全改成黑盒测试 大幅度减少数量 尽可能只测模块对接对外的 api，内部的以端到端中间测量看是否符合预期就行」

This file overrides every earlier testing rule in this repo, including the interface census test and the per-role
white-box numerics suites. Where an older document disagrees, this one wins.

## What a test may do

A test may only:

1. Call a public entry point and assert on its output. Entry points are: the 8 HTTP routes, the engine contract
   (`tests/server/engine_contract.py` behaviours), the kernel table reader, the kernel probe CLI, the `lab/`
   CLI trio (`run`, `compare`, `report`), and the V4.1 plan builders' public functions.
2. Check a module boundary: what crosses from one component to another, in what shape, and with what failure mode.
3. Measure end to end: a fixed load in, four numbers out (TTFT, p50/p95 inter-token latency, tokens/s, peak HBM),
   compared against a stated expectation.

## What a test may not do

1. Import a private helper (`_name`) to test it.
2. Assert on internal call order, internal counters, docstrings, file headers, or the number of lines in a file.
3. Snapshot a symbol list, an import graph, or a document's wording.
4. Mock more than one collaborator. A test that needs three mocks is testing the design, not the behaviour.
5. Pin a count that a table already states, unless the table is the contract under test.

## The budget

| Boundary | Tests allowed |
|---|---|
| 8 HTTP routes, success and one failure each | 16 |
| Engine contract behaviours | 8 |
| Kernel table + probe CLI | 4 |
| `lab/` CLI: run, compare, report | 6 |
| V4.1 builders: graph plan, MoE plan, attention reference | 6 |
| Server wired to an engine, 8 routes answer | 4 |
| Doc numbers vs probe output, one check | 1 |
| **Total** | **45** |

Anything above 60 means the suite drifted back to white box.

## How internals are judged instead

Run the thing and read the intermediate numbers:

```sh
.venv/bin/python lab/run.py lab/configs/m2_attention.yaml --dry-run    # prints the four metrics, no device
python -m superinfer.kernels.probe --platform sm90 --json | head -3    # what each role resolves to
```

A regression shows up as a changed number in that output, not as a changed internal assertion. When a number moves,
the run that produced it is the evidence, and it goes in the report.

## Deleting

Deleting a white-box test is not a loss of coverage if the black-box test above it exercises the same path. Delete
freely, and record in `docs/testing-policy.md` (bottom section) the count removed per directory, so the reduction is
auditable. Do not delete a test that is the only thing exercising a public failure mode.

## Removals log

- 2026-10-25 `tests/server/test_interface_freeze.py` — symbol and import snapshot, banned by rule "may not snapshot a
  symbol list". Its only live value was catching undeclared public names; the black-box route and engine contract tests
  catch the same break at a real entry point.
- 2026-10-25 `tests/server/test_group_tags.py` — asserted the presence of a tag string in source, not a behaviour.
