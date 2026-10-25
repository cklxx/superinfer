# Brief — collapse the suite to black box (worker BBTESTS)

Owner directive: 「测试太多了 全改成黑盒测试 大幅度减少数量 尽可能只测模块对接对外的 api，内部的以端到端中间测量看是否符合预期就行」

Read `docs/testing-policy.md` at the repo root first. It overrides every earlier testing rule, including the interface
census test and the per-role white-box numerics suites. Follow it exactly.

Today, measured: `tests/server` runs 1366 passed + 280 skipped, `tests/mpk` runs 95 passed + 2 skipped. Target: at most
45 black-box tests in total, and not more than 60.

Job:

1. Inventory: for every test file under `tests/`, decide keep, rewrite, or delete, using the five "may not" rules in the
   policy. Write the tally per directory into the bottom section of `docs/testing-policy.md` before you delete anything.
2. Delete the white-box suites outright: interface census and symbol snapshots, group tags, docstring and file-header
   assertions, per-role numerics that import private helpers, anything with three or more mocks.
3. Rewrite the survivors as black box: drive the public entry point, assert the output shape, one failure case per entry
   point. The 8 routes, the engine contract behaviours, the kernel table and probe CLI, the `lab/` CLI, and the V4.1
   builders' public functions are the only entry points.
4. Keep exactly one documentation check: numbers quoted in docs must equal what the probe prints today. Nothing else may
   read a document.
5. End-to-end intermediate measurement replaces internal assertions: add three smoke commands to
   `docs/testing-policy.md` that print the four metrics without a device, and make `scripts/gate.sh` run them after the
   suite.

Acceptance:

```sh
.venv/bin/python -m pytest -q tests 2>&1 | tail -1     # at most 45 passed once deletion is done
bash scripts/gate.sh                                    # green, and it now prints the three smoke measurements
```

Rules:
- Deleting is allowed and expected; do not keep a test just because it passes.
- Never delete the only test of a public failure mode: an error status, a refused merge, a missing checkpoint, a bad config.
- Do not touch `deepinfer/**` or `superinfer/**` behaviour. If a black-box test needs a hook, write the hook in
  `docs/CHANGE-REQUESTS.md` instead.
- Branch `bb-tests`. Small commits, each message names the directory and the count removed. Do not push, do not merge.
