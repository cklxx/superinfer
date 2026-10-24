# superinfer worker brief — integration fix

Read `docs/brief-common.md` first for rules. This is not a feature group: main currently fails its
own gate because five branches were merged, and you make the merged tree green without changing a
frozen seam.

## State

`main` = `a96d390` plus merges of groups B, A, D, F. `scripts/gate.sh` reports **26 failed, 354
passed**. Each group passed its own gate in its own worktree, so these are integration defects.

Three causes are already diagnosed. Verify each before fixing:

1. **Missing dependency.** 20 failures in `tests/server/text/` raise
   `ModuleNotFoundError: No module named 'transformers'`. Group B's worktree had it installed and
   `requirements-server.txt` was never updated. Add the exact pinned version B used — read it from
   `/home/ckl/projects/superinfer-wt/B/requirements-server.txt` and from B's commit, do not guess —
   then install into `.venv` and confirm the 20 pass.
2. **A test that contradicts the frozen contract.** `tests/server/text/test_tokenizer_manager.py`
   builds an `EngineRequest` with `disagg=DisaggSpec(...)` and sends it to a unified `StubEngine`.
   Contract item 6 in `docs/internal-api.md` §2 says disagg is legal only on PREFILL/DECODE, and
   group A implemented that check in `superinfer/engine/stub.py`. The test is wrong, not the stub:
   fix the test to use a PREFILL-role stub or no disagg, and keep the contract.
3. **A round-1 test that is now stale.** `tests/server/test_skeleton_routes.py` still asserts a
   round-1 stub response for a route that group A now implements. Decide from `docs/openapi.yaml`
   and `docs/api.md`: if the route's real behaviour is correct, update the test to the contract;
   if the handler is wrong, fix the handler. Say which in the report.

Anything else that fails: decide from `docs/openapi.yaml`, `docs/api.md` and `docs/internal-api.md`,
never from the test alone. Signature, route table and seam changes are forbidden; write them to
`docs/CHANGE-REQUESTS.md` instead.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/python -m pytest -q tests/server
```

Both must be green, and they must stay green when run three times in a row (flaky ordering is a
defect). Then run the black-box check: start `python -m superinfer.server --engine stub --port 0`,
hit `/health`, `/v1/models` and one `/generate` stream, and paste the real output.

## Report

`docs/reports/integration.md`: the 26 failures grouped by cause, what you changed for each, the
gate line before and after, the three repeated runs, and every test you edited with the contract
line that justified it.
