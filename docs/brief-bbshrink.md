# Brief — finish the black-box reduction (worker BBSHRINK)

`docs/testing-policy.md` is in force. The merge of the V4.1 work put the suite at 176 tests; the budget is 45, hard cap
60. Get it under the cap without losing a public boundary.

Measured today, per file (`pytest --collect-only`):

| file | tests | target |
|---|---|---|
| tests/server/http/test_routes.py | 16 | 16 |
| tests/server/http/test_wiring.py | 4 | 4 |
| tests/server/test_engine_contract.py | 8 | 8 |
| tests/server/kernels/test_probe.py + test_table.py | 5 | 5 |
| tests/server/lab/test_compare_rows.py | 36 | 3 |
| tests/server/lab/test_compare_report.py | 4 | 2 |
| tests/server/lab/test_run.py | 2 | 2 |
| tests/mpk/test_v41_kernel_names.py | 33 | 1 |
| tests/mpk/test_v41_attention_equiv.py | 26 | 2 |
| tests/mpk/test_v41_builder.py | 15 | 2 |
| tests/mpk/test_v41_attention_ref.py | 12 | 2 |
| tests/mpk/test_missing_checkpoint.py | 7 | 2 |
| tests/mpk/test_serve_path.py | 4 | 2 |
| tests/server/engine/test_mpk_batch_contract.py | 6 | 2 |
| **total** | **176** | **53** |

How to hit the target without losing a boundary: collapse parametrized families into one test that loops inside itself and
fails with the offending case name. Do not delete the boundary; delete the parametrization. The kernel-name check in
`test_v41_kernel_names.py` must survive as exactly one test that loops every emitted op and asserts it exists in the
vendored Mirage headers — that is the builder-to-vendor contract.

Rules:
- Keep every public failure mode that exists today: bad request, unknown model, refused merge on mismatched load, missing
  checkpoint, no runtime for the GraphPlan, duplicate test names.
- No new helper module. If a helper is needed twice, put it in the same file.
- `scripts/gate.sh` must stay green and still print the three synthetic measurements.
- Branch `bb-shrink` from current main. Small commits naming the file and the count removed. Do not push, do not merge.

Acceptance:

```sh
.venv/bin/python -m pytest -q tests 2>&1 | tail -1     # 45 to 60 passed, 0 failed
bash scripts/gate.sh                                    # green
```
