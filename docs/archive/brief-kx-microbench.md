# Brief — microbenchmark harness for the V4.1 kernel matrix (worker KX-microbench)

Goal: one harness that answers "which implementation of this role is fastest on H200", for every V4.1 role, and writes the
answer down. No synthetic numbers may ever reach `docs/`.

Read: `lab/run.py`, `lab/compare.py`, `lab/report.py`, `lab/rules.py`, `superinfer/bench/kernels.py`,
`docs/kernel-matrix-v41.md` if it exists, `docs/testing-policy.md`.

Deliver, on branch `kx-microbench`:

1. `lab/microbench.py` — CLI:
   - `--role attention --impl flashinfer,flashmla,current` measures each implementation on the same shapes.
   - `--shapes` comes from `superinfer/bench/shapes.py` for that role (do not invent shapes).
   - Metrics per implementation: p50 and p95 latency in µs, achieved bytes/s as a fraction of peak HBM, TFLOP/s where the
     role is compute-bound, and the number of kernels launched per call.
   - Prints one table per role and one line `WINNER <role> <impl> <delta-vs-current>%`.
   - `--dry-run` runs with zero devices and prints the table with every numeric field as `-`; it must not invent values.
2. `docs/kernel-matrix-v41.md` — one row per V4.1 role: the implemented candidates, the source commit of each, the
   measured winner (or `pending device` with the exact command that will fill it), and the decision.
3. `scripts/bench-kernels.sh` — the command that produces the matrix on the node, with time caps, one line per role.

Acceptance, runnable here:

```sh
.venv/bin/python lab/microbench.py --role attention --impl current --dry-run
.venv/bin/python -m pytest -q tests          # still green, count unchanged
bash -n scripts/bench-kernels.sh
```

Rules: no fabricated numbers anywhere; a missing measurement is `pending device`, never an estimate. One test file at most,
black box, and it must not need a device. Keep the JSON field names identical to `lab/run.py` so `lab/compare.py` can read
them. Small commits, branch `kx-microbench`, do not push, do not merge.
