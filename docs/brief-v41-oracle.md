# Brief — measure V4.1 on MPK and compare (worker V41ORACLE)

Goal: when the node run happens, one command must produce the five numbers and one table that decides whether MPK
stays. No new measurement vocabulary.

Read first: `lab/run.py`, `lab/compare.py`, `lab/report.py`, `lab/configs/s3_serve.yaml`, `lab/configs/m1_gemm.yaml`,
`docs/experiments.md`, `docs/boot-plan.md` (S0/S3 sections and their budget table), `docs/vllm-seam.md`.

Deliverables:

1. `lab/configs/s3_mpk.yaml` — the S3 config with `--engine mpk`, same load as `s3_serve.yaml`: 1 request, batch 1,
   input 2048, output 256, greedy, prefix cache off, DSpark off. Only `engine` differs. Say so in a comment.
2. `lab/configs/m1_mpk.yaml` — the M1 GEMM sweep pointed at the MPK backend.
3. `lab/compare.py`: add the three-row comparison (vLLM/SGLang reference, `--engine deepinfer`, `--engine mpk`) as a
   mode, not a new tool: `--rows serve,mpk,ref`. It must read each run's JSON and refuse to compare runs whose
   load, model commit, or driver differ; print the differing field.
4. The pass rule, in code with a test: MPK is worth the builder only if p95 inter-token latency ≤ 0.80 × the
   DeepInfer baseline on the same node, with token ids identical for the first 32 tokens. Otherwise the verdict is
   `STOP`. Two states only; no third state, no colour words.

Acceptance without a GPU:

```sh
.venv/bin/python -m pytest -q tests/server/lab                        # existing 84 tests stay green
.venv/bin/python -m pytest -q tests/server/lab/test_compare_rows.py   # the three-row mode, fabricated JSONs
.venv/bin/python lab/run.py lab/configs/s3_mpk.yaml --dry-run lab/     # fake backend, prints the five metrics
```

Rules:
- Fabricated JSONs in tests must be clearly named `fake_*.json`; never write fake numbers into `docs/`.
- Keep one number per metric per run. No averages of averages.
- Branch `v41-oracle`, small commits. Do not push, do not merge.
- Do not edit `deepinfer/` or the 8 routes.
