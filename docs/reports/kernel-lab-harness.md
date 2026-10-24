# HARNESS — `lab/` automated experiment runner

Brief: `docs/brief-harness.md` (deliverable 1 of `docs/brief-kernel-lab.md`). Branch `harness`, cut from `main` at
`cc2a601`. Harness commits `e7b1832` and `8c77cbf`; the acceptance run below is at `8c77cbf`.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/lab && .venv/bin/python lab/run.py --dry-run lab/configs/m1_gemm.yaml
```

Run on a clean tree at `8c77cbf`, without `--allow-dirty`. Exit 0.

- `scripts/gate.sh`: imported 50 modules, 8 routes, `918 passed, 94 skipped`.
- `pytest -q tests/server/lab`: `84 passed, 4 skipped` (88 collected). The 4 skips are the torch-gated
  real-backend tests. This venv has no torch. I also ran those 4 under a torch 2.14 CPU interpreter
  (`--noconftest`) and they passed: `4 passed`.
- The dry run, verbatim:

```
RUN m1_gemm (M1) -> /home/ckl/projects/superinfer-wt/HARNESS/lab/runs/m1_gemm-20261024T234259Z-8c77cbf-dry
  git 8c77cbfa0c6f  backend fake SYNTHETIC (fake backend)  arch sm90  measurements 35/35  records 35  errors 0  6.93 min x 1 GPU
  kernels: moe=m_grouped_fp8_fp4_gemm_nt_contiguous  fallback_hits=4 (absorb_einsum, attention, candidate_index, gate)

  rule                         metric                                value    threshold     n  status
  fp8_gemm_correct             max(kernel_rms_rel_err)            0.002578      <= 0.01    35  PASS
  fp8_gemm_latency             median(latency_p50_ms)             0.008034            -    35  RECORDED

  COMPLETE
  artifacts: /home/ckl/projects/superinfer-wt/HARNESS/lab/runs/m1_gemm-20261024T234259Z-8c77cbf-dry/records.jsonl  /home/ckl/projects/superinfer-wt/HARNESS/lab/runs/m1_gemm-20261024T234259Z-8c77cbf-dry/summary.json
```

`lab/runs/` is gitignored, so a run does not dirty the tree for the next run. That artifact is committed
unchanged as **`docs/reports/artifacts/m1_gemm-20261024T234259Z-8c77cbf-dry/`** (`config.yaml`,
`records.jsonl`, `summary.json`). The "6.93 min" is simulated device time from the config's cost model,
not wall time. A dirty tree is refused (it refused this report while it was still uncommitted):
`REFUSED: git tree is dirty (1 paths, first: '?? lab/junk.tmp'); commit, or pass --allow-dirty`, exit 3.

## Files and LOC

| file | LOC | what |
|---|---:|---|
| `lab/config.py` | 363 | strict YAML schema → `Experiment`; grid / measurements; `resolve_kernels`: role → kernel from `deepinfer.platform.build_profile`, with call facts and validated overrides |
| `lab/backends.py` | 389 | `FakeBackend` (dry run, deterministic, fault injection), `KernelBackend` (cuda/cpu: the `superinfer.bench.kernels` M1/M2/M3/M7 cases on the config grid), `ServeBackend` (the O7 load via `superinfer.bench.serve.one_run`) |
| `lab/run.py` | 221 | runner and CLI: dirty-tree refusal, abort conditions, `records.jsonl` + `summary.json` + `config.yaml`, summary table, exit codes 0/1/2/3 |
| `lab/rules.py` | 110 | rule evaluation (PASS/FAIL/RECORDED/NO-DATA/NON-FINITE) and paired comparison → better/worse/inconclusive with the reason |
| `lab/compare.py` | 105 | `lab/compare.py <base> <run>...`: verdict table per rule, kernel diff, notes (aborted / synthetic / config changed) |
| `lab/report.py` | 86 | `lab/report.py <run>`: Markdown block (roles, rules, per-candidate latency, artifacts) |
| `lab/estimate.py` | 71 | `lab/estimate.py <config>...`: GPU-minutes computed from the grid and cost assumptions, compared with the budget |
| `lab/__init__.py` | 6 | |
| `lab/configs/{m1_gemm,m2_attention,m3_indexer,m7_low_m,s3_serve}.yaml` | 281 | M1, M2, M3 (kernel isolation), M7 (GEMM half) from `docs/reviews/sm90-gaps.md` §3; S3 benchmark from `docs/boot-plan.md` |
| `tests/server/lab/*.py` (6 files) | 642 | 88 tests |
| `.gitignore` | +2 | `lab/runs/` |

Python total: 1351 lines in `lab/`, 642 in tests.

## What a record carries

Every record has every key. A failed measurement keeps the keys and sets them to null:

- `git_sha`, `git_dirty`, `config_sha256`, `run_id`, `backend`, `synthetic`, `platform`, `arch`
- `index`, `seed`, `point`, `repetition`, `candidate`, `status` (ok/abort/error), `error`
- `kernels`: role → kernel, read from the profile for the config's platform, precision, call facts and overrides.
  This is not parsed from a log.
- `fallback_hits`, `fallback_roles`: how many roles resolve to an option with no `probe`, meaning the in-tree
  reference according to the comment in `deepinfer/kernels.toml`. On SM90 that is 4: attention,
  absorb_einsum, candidate_index and gate.
- `ttft_ms`, `itl_p50_ms`, `itl_p95_ms`, `accepted_tok_s`: filled by serve runs, null for kernel steps,
  which have no tokens.
- `latency_p50_ms`, `latency_p95_ms`: the candidate kernel's timing samples. Kernel steps only.
- `peak_hbm_bytes`: `torch.cuda.max_memory_allocated` per case for kernel steps, the largest per-GPU
  `nvidia-smi memory.used` for serve runs.
- `metrics`: step-specific numbers (`kernel_rms_rel_err`, `max_abs_err`, `topk_overlap`, `ref_ms`, …).
- `detail`: everything else the bench case reports.

Determinism is tested. The same config and seed give byte-identical records apart from `run_id`. A different
seed gives different numbers with the same keys.

## Decision rules and verdicts

The acceptance rules are `superinfer/bench/kernels.py` `THRESHOLDS` (M1 `kernel_rms_rel_err` ≤ 1e-2, M2
`max_abs_err` ≤ 1e-2, M3 `topk_overlap` ≥ 0.95, M7 `rms_rel_err` ≤ 2e-2), which `docs/boot-plan.md` cites.
`test_threshold_rules_match_the_bench_acceptance_table` fails if a config drifts from them. Each config also has
a latency rule for comparisons.

`compare` pairs measurements by (seed, point, repetition, candidate) and takes the geometric-mean ratio:

- **better / worse** needs |effect| ≥ `min_effect` (5% by default, 10% for M2), with ≥ `consistency` (80%) of
  the pairs moving that way.
- A threshold flip (PASS → FAIL) or a NaN decides before latency does.
- Everything else is **inconclusive**, and the reason says why.

Example from the tests: SM100 attention, the default `fused_norm_rope_attn_rope_cast` vs an override to
`torch_sparse_attention`, gives `attention_chain_latency: worse`, and `better` when the order is reversed.

## Abort conditions (tested)

The runner stops on the first of:

- a non-finite output (`on_nan`)
- `max_peak_hbm_gb` exceeded (0.85 × 141 GB in the shipped configs)
- the wall-clock cap (`abort.max_minutes`, otherwise budget ÷ GPUs)
- more than `max_errors` failed measurements (S3: 0, because a short run is an engine failure)

The partial records and the summary are still written, and the exit code is 2.

## GPU-minutes (`lab/estimate.py lab/configs/*.yaml`)

```
experiment       gpus points seeds    calls  wall_min  gpu_min  budget  fit
m1_gemm             1     35     1     9100      6.93      7.0      15  ok
m2_attention        1      6     1      480     10.00     10.0      20  ok
m3_indexer          1      4     1     1040      5.55      5.6      10  ok
m7_low_m            1     35     1    13650      4.04      4.1      10  ok
s3_serve            8      1     1        6      2.50     20.0      24  ok
TOTAL 46.7 GPU-min (0.78 GPU-hours) over 5 configs; budget 79 GPU-min
```

How a number is computed: wall = setup + points × seeds × (per-point seconds + timings × (warmups + reps) ×
seconds/iteration), and GPU-minutes = GPUs × wall. The grid and iteration counts come from the config. The
per-iteration seconds and setup minutes are typed upper-bound assumptions, commented in each config. The
budgets cite sm90-gaps §3 and the boot plan; they are the allocation, not a measurement.

## On the rented node: the exact commands

Use a clean checkout of this commit with `pip install -r requirements-server.txt` (pyyaml, httpx) added to the
boot plan's image:

```bash
export M=/data/models/DeepSeek-V4.1-Flash-1017 LAB=/data/lab
CUDA_VISIBLE_DEVICES=0 python lab/run.py lab/configs/m1_gemm.yaml      --model $M --out $LAB &
CUDA_VISIBLE_DEVICES=1 python lab/run.py lab/configs/m2_attention.yaml --model $M --out $LAB &
CUDA_VISIBLE_DEVICES=2 python lab/run.py lab/configs/m3_indexer.yaml   --model $M --out $LAB &
CUDA_VISIBLE_DEVICES=3 python lab/run.py lab/configs/m7_low_m.yaml     --model $M --out $LAB &
wait
# after the boot plan's S3 server is healthy on :30000
python lab/run.py lab/configs/s3_serve.yaml --backend serve --url http://127.0.0.1:30000 --out $LAB
# then, per run
python lab/report.py $LAB/m1_gemm-*            # paste into docs/
python lab/compare.py <baseline-run> <new-run> # after any kernel or policy change
```

The cuda backend refuses a device that is not SM90 (exit 3) unless `--allow-arch` is given, using the same
check as `bench kernels`.

## Limits

- **Never run on a GPU.** The cuda path is the `superinfer.bench.kernels` case functions, which carry their
  own `TODO(h200)` notes on the `deep_gemm` call signatures, plus this runner's timing and peak-HBM wrapper.
  The CPU path of the same backend ran all four steps against the production code under torch 2.14 CPU.
- **`kernel_overrides` only change the fake backend's numbers.** The bench cases time a fixed candidate, and
  a running server cannot be re-pointed, so both real backends refuse a config with overrides. Making
  overrides real needs the per-shape selection work (LAB-SELECT).
- `fallback_hits` is a static count from the profile, not a runtime counter of fallback calls.
- The Nsight samples in the sm90-gaps protocol, M2's library-variant/DSM comparison, M3's integrated NLL half
  and M7's page-size half are not automated. None of them is in the configs' cost.
- The M2 sweep follows sm90-gaps (B ∈ {1, 32, 128}). `bench kernels m2` itself sweeps B ∈ {1, 32}.
