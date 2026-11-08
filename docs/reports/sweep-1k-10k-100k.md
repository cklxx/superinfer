# Sweep: 1K / 10K / 100K prompts at concurrency 1–16, 4×H200 SXM, 2026-11-08

`SWEEP: 15 cells x 3 runs, 1,680 requests, 0 failed. Knee at 1K-c8: 557.12 tok/s on run 2,
541.33 tok/s on the three-run median. The driver printed ttft_p95 and itl_p50 as n/a; both exist
in the result JSONs, so section 3 carries the corrected table. Two extras failed as configured;
the gsm8k cell was re-run by hand and the real-al cell was re-run with a longer warm-up.`

One rented 4×H200 SXM node ran the fifteen-cell plan (three prompt lengths × concurrency 1, 2, 4,
8, 16), three bench runs per cell, on one server boot. Every number below is MEASURED from the
result files pulled back from the node; the driver's own output is quoted verbatim so the
`SWEEP:` lines can be checked against the files.

## 1. What was rented

| | |
| --- | --- |
| Vast.ai offer | 48063996 (search filters: 4× H200 SXM, `bw_nvlink >= 450`, `reliability2 >= 0.98`, `disk_space >= 700`, `dph_total <= 30`) |
| Offer `dph_total` | $28.9505/h |
| Geolocation | Japan, JP |
| Instance | 59648082, label `sweep-1k-10k-100k` |
| Billed rate | $29.388706140350877/h (`dph_base` $28.94736842105263 + 700 GB rented disk) |
| Start | 2026-11-08T01:28:34Z (epoch 1794101314.191712) |
| Machine / host | 137442 / 432545, reliability2 0.9944841, inet_down 6011.3 Mbps |
| Host hardware | 2× Intel Xeon Platinum 8580, 240 CPUs, ~2015 GiB RAM, 4× H200 SXM 143.8 GB, NV18 all-to-all, driver 595.91.07, CUDA 13.2, compute capability 9.0 |
| Image | `vllm/vllm-openai:v0.32.0@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34` |
| Wheel | `vllm-0.32.1rc1.dev537+g51d2a8559`, installed into `/data/venv` |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash`, revision `314113f8a7dadb388215396ba5fbee2c610a04d6`, 475 GiB, 90 files |
| Serve config | TP 4, `max_num_seqs 16`, `max_num_batched_tokens 4096`, `max_model_len 1048576`, dspark k=5, `rejection_sample_method=standard` |

Provenance: the driver and plan were taken from commit `3625ce9bd` ("tools/sweep: pin the real
DSpark serve command and cap cells at max_num_seqs"), which is the head of open PR #517 and is
**not** an ancestor of `main` at run time (`origin/main` was `d7c4a3170`, whose plan has 18 cells
including c32 and an unpinned 64-seq serve config). The fifteen-cell plan used here exists only
on that branch. The task said "main at 3625ce9bd or later"; since the commit is not on main, the
commit itself was checked out and run.

## 2. The dry run and the run

Both were executed on the node from `/data/si` (the overlay checkout of `3625ce9bd`). The
`--dry-run` was run first with the same output directory:

```text
PLAN: cells=15 extras=3 budget_min=165
RUN: vllm bench sweep serve --serve-cmd vllm serve --port 8000 --bench-cmd vllm bench serve --port 8000 --serve-params /data/tmp/sweep/serve-params.json --bench-params /data/tmp/sweep/bench-params.json --output-dir /data/tmp/sweep/results --experiment-name sweep-1k-10k-100k --server-ready-timeout 900
SWEEP-RUN: SKIP(dry-run) log=/data/tmp/sweep/sweep.log
RUN: python superinfer/bench/real_load/real_load.py prepare /data/tmp/sweep/real160 http://127.0.0.1:8000
EXTRA: step=real160-p95 SKIP(dry-run) log=extra-real160-p95.log
RUN: python superinfer/bench/q1_gsm8k.py run --eval tests/evals/gsm8k/gsm8k_eval.py --label c1 --output /data/tmp/sweep/gsm8k-c1.json --num-questions 250 --max-concurrency 1
EXTRA: step=gsm8k-c1 SKIP(dry-run) log=extra-gsm8k-c1.log
RUN: bash superinfer/spec_graph/h200_rejection_ab.sh /data/tmp/sweep/real-al
EXTRA: step=real-al SKIP(dry-run) log=extra-real-al.log
PLAN-DONE: elapsed_min=0.0
```

The real run, verbatim (`/data/tmp/sweep/run.log`):

```text
PLAN: cells=15 extras=3 budget_min=165
RUN: vllm bench sweep serve --serve-cmd vllm serve --port 8000 --bench-cmd vllm bench serve --port 8000 --serve-params /data/tmp/sweep/serve-params.json --bench-params /data/tmp/sweep/bench-params.json --output-dir /data/tmp/sweep/results --experiment-name sweep-1k-10k-100k --server-ready-timeout 900
SWEEP-RUN: FAIL rc=1 log=/data/tmp/sweep/sweep.log
SWEEP: cell=100K-c1 ttft_p50=3643.12ms ttft_p95=n/a itl_p50=n/a tput=60.20tok/s completed=8 MEASURED(100K-c1.json)
SWEEP: cell=100K-c16 ttft_p50=22856.84ms ttft_p95=n/a itl_p50=n/a tput=99.98tok/s completed=16 MEASURED(100K-c16.json)
SWEEP: cell=100K-c2 ttft_p50=2228.20ms ttft_p95=n/a itl_p50=n/a tput=90.09tok/s completed=8 MEASURED(100K-c2.json)
SWEEP: cell=100K-c4 ttft_p50=3405.94ms ttft_p95=n/a itl_p50=n/a tput=97.72tok/s completed=8 MEASURED(100K-c4.json)
SWEEP: cell=100K-c8 ttft_p50=9590.56ms ttft_p95=n/a itl_p50=n/a tput=111.67tok/s completed=8 MEASURED(100K-c8.json)
SWEEP: cell=10K-c1 ttft_p50=604.66ms ttft_p95=n/a itl_p50=n/a tput=157.84tok/s completed=16 MEASURED(10K-c1.json)
SWEEP: cell=10K-c16 ttft_p50=816.86ms ttft_p95=n/a itl_p50=n/a tput=299.40tok/s completed=32 MEASURED(10K-c16.json)
SWEEP: cell=10K-c2 ttft_p50=644.87ms ttft_p95=n/a itl_p50=n/a tput=204.45tok/s completed=16 MEASURED(10K-c2.json)
SWEEP: cell=10K-c4 ttft_p50=649.95ms ttft_p95=n/a itl_p50=n/a tput=253.06tok/s completed=16 MEASURED(10K-c4.json)
SWEEP: cell=10K-c8 ttft_p50=1268.34ms ttft_p95=n/a itl_p50=n/a tput=330.05tok/s completed=16 MEASURED(10K-c8.json)
SWEEP: cell=1K-c1 ttft_p50=215.81ms ttft_p95=n/a itl_p50=n/a tput=200.55tok/s completed=80 MEASURED(1K-c1.json)
SWEEP: cell=1K-c16 ttft_p50=447.15ms ttft_p95=n/a itl_p50=n/a tput=241.44tok/s completed=96 MEASURED(1K-c16.json)
SWEEP: cell=1K-c2 ttft_p50=161.23ms ttft_p95=n/a itl_p50=n/a tput=338.07tok/s completed=80 MEASURED(1K-c2.json)
SWEEP: cell=1K-c4 ttft_p50=276.15ms ttft_p95=n/a itl_p50=n/a tput=384.80tok/s completed=80 MEASURED(1K-c4.json)
SWEEP: cell=1K-c8 ttft_p50=311.42ms ttft_p95=n/a itl_p50=n/a tput=557.12tok/s completed=80 MEASURED(1K-c8.json)
SWEEP-KNEE: cell=1K-c8 tput=557.12tok/s MEASURED(1K-c8.json)
RUN: python superinfer/bench/real_load/real_load.py prepare /data/tmp/sweep/real160 http://127.0.0.1:8000
EXTRA: step=real160-p95 FAIL rc=1 log=extra-real160-p95.log
RUN: python superinfer/bench/q1_gsm8k.py run --eval tests/evals/gsm8k/gsm8k_eval.py --label c1 --output /data/tmp/sweep/gsm8k-c1.json --num-questions 250 --max-concurrency 1
EXTRA: step=gsm8k-c1 FAIL rc=1 log=extra-gsm8k-c1.log
RUN: bash superinfer/spec_graph/h200_rejection_ab.sh /data/tmp/sweep/real-al
EXTRA: step=real-al PASS log=extra-real-al.log
PLAN-DONE: elapsed_min=68.6
```

`SWEEP-RUN: FAIL rc=1` is a missing bench dependency, not a failed or lost run: `pandas` is
absent from `/data/venv`, so `vllm bench sweep serve` raised `ImportError: Please install
vllm[bench]` and the wrapper logged `RuntimeError: The script was terminated early. Use
--resume` in `sweep.log`. All 45 runs completed and wrote their JSONs before that; the sweep
window (first to last run `date` in the result files) is 02:03:35–02:43:41 UTC. The driver then
crashed in its final `self_destruct` step with
`FileNotFoundError: [Errno 2] No such file or directory: 'vastai'` (the CLI is not installed on
the host); the instance was destroyed from the client instead (section 7).

## 3. Corrected table

The driver's `SWEEP:` lines read `bench/<cell>.json`, and those paths were pre-created as
symlinks to the **third** run's JSON (the workaround for `vllm bench sweep serve` appending its
own `--result-dir/--result_filename` and overwriting each run). So the quoted `SWEEP:` lines are
run 2; the table below is the median of all three runs, computed from the 45
`results/sweep-1k-10k-100k/SERVE--dspark-tp4-pinned-BENCH--<cell>/run=0..2.json` files. Each run
completed every request it was given: 560 requests per full pass, 1,680 total, 0 failed.

| Cell | tok/s median (min–max) | TTFT p50 | TTFT p95 | ITL p50 | ITL p95 | Done | AL | Accept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1K-c1 | **190.57** (180.53–200.55) | 292.75 ms | 341.54 ms | 8.76 ms | 11.19 ms | 80 | 2.152 | 23.05% |
| 1K-c2 | **338.07** (295.26–347.26) | 161.23 ms | 249.69 ms | 10.17 ms | 10.87 ms | 80 | 2.120 | 22.40% |
| 1K-c4 | **399.59** (384.80–415.11) | 276.15 ms | 535.05 ms | 12.55 ms | 17.32 ms | 80 | 2.157 | 23.14% |
| 1K-c8 | **541.33** (519.22–557.12) | 318.99 ms | 740.25 ms | 15.70 ms | 189.88 ms | 80 | 2.177 | 23.53% |
| 1K-c16 | **163.06** (145.92–241.44) | 630.20 ms | 1051.40 ms | 191.21 ms | 294.13 ms | 96 | 2.187 | 23.73% |
| 10K-c1 | **159.60** (157.84–182.17) | 603.86 ms | 611.17 ms | 8.71 ms | 9.08 ms | 16 | 2.141 | 22.83% |
| 10K-c2 | **205.72** (204.45–205.73) | 646.21 ms | 820.76 ms | 10.19 ms | 12.17 ms | 16 | 2.140 | 22.79% |
| 10K-c4 | **266.95** (253.06–268.87) | 654.38 ms | 1829.93 ms | 12.62 ms | 202.07 ms | 16 | 2.321 | 26.41% |
| 10K-c8 | **325.38** (316.40–330.05) | 1268.34 ms | 3880.87 ms | 15.77 ms | 204.26 ms | 16 | 2.250 | 24.99% |
| 10K-c16 | **168.56** (165.67–299.40) | 1564.98 ms | 7709.09 ms | 192.75 ms | 223.57 ms | 32 | 2.192 | 23.85% |
| 100K-c1 | **76.82** (60.20–87.28) | 2076.85 ms | 3667.65 ms | 8.80 ms | 9.17 ms | 8 | 2.577 | 31.53% |
| 100K-c2 | **94.20** (90.09–98.33) | 2228.20 ms | 4027.82 ms | 10.40 ms | 113.40 ms | 8 | 2.254 | 25.07% |
| 100K-c4 | **103.14** (97.72–109.10) | 3405.94 ms | 7739.70 ms | 12.96 ms | 114.50 ms | 8 | 2.076 | 21.52% |
| 100K-c8 | **98.61** (96.98–111.67) | 10340.69 ms | 18367.85 ms | 110.93 ms | 115.69 ms | 8 | 2.066 | 21.31% |
| 100K-c16 | **102.07** (99.98–113.10) | 22393.03 ms | 36689.10 ms | 112.90 ms | 116.66 ms | 16 | 2.161 | 23.22% |

AL = acceptance length = 1 + accepted tokens / drafts, from the server's own counters
(`spec_decode_*` in each JSON). Accept = acceptance rate = accepted / drafted, in percent. Both
are the standard-rejection sampler under live traffic, not the synthetic 3.51 the bench plan
forces elsewhere.

What the table says:

- **Knee.** Throughput rises through c8 at 1K and 10K, then **falls** at c16 — 1K 541.33 → 163.06
  tok/s, 10K 325.38 → 168.56 tok/s. The inversion is not a typo: every run of both c16 cells is
  low except 10K-c16 run 2 (299.40 tok/s, 1.8× its own median). Throughput is flat from c4 at
  100K (~100 tok/s). The knee is 1K-c8 either way the data is read (median or run 2).
- **100K is latency-bound.** TTFT p50 grows 2.1 s → 22.4 s from c1 to c16 while throughput stays
  ~100 tok/s; c1 has the highest AL (2.577) and the highest run-to-run spread (60.20–87.28).
- **AL is flat across cells** at 2.07–2.58, mean ~2.2, and does not degrade with concurrency. The
  server's speculative path is doing real work (23% of drafts accepted is consistent with a mean
  accepted length of ~2.2 at k=5). These are random-token prompts, so this is a lower bound on
  served acceptance, not a representative number: real agent traffic measured 3.417 (section 5).
- **c16 cells are noisy** in every statistic, not just throughput: 1K-c16's ITL p50 is 191 ms
  against 16 ms at c8, and its three throughputs span 145.92–241.44. Treat c16 numbers as a
  direction, not a value.

## 4. Why the driver printed n/a for p95 and ITL

`tools/sweep/run_plan.py::_percentile` looks for `percentiles_ttft_ms` / `percentiles_itl_ms` as
`[[pct, value], ...]` pairs. This wheel's result JSON has no such key; it emits flat
`p50_ttft_ms`, `p90_ttft_ms`, `p95_ttft_ms`, `p99_ttft_ms` (and the same for `itl`, `tpot`,
`e2el`). TTFT p50 falls back to `median_ttft_ms`, which is why only that column is filled; p95
and ITL have no fallback and print `n/a`. The values are present in every JSON and are what the
table above reads. No rerun was needed to recover them.

## 5. The three extras

All three ran as post-sweep steps (the bench wrapper had already killed the sweep's server).
The plan's commands and outcomes, verbatim from the run log, are in section 2. What each one did:

**real160-p95 — structural failure, not re-run.** The plan's command is
`real_load.py prepare` only. `prepare` validates the config and writes the client files; it
never starts load, and `real_load.py`'s launch check requires `{out}/serve.log`, which the
`prepare` path does not produce. The step exited 1 with `FileNotFoundError: serve.log` and no
requests were sent. Even had it run, `real_load.py` additionally demands a client venv matching
`client-freeze.txt` exactly, which `/data/ax` does not satisfy. The p95 TTFT of the real160
workload therefore still does not exist; this run did not produce one.

**gsm8k-c1 — path failure, re-run by hand, accuracy 0.988.** The driver put `/data/ax/bin`
first on `PATH`, so `python` resolved to the client venv, which has no `vllm.assets`:
`ModuleNotFoundError: No module named 'vllm.assets'`. Re-running the identical command with the
runtime interpreter, `/data/venv/bin/python -I`, against a server started from the same
`serve-cmd.txt` argv, produced:

```text
Q1-RUN c1 accuracy=0.9880 invalid=0 n=250
```

(247/250 correct, 250 answered, none unparsable; artifact `gsm8k-c1-manual.json`). The server log
during that run shows the same standard-rejection path under real load with AL 4.36 / 4.33 and
per-position acceptance 0.886 / 0.750 / 0.666 / 0.572 / 0.461, plus 89.3% prefix-cache hit rate;
`/metrics` afterwards: 8,402 drafts, 27,885 accepted tokens, 36,330 generated tokens, 249 stops
and 1 length cutoff. So the gsm8k quality number and the sweep's serving numbers come from the
same pinned stack.

**real-al — passed but measured nan, re-run with a longer warm-up.** The first pass reported
`EXTRA: step=real-al PASS`, but the AL was nan: the script opens the CUDA capture window at
`health + WARM` with `WARM=150` s, and agentx had not started drawing traffic yet (its load
began around 190 s after health), so the 30-second window contained 0 drafts. The re-run changed only `WARM` to
450 s (`/data/tmp/sweep/real-al2`, `extra-real-al2.log`). Results:

```text
AL synthetic: 3.493 over 300 drafts in the profiled window
AL standard: 3.417 over 295 drafts in the profiled window
```

The synthetic side reproduces the forced 3.51 acceptance within the window (300 drafts, the
`cudaProfilerApi` capture cap the script sets), which validates the script's AL arithmetic on
this stack. The standard side is the served number on the same real workload the rest of our
agent numbers use (`semianalysis_cc_traces_weka_062126`, c1, 900 s). It is well above the sweep's
2.07–2.58, as expected: random-token prompts give the drafter nothing to copy, while real agent
traffic is far more repetitive. Both
sides profiled the server alone under nsys; `step_timeline.py` produced its per-graph launch
summary in this re-run. The first attempt had failed with
`sqlite3.OperationalError: no such table: CUPTI_ACTIVITY_KIND_KERNEL` — the same empty-capture-window
cause, since a trace with no GPU work in it has no kernel table.

## 6. Limitations

- One node, one day, three runs per cell. The run-to-run spread is large enough that
  c1-to-c2-sized deltas (e.g. 100K-c1 76.82 vs 100K-c2 94.20) are inside the noise of some cells;
  only the c8 knee and the c16 drop are clearly outside it.
- The c16 inversion is unexplained. `max_num_seqs` is 16, so c16 is the only cell that saturates
  the configured sequence cap; 10K-c16's run 2 is 1.8× its own median, which suggests a
  warm-up/cache effect rather than a steady-state number. Treat all c16 cells as provisional.
- The driver's run=2 provenance (section 3) means the `SWEEP:` lines are not medians even where
  they look like them. The table, not the lines, is the aggregate.
- The real160 p95 remains unmeasured (section 5), and the real-al AL is over a 300-iteration
  capture window, not the full 900 s benchmark. The sweep's own AL values are from random-token
  prompts and understate served acceptance by roughly a third against real traffic (2.2 vs 3.42).
- `vllm bench sweep serve` could not finish cleanly because `pandas` is missing from the runtime
  venv; `pip install vllm[bench]` (or adding pandas) would let the wrapper exit 0 and would also
  have made the extras' environment identical to a stock bench box.

## 7. Cost

Credit before the instance was created: **$77.59130303496227** (read in the same shell
immediately before the create call). Credit settled after destroy: **$7.001615527960439**.
Dollars paid: **$70.58968750700183** for an instance alive from 2026-11-08T01:28:34Z to
2026-11-08T03:45:30Z (2h16m56s, 2.2822 h), on a credit-only account. An immediate post-destroy
reading was $8.910266427959868; Vast's final metering settled $1.908651 more, and the balance was
re-read at 06:35Z with no instances running. At the billed $29.388706140350877/h, 2.2822 h of
rent is $67.07, so $3.52 (5.0%) is not explained by the quoted rate; Vast's invoice line items
are not readable with this API key (`billing_read` permission is not granted), so the remainder
is not itemized and may include late settlement from earlier rentals on the account. The settled
delta, not the rate arithmetic, is what was paid.

The driver's `self_destruct` could not run (no `vastai` binary on the host), so the client
destroyed instance 59648082 explicitly at 03:45:15Z and `vastai show instances` was re-read
afterwards, returning an empty list.
