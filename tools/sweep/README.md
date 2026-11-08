# The AA workload sweep: what each cell is, and how each number maps

`tools/sweep/run_plan.py` makes the **workload** the cell and **concurrency** a separate
axis. Every cell is one of Artificial Analysis's four performance workloads at one
concurrency level, and every result JSON is reduced to the AA metrics per request.

The definitions below are from
[AA's performance benchmarking methodology](https://artificialanalysis.ai/methodology/performance-benchmarking).
They are also printed at the top of every run as `AA-MAP:` lines, so the run log carries
the mapping next to the numbers.

## The four workloads

| AA workload | AA definition | Our cells | Status |
| --- | --- | --- | --- |
| 1K input | ~1,000 input tokens and at least 1,000 answer tokens | `aa-1k-c<c>` | runnable, shape match |
| 10K input | ~10,000 input tokens and at least 1,500 answer tokens | `aa-10k-c<c>` | runnable, shape match |
| 100K input | ~100,000 input tokens and at least 2,000 answer tokens | `aa-100k-c<c>` | runnable, shape match |
| Vision | one 1-megapixel image plus ~1,000 input tokens, 1,000 output tokens | — | **NOT-AA**, see below |

The plan's `aa.workloads` fixes the four ids (`1k`, `10k`, `100k`, `vision`) and their
lengths; `aa.concurrency` is the separate axis. Cells are the Cartesian product of the
runnable workloads and the concurrency list, named `aa-<workload>-c<concurrency>`.

### Why the vision workload is NOT-AA

The pinned serve sets `language_model_only: true`, `vllm bench serve`'s datasets are
text-only, and the plan has no image input path. A 1 MP vision request cannot be issued,
so the driver prints:

```text
NOT-AA: workload=vision reason=the pinned serve sets language_model_only=true, ...
```

No vision number is produced or inferred. If the stack is ever served with vision enabled
and the bench gains an image dataset, the workload can be added as a runnable cell.

## Load scenarios

| AA scenario | AA | Our cells | `aa_scenario_published` |
| --- | --- | --- | --- |
| Single prompt | one request at a time | every runnable workload at `c=1` | `true` |
| Parallel prompts | 10 concurrent requests on the 1K workload | `aa-1k-c10` | `true` |
| Throughput axis (ours) | not an AA scenario | every other cell (`c=4,8,16`, 10K/100K at `c=10`) | `false` |

`AA-CELL` lines state `scenario=` and `aa_scenario_published=`. A cell with
`aa_scenario_published=false` is still an AA workload measured with AA metrics, but the
concurrency is our extension and AA publishes no comparable load scenario for it. Even a
`true` cell is AA-shaped rather than an AA headline, because the prompts are not AA's
(the deviations below apply to every cell).

## Metric mapping

The `AA-CELL` line is built per request from the `--save-detailed` arrays (`ttfts`,
`itls`, `output_lens`, `input_lens`), then reduced with P50 over the requests in the cell.
The summary fields (`median_ttft_ms`, `median_tpot_ms`, ...) are not used for the AA
metrics; they feed the separate `THROUGHPUT:` line only.

| AA metric | AA definition | Our source | Mapping |
| --- | --- | --- | --- |
| TTFT | request sent to first token (the first reasoning token for reasoning models) | `ttfts[i] x 1000`, P50 | same definition and units; window differs |
| Output speed | `(total tokens - first chunk tokens) / (final chunk time - first chunk time)` | `(output_lens[i] - 1) / sum(itls[i])`, P50 | exact for one-token chunks; the first chunk is assumed to be one token, and `chunk_gap` counts requests where chunk and token counts disagree |
| Total response time (100 output tokens) | `TTFT + 100 / output_speed` | same formula on each request, P50 | derived from the measured per-request values |
| End-to-end response time | time for the full response | `ttft + sum(itls[i])`, P50 | same definition and units |
| Time to first answer token | time to the first answer token after any thinking | — | **NOT-AA**: the bench client records no reasoning/answer boundary |
| Answer tokens | the workload minimums are on *answer* tokens | provider `completion_tokens` (total) | **NOT-AA**: no reasoning/answer split; `output_tokens_p50` checks the total and every line carries `answer_tokens=unverified` |
| ITL | inter-token latency | `median_itl_ms`, diagnostic | not an AA headline metric |

### Deviations a reader must apply

- **Prompt content.** AA runs a unique generated long-form prompt. This sweep uses vLLM's
  `random` dataset at the same token length, so the *shape* matches and the content does
  not. The number is AA-shaped, not an AA headline.
- **Window.** AA publishes P50 over the trailing 72 hours (14 days for 100K). This sweep
  reports P50 over requests in one boot; the shipped plan runs one measured pass per
  cell (`runs=1`) to stay inside the time budget. If `runs` is raised, the driver reads
  the sweep's per-run files, pools the requests and medians the per-run summaries, and
  the `AA-CELL` line states `runs=N`. More passes narrow the window but do not change
  the definitions.
- **Tokens.** Output tokens are the serving stack's provider-reported count from `usage`,
  which matches AA's current practice, not a client-side re-tokenization.
- **Reasoning.** The completion count includes any reasoning tokens. If the model emits
  reasoning, the output-speed and TTFT numbers still follow AA's definitions (reasoning
  deltas are timed as output), but the answer-token minimum is unverified.

## NOT-AA rules

The driver never substitutes a guess for a measurement. It prints `NOT-AA` with the
reason in four cases:

1. the workload cannot be issued at all (vision on the language-only pin);
2. a planned cell has no result JSON (failed or not run; see `sweep.log`);
3. the result has no per-request data (run failed, or `save_detailed` is off);
4. the measured shape misses AA's definition: input P50 outside +/-10% of the workload's
   input length, or output P50 below the AA answer minimum.

A shape failure prints the measured counts, so the reason is checkable. It does not print
an AA metric for that cell.

## Running it

```bash
python tools/sweep/run_plan.py --plan tools/sweep/plan.json --out /data/tmp/sweep
python tools/sweep/run_plan.py --plan tools/sweep/plan.json --out /tmp/s --dry-run
```

The dry run writes `serve-params.json` and `bench-params.json` and prints the `AA-MAP:`
and `NOT-AA:` lines without touching a GPU. `bench_common.save_detailed` must stay `true`;
without it every cell prints `NOT-AA` for missing per-request data.

The extras (`real160-p95`, `gsm8k-c1`, `real-al`) are unchanged and run after the sweep.
They are not AA measurements.
