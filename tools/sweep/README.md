# The AA workload sweep: what each cell is, and how each number maps

`tools/sweep/run_plan.py` makes the **workload** the cell and **concurrency** a separate
axis. Every cell is one of Artificial Analysis's text performance workloads at one
concurrency level, and every result JSON is reduced to the AA metrics per request.

The definitions below are from
[AA's performance benchmarking methodology](https://artificialanalysis.ai/methodology/performance-benchmarking).
They are also printed at the top of every run as `AA-MAP:` lines, so the run log carries
the mapping next to the numbers.

## The four workloads

| AA workload | AA definition | Our cells | Status |
| --- | --- | --- | --- |
| 1K input | ~1,000 input tokens | `aa-1k-c<c>`, fixed 1,000 output tokens (ours) | runnable, shape match |
| 10K input | ~10,000 input tokens | `aa-10k-c<c>`, fixed 1,500 output tokens (ours) | runnable, shape match |
| 100K input | ~100,000 input tokens | `aa-100k-c<c>`, fixed 2,000 output tokens (ours) | runnable, shape match |
| Vision | one 1-megapixel image plus input text | — | **NOT-AA**, see below |

The plan's `aa.workloads` fixes the four ids (`1k`, `10k`, `100k`, `vision`) and their
lengths; `aa.concurrency` is the separate axis and includes an explicit `c=10` level.
Cells are the Cartesian product of the runnable workloads and the concurrency list,
named `aa-<workload>-c<concurrency>`.

The fixed output lengths (1,000 / 1,500 / 2,000) are **ours**. The old "at least
1,000/1,500/2,000 answer tokens" thresholds are not in AA's current methodology. The
sweep enforces its fixed length per successful request through
`--custom-output-len`, and labels the count `answer_tokens=unverified` because the
client cannot split reasoning from answer tokens.

### Why the vision workload is NOT-AA

The pinned serve sets `language_model_only: true`, `vllm bench serve`'s datasets are
text-only, and the plan has no image input path. A 1 MP vision request cannot be issued,
so the driver prints:

```text
NOT-AA: workload=vision reason=the pinned serve sets language_model_only=true, ...
```

No vision number is produced or inferred. A skipped workload is a documented exclusion,
not a failed cell.

## Prompts

Prompts come from the custom JSONL files built by the benchmark dataset work:
`tools/benchsuite/data/aa-prompts-{1k,10k,100k}.jsonl.gz`, decompressed under
`--out/prompts/` (the custom loader only accepts a `.jsonl` path). The plan's
`prompt_file` entries name the shipped `.gz` files; plain `.jsonl` is also accepted when
present. `prompt_dir` points at their directory.

- `vllm bench serve --dataset-name custom --dataset-path <file>` is used; the random
  dataset is no longer involved.
- `--custom-output-len` is the workload's fixed output length.
- `--skip-chat-template` is set for `openai-chat`, so the prompt reaches the endpoint as
  written by the dataset builder.
- `no_oversample` is on. The driver refuses a file with fewer unique prompts than
  `num_prompts`; it never repeats a prompt to fill the count.
- pandas is required by the custom loader. The driver imports it in the serving venv
  before any GPU work and fails fast if it is missing.

## Sampling

The plan's `sampling` block is applied to every bench cell: `temperature: 0.6` and
`top_p: 1`, AA's performance-methodology rule for reasoning models. The model-specific
lab-recommended value for DeepSeek V4.1 Flash 1017 is unverified, and the block says so.

`vllm bench serve` exposes `--temperature` and `--top-p` for openai-compatible backends
(`vllm/benchmarks/serve.py:1889-1912`). Its `sampling_params` merge into `extra_body`
(`serve.py:2228-2241`), and `async_request_openai_chat_completions` sends `extra_body`
in the chat payload (`vllm/benchmarks/lib/endpoint_request_func.py:151-157`), so the
`openai-chat` backend forwards both values. The driver refuses to start if the plan's
backend is not openai-compatible, rather than letting the flags be ignored.

This matters for speculative decoding: acceptance length at T=0.6 is below greedy, so a
T=0 sweep would overstate DSpark speed relative to AA's setting. The values appear on
`SERVING:`, `AA-MAP:` and `AA-CELL:` lines and in `serving.json`.

## Load scenarios

| AA scenario | AA | Our cells | `aa_scenario_published` |
| --- | --- | --- | --- |
| Single prompt | one request at a time | every runnable workload at `c=1` | `true` |
| Parallel prompts | a concurrent workload on the 1K workload; the level is **not published** | `aa-1k-c10` (our requested level) | `false` |
| Throughput axis (ours) | not an AA scenario | every other cell (`c=4,8,16`, 10K/100K at `c=10`) | `false` |

AA publishes that it measures single and parallel prompts; it does not publish the
parallel concurrency level. `c=10` is our requested value, not an AA-published one, so
the `aa-1k-c10` line is `scenario=parallel aa_scenario_published=false`. `AA-CELL` lines
state `scenario=`, `aa_scenario_published=` and `config=`. A cell with
`aa_scenario_published=false` is still an AA workload measured with AA metrics, but the
concurrency is our extension. Even a `true` cell is AA-shaped rather than an AA
headline, because the prompts are not AA's.

## Metric mapping

The `AA-CELL` line is built per request from the `--save-detailed` arrays (`ttfts`,
`itls`, `output_lens`, `input_lens`, `errors`), then reduced over the requests in the
cell. Summary fields (`median_ttft_ms`, `median_tpot_ms`, ...) feed only the separate
`THROUGHPUT:` line.

| AA metric | AA definition | Our source | Mapping |
| --- | --- | --- | --- |
| TTFT | request sent to first token (the first reasoning token for reasoning models) | `ttfts[i] x 1000`, P50 over successful requests | same definition and units; window differs |
| Output speed | output tokens including reasoning / full request duration including TTFT | `output_lens[i] / (ttfts[i] + sum(itls[i]))`, P50 and mean over **all** requests | same definition; failed, 429 and timed-out requests are 0 tok/s and stay in N |
| Total response time (100 output tokens) | `TTFT + 100 / output_speed` | same formula per successful request, P50 | derived from the measured values |
| End-to-end response time | time for the full response | `ttft + sum(itls[i])`, P50 over successful requests | same definition and units |
| Time to first answer token | time to the first answer token after any thinking | — | **NOT-AA**: the client records no reasoning/answer boundary |
| Answer tokens | not an AA methodology minimum | fixed `custom_output_len`; successful requests must hit it exactly | **ours**; `answer_tokens=unverified` because there is no reasoning/answer split |
| ITL | inter-token latency | `median_itl_ms`, diagnostic | not an AA headline metric |

The cell also prints `failed=`, `http_429=`, `timeout=` and `error_rate=` derived from
the `errors[]` strings. A request that fails on the endpoint's side counts as 0 tok/s,
so a column of fast successes cannot hide endpoint failures. Classification matches
status-code and exception-type patterns, not a bare `429`: a traceback with a source
`line 429` is `failed`, not `http_429`. File/connection errors also count as `failed`.

`max_error_rate` (plan, default `0.0`; the shipped plan sets `0.01`) makes a cell
`SWEEP-FAIL` when `(failed + http_429 + timeout) / requests` exceeds it. An all-failed
cell therefore cannot print as `AA-CELL` and exit 0. A successful request that misses
the fixed output length is also `FAIL`. Client-side failures are not separately
distinguished; the counts make the assumption visible.

### Deviations a reader must apply

- **Prompt content.** AA runs its own generated long-form prompts. This sweep uses the
  shared `aa-prompts` custom files at the same token lengths, so the *shape* matches and
  the content does not.
- **Window and aggregation.** AA's endpoint value is the mean of run medians over 5
  days, with runs every 6 hours. This sweep reports over requests in one boot; the
  shipped plan runs one measured pass per cell (`runs=1`). If `runs` is raised, the
  driver reads the sweep's per-run files, pools the requests and medians the per-run
  summaries, and the line states `runs=N`. Both windows still differ, so the printed
  `AA-MAP: aggregation=` line labels this a deviation.
- **Tokens.** Output tokens are the serving stack's provider-reported count from `usage`,
  which matches AA's current practice.
- **Reasoning.** The completion count includes reasoning tokens. TTFT and output speed
  follow AA's definitions, but the answer-token count remains unverified.

## Serving configuration

The config is explicit and recorded, never inherited by accident. `plan.json` carries a
`serving` block:

- `mode` is `overlay` or `stock`. `--serving stock|overlay` overrides it. A stock-wheel
  baseline is an explicit, labelled choice (`config=dspark-tp4-stock@<wheel>`), not a
  fallback when the overlay fails. Before labelling a stock run the driver hashes the
  venv's vLLM files against the wheel's `RECORD`; if overlaid files are present the
  config becomes `<name>-stock-env-on-overlaid-venv@<wheel>` and a `SERVING: WARNING`
  says it is not a stock wheel. A venv whose check cannot run is labelled
  `<name>-stock-unverified@<wheel>` with a `could not verify` warning, never plain
  `stock`.
- `venv_py` is the runtime venv (`{VENV_PY}` takes the env var). The `vllm` executable is
  `<venv>/bin/vllm`; the driver no longer runs whatever `vllm` is first on `PATH`.
- `env` is an explicit map and `_source` records where every value comes from. A value
  with no source is not applied: it stays at the code default and the `SERVING:` line
  prints `default <KEY>`. This is how `VLLM_USE_RUST_FRONTEND=1` (default `False` in
  `vllm/envs.py:167`) is justified: the benchmark recipe sets it
  (`superinfer/pins.yaml:60`, `superinfer/docs/serving-recipe.md:156`, the run-52 and
  baseline launch scripts), and the source string is printed and written to
  `serving.json`.
- The `SUPERINFER_*` values are explicit. The default-on switches are set to `1`, which
  matches the SM90 default only when `superinfer` is importable; the generated
  `PYTHONPATH` symlink makes it so, and the `SERVING:` line records that provenance.
  `SUPERINFER_ATTN_LAYER` and `SUPERINFER_ATTN_MHC_STATS` are `0`, matching their
  `default_on=False` call sites. For stock, the `SUPERINFER_*` switches are not applied
  and the line says so.
- Inherited `VLLM_*` and `SUPERINFER_*` variables are removed from the child
  environment before the map is applied. A real run **refuses to start** when an ambient
  key of either prefix has no `serving._source` entry, rather than silently inheriting
  it; unset it or declare it. The driver's own `SUPERINFER_*` control variables
  (budget/notify/price/SKU/start time) are exempt. `PYTHONUNBUFFERED=1` is forced by the
  driver (source recorded as a driver requirement) so per-cell timeout parsing sees
  unbuffered logs.
- `serve` values (including the pinned `--additional-config
  '{"decode_backend":"latency_specialized"}'` from `superinfer/pins.yaml:68`) are
  recorded in `serving.json` (`serve_sources`, `serve_values`) and printed as
  `SERVING: serve <key>=<value> source=<file:line>`. The test runs the real
  `ParameterSweepItem.apply_to_cmd` and compares the emitted flag to the pin.
- The model repo and revision are recorded in `serving.json` (`model.id`,
  `model.revision`, `model.revision_source`). The revision comes from
  `superinfer/pins.yaml` and is passed as `--revision`; whether it is AA's "1017"
  release is explicitly marked unverified, not guessed.
- `show_stdout` keeps the server log instead of sending it to `/dev/null`.

Before the sweep, overlay mode runs `VENV_PY=... superinfer/align/node_check.sh
--overlay` and fails unless it prints `ALIGN-NODE PASS`. The driver prints `SERVING:`
lines, writes `out/serving.json`, and names the configuration on every `AA-CELL`,
`THROUGHPUT` and `SWEEP-FAIL` line.

## Limits and cleanup

- `vllm bench serve` exposes no per-request timeout flag; the client's aiohttp timeout is
  a fixed 6 hours (`vllm/benchmarks/lib/endpoint_request_func.py`). The driver therefore
  enforces a hard per-cell deadline (`cell_timeout_min`, default 45) and a whole-sweep
  deadline (`budget_min` × 60 s). A timed-out run is `FAIL`, not a truncated MEASURED
  number.
- `vllm serve` is started with `start_new_session=True`
  (`vllm/benchmarks/sweep/server.py:47-53`), so it lives in a different process group
  from the sweep. On a timeout the driver discovers the sweep's descendant process
  groups and sends `SIGTERM` to all of them, waits a grace period, then `SIGKILL`s
  survivors. A client timeout can no longer leave a `vllm serve` holding the GPUs.
- A `SIGTERM`/`SIGINT` is reported as `SWEEP-RUN: FAIL SIGNAL <n>` and the driver exits
  `128 + n` (143/130), not as a timeout or a bare `rc=-9`; the same process-group
  termination runs. A signal that arrives after the last extra is still recorded as a
  failure. The session launcher gates on the exit code, so both interrupts count as a
  failed step (it prints `STEP: sweep FAIL rc=143`) while remaining distinguishable from
  an ordinary failure (`rc=1`).
- When the sweep fails or times out, the extras are skipped (`EXTRA: SKIP all …`) so a
  broken sweep does not burn the remaining budget.
- Budget is checked between extras. A stop prints `BUDGET: STOP` and exits nonzero.
- On a normal return, an exception, `SIGTERM` or `SIGINT`, the driver kills the sweep
  process groups, stops the notifier and (when `self_destruct` is on) stops its own Vast
  instance with the instance-scoped `CONTAINER_ID`/`CONTAINER_API_KEY`. It never copies
  the account API key onto the host. The stop path is checked before the sweep starts.
- `OSError` from the stop path is a logged `SELF-DESTRUCT: FAIL`, not a crash.

## Result discovery

The sweep writes `results/<experiment>/SERVE--<serve>-BENCH--<cell>/run=K.json`. The
driver builds that path with the sweep's own naming rule (replicated in the driver and
tested against `vllm/benchmarks/sweep/serve.py`), matches only `run=[0-9]+.json`, and
reports `run=K.failure.json` as a failed run. A stale
`results/<experiment>` directory is refused unless `--reuse-results` is passed, so old
files can never print as `MEASURED`.

## Exit codes

`main()` returns 0 only when every runnable cell is `AA-CELL` and every extra passes.
It returns `128 + signum` (143 for SIGTERM, 130 for SIGINT) when it was interrupted,
and 1 on any of:

- `SWEEP FAIL` or `SWEEP TIMEOUT`;
- a runnable cell that is `SWEEP-FAIL` (requests below `num_prompts × runs`, an error
  rate above `max_error_rate`, a successful request missing the fixed output length, or
  a failure file);
- a runnable cell that is `NOT-AA` (no result, no per-request data, input shape miss);
- an extra that exits nonzero, times out, cannot run while required, or does not
  produce its declared output (`expect.files` / `expect.json` / `expect.regex`; a
  non-finite value such as `AL=nan` fails);
- `SIGNAL <n>` after the sweep or extras (a stopped run is never a success);
- `BUDGET: STOP`;
- a refused stale output directory;
- `SELF-DESTRUCT: FAIL`.

`--dry-run` exits 0 without touching a GPU; missing prompt files are reported as
`PROMPTS: MISSING` but do not fail the dry run.

## Extras

The extras run after the sweep, each under its own timeout (`step.timeout_min`, else
`extra_timeout_min`, default 60 minutes). The shipped plan carries no `real-al` step: it
fails under the overlay environment and needs agentx/nsys. `real160-p95` and `gsm8k-c1`
need a live `:8000`; the sweep's server is stopped by then, so they are
`optional: true` and print `NOT-RUN optional` instead of being silently reported as
passes. A `needs_server` step without `optional: true` prints `NOT-RUN required`,
appends `EXTRA NOT-RUN <name>`, and fails the run. A failed sweep skips the extras
entirely.

## Running it

```bash
VENV_PY=/path/to/runtime-venv/bin/python \
  python tools/sweep/run_plan.py --plan tools/sweep/plan.json --out /data/tmp/sweep
python tools/sweep/run_plan.py --plan tools/sweep/plan.json --out /tmp/s --dry-run
```

The dry run writes `serve-params.json`, `bench-params.json` and `serving.json`, and
prints the `SERVING:`, `AA-MAP:` and `NOT-AA:` lines without touching a GPU.
`bench_common.save_detailed` must stay `true`; without it every cell prints `NOT-AA` for
missing per-request data. The tests use committed fixtures in `tools/sweep/testdata/`;
the real `aa-prompts` files come from the benchmark dataset work.
