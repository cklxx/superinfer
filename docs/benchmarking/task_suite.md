# Task Suite: Accuracy, Time, and Token Cost

`tools/benchsuite/run_suite.py` evaluates open tasks against an OpenAI-compatible
chat-completions endpoint. It reports one result per **workload × concurrency**
cell, with accuracy, full-request output speed, measured task latency,
throughput, error counts, and usage-based cost. This paired serving-regression
suite is **not Artificial Analysis's benchmark or Intelligence Index score**.

## Run the committed suite

From the repository root, using a Python 3.12 environment:

```bash
uv pip install --python .venv/bin/python -r tools/benchsuite/requirements-code.txt
.venv/bin/python -I tools/benchsuite/run_suite.py \
    --suite tools/benchsuite/suite.json --root . \
    --url http://127.0.0.1:8000 --model MODEL --out /tmp/task-suite \
    --profile aa --concurrency 1,10 \
    --price-profile deepseek-v4.1-flash-1017
```

The endpoint must already be running. No GPU is required on the client. Coding
answers execute there: install pytest and NumPy **on the client** and run
untrusted output in an isolated container. Python I/O guards are not an OS
sandbox. The sample selects model pricing explicitly; omit `--price-profile`
for `UNPRICED` results. Do not assume a price profile identifies the weights
actually served by an endpoint.

All eight workloads use one accuracy repeat; the suite-level fallback remains
`repeats: 3` for workloads without an override. Additional temperature-zero
repeats probe nondeterminism rather than independent accuracy evidence.
Fixed-shape timing cells in the separate sweep use three repeats.

| Workload | Tasks | Category proxy | Check |
| --- | ---: | --- | --- |
| `code-edit` | 69 | coding | Contract-audited expanded MBPP+ pytest checks |
| `math` | 100 | science | Exact competition answers |
| `science` | 100 | science | SciBench numeric answers, `rel_tol=0.05` |
| `tool-use` | 50 | agentic | Multi-step workflow reaches expected state |
| `repo-qa-1k` | 30 | knowledge | About 1K tokens of repository context |
| `repo-qa-10k` | 30 | knowledge | About 10K tokens of repository context |
| `repo-qa-100k` | 30 | knowledge | About 100K tokens of repository context |
| `repo-qa-closed` | 90 | knowledge | Same questions without supplied context |

Repo-QA's deterministic `.jsonl.gz` files load directly. Compare with-context
accuracy against paired closed-book questions per bucket and question kind;
public repository facts may have been memorized. The 1K bucket has only one
default-value question, so use larger buckets for per-kind comparisons. See the
[dataset specification](../../tools/benchsuite/DATASETS.md#long-context-repo-qa-set).
Category labels proxy AA v5 categories; no equal-weight headline or index score
is computed. Recorded SWE-smith speed traces remain a separate workload.

### Hosted endpoint authentication

`--api-key-env NAME` reads a bearer key from the named environment variable and
adds `Authorization: Bearer <key>` to every chat request, including tool turns.
For example, configure `TOGETHER_API_KEY` securely in the environment, then use
`--url https://api.together.ai --model deepseek-ai/DeepSeek-V4.1-Flash-1017
--api-key-env TOGETHER_API_KEY`. Pass only the variable's **name**, never the key
literal, in CLI arguments. Missing/empty variables exit **2 before HTTP work**.
Without the flag, no authorization header is added. Every request uses the
explicit `User-Agent: superinfer-benchsuite/1.0`, including deadline children,
instead of urllib's default agent.

Deadline-mode HTTP children inherit the environment and receive only the variable
name in their internal request configuration; the key is never placed in argv or
sampling/manifests. Exact key text reflected by an endpoint in answer/reasoning,
tool arguments or errors is redacted before journaling/archiving. Do not enable
third-party HTTP/debug logging that dumps credentials; the runner does not log
request authorization headers. A hash-pinned `--task-subset` file may list fewer
stable IDs than the committed session subset, including a tiny pilot selection;
all requested workload keys must still be present, with explicit empty lists for
unselected workloads. A hosted run incurs API charges and requires separate human
authorization; local auth tests do not call the hosted service.

## Evaluation profiles and overrides

Without a profile flag, the committed suite selects `default`, preserving the
previous temperature-zero behavior. Effort `default` **omits** the request field;
it does not send a literal `"default"` to the server.

| Profile | Temperature | Top-p | Reasoning effort | Completion cap |
| --- | ---: | --- | --- | ---: |
| `default` | 0 | omitted unless configured | server default, field omitted | 32,768 |
| `max` | 0 | omitted unless configured | `max` | 32,768 |
| `aa` | 0.6 | 1 | `max` | 65,536 |

An explicit `--profile` is a CLI-level settings bundle. Individual
`--temperature`, `--top-p`, `--reasoning-effort default|high|max`, and
`--max-tokens` flags override that bundle. Otherwise, workload values override
suite settings/profile defaults, which override legacy defaults. A genuine
per-task `max_tokens` constraint is still supported. **Coding rows no longer
carry the old 2,048 cap**: they inherit the resolved workload/profile budget,
including reasoning tokens. Selecting `--profile aa` raises the stock
workloads' inherited 32,768 budget to 65,536.

Every result row and cell summary records `evaluation`, including resolved
values, profile, provenance, and per-field verification. The overall
`aa_verified` remains **false**. The following distinctions were verified on
2026-11-09:

- [Intelligence methodology](https://artificialanalysis.ai/methodology/intelligence-benchmarking):
  AA uses temperature 0 for non-reasoning and 0.6 for reasoning models unless the
  model lab recommends another value. Our 0.6 is **AA's default rule; the 1017
  model-specific value is unverified**.
- [Performance methodology](https://artificialanalysis.ai/methodology/performance-benchmarking):
  top-p 1 is the single-request rule. The ordinary performance completion cap is
  65,536, subject to endpoint limits; this is **not** a published model-specific
  reasoning evaluation maximum. The evaluation rule instead uses the model
  creator's maximum, which is not verified here.
- [AgentPerf methodology](https://artificialanalysis.ai/methodology/agentperf):
  AA labels DeepSeek V4.1 Flash with highest effort `(max)`. That label is
  verified, but the exact model/server mapping is not. AgentPerf's after-first-
  token speed is a different metric from the full-request speed reported here.

Our concurrency choices, observation window, retries, task mix/weights, and
whether pinned weights match the 1017 release are not verified reproductions of
AA. No automatic retries hide failed attempts in this runner.

### Short-answer diagnostic

Optional workload `min_answer_tokens` defaults to zero. A completion below it
gets `short_answer: true`; cell summaries count the flag **without changing
scoring**. This is our diagnostic, not a requirement in AA's current methodology.
Answer tokens equal `completion_tokens - completion_tokens_details.reasoning_tokens`
when reasoning detail is reported. Otherwise the runner uses completion tokens
and records `answer_tokens_verified: false` / `answer_tokens_verification: unverified`;
it never guesses tokens from characters or chunks. Missing total completion
usage leaves the diagnostic unavailable. Tool tasks assess the final answer,
not the accumulated output of earlier tool calls.

## Concurrency, failures, and metric definitions

`--concurrency 1,10` is the default matrix; a scalar such as `--concurrency 1`
still works. Levels must be distinct positive integers. Each cell runs
separately so its wall time and token totals are not pooled with other levels.
A tool task's turns remain sequential with a fresh simulated environment.
At c=N, at most N complete task attempts hold worker slots. Coding grading also
holds its slot, so the number of simultaneous HTTP requests can be **less than N**.
Compare baseline/candidate at the **same concurrency**.

Each `SUITE` line and `summary.json` cell is a **suite diagnostic**, not an AA
headline time/cost per Intelligence Index task. AA derives time from its weighted
evaluation token profile and representative performance speed; it does not time
these proxy-suite evaluations. See the [verified AA methodology](./aa_methodology.md).
The separate scorecard composes the reference profile, sweep/replay performance,
and these machine-readable suite rows; this runner does not compute that headline.

Each diagnostic cell includes:

- `accuracy_all`: valid passes divided by **all attempted tasks**, including
  endpoint and check failures. `accuracy_valid` is secondary.
- `time_per_task`/p50 and mean: the sum of clean HTTP request spans for
  **completed tasks only**, excluding tools, queueing, grading, child startup,
  IPC, client construction, imports and response parsing. Each span starts just
  before request bytes are sent (after connection/TLS setup) and ends at the last
  received response-body byte; first-token latency is included. The reader records
  byte-arrival timestamps before parsing SSE/JSON, so local parsing cannot extend
  a completed span. `tool_time_s` separately measures simulated tool execution.
  This measurement is explicitly `DIAGNOSTIC-NOT-AA(clean-request-spans)`, not AA
  Time per Index Task. Failed/requirement-INVALID attempts cannot dilute the
  completed-latency sample; `completed`/`failed` counts accompany it. Failed
  request spans retain observed duration through failure, not a padded timeout.
  `censored_wall_s` retains the old `max(observed, timeout)` bound separately;
  HTTP 408 retains observed duration. Both client timeouts and 408 set `timed_out`;
  `client_timed_out` distinguishes them.
- Output-speed p50/mean: provider completion tokens **including reasoning**
  divided by full HTTP request duration **including TTFT**. Tool sessions sum
  request durations, excluding local tool time. Every endpoint failure,
  429, or timeout contributes speed **zero**, even if earlier turns emitted
  tokens. Incorrect but normally completed answers retain their measured speed.
  Client/check failures are excluded with `speed_excluded` counts. Missing
  required usage makes speed unavailable, not an invisibly smaller sample.
- `throughput_tok_s`: tokens from normally completed responses divided by the
  entire cell wall, including grading/journaling overhead. It is not per-request
  speed and does not count failed response tokens or only correct answers.
- `error_rate`: endpoint-failed sessions divided by attempted sessions, with
  HTTP 429 separately counted as `http_429`. Invalid-request HTTP 4xx responses
  other than 408/429 are client failures, not endpoint speed/error samples.
- Usage/completeness, short-answer, and truncation counts. A genuine attempted
  all-failure cell reports accuracy zero and error counts, not `NOT-RUN`.

TTFT is the first output token of any kind, including reasoning.
`decode_tok_s` is separately labelled, after-TTFT diagnostic speed, not the
full-request output-speed metric. `--aa-output-speed TOK_S` supplies an externally
measured c=1 speed for the separate
`DERIVED(AA-v3 formula; ours, not AA-measured; speed=...)` diagnostic. This applies
our mean completed-task output-token count to that external speed; it is neither
AA-measured latency nor our measured task wall time. Without external speed,
derived time is unavailable/`NOT-AA`; measured task time is still reported.
We do not combine cell speeds into an equal-weight AA headline.

Scoring takes the last number on the last `ANSWER:` line, then `\boxed{...}`,
then the last number in the reply. A hedged `ANSWER: 902 (or 903)` scores as
903. Exact-match likewise uses the last `ANSWER:` line; return the reference
value alone. Exact-match additionally equates complete finite decimal/scientific
literals (`1e-5` and `1e-05`) with exact decimal arithmetic; it does not extract
numbers from prose or round distinct large integers through a float.
Missing or empty requested datasets are `NOT-RUN` **and fail the
run**, rather than yielding success or fabricated zero scores.

### `SUITE` line format

Each attempted cell prints one physical line. Its prefix and trailing cell
identity are stable; `...` below stands for the intervening metric fields, not
literal output:

```text
SUITE: workload=NAME status=STATUS accuracy_all=A accuracy_valid=V ... concurrency=N
```

Fields remain in this order: workload/status, accuracy, task times and timing
label, completed/failed counts, token cost and its denominator/assumptions,
endpoint errors, throughput/output speeds, completeness counters, diagnostics,
valid/attempted counts, tasks/repeats, deadline/requirement counts, then
`concurrency=N`. Consumers must match
`concurrency=` anywhere in the line rather than assume it follows `workload=`.
Labels can contain spaces and parentheses; this is not shell-assignment syntax.
Use `summary.json` for structured values.

A passed cell uses `DIAGNOSTIC-NOT-AA(clean-request-spans)`. Failed/partial cells
retain diagnostic latency values with `FAILED-CELL-DIAGNOSTIC-NOT-AA` or
`PARTIAL-CELL-DIAGNOSTIC-NOT-AA`, **never `MEASURED`**. With no completions,
latency is `n/a` and `cost_per_task=NO-COMPLETED-TASKS`, not an apparently free task.
Its JSON cost is null, `cost_status` is `NO-COMPLETED-TASKS`, and `priced` is false;
reported usage remains available as a labelled known-usage subtotal.

Missing/empty datasets instead print:

```text
SUITE: workload=NAME concurrency=N NOT-RUN status=FAILED dataset=PATH
```

An explicitly opted-out missing workload substitutes `status=NOT-LANDED`.
`SUITE-WARN`, `SUITE-COST`, and `SUITE-COMPUTE` are separate auxiliary lines;
`SUITE-DONE`, `SUITE-FAILED`, and `SUITE-INTERRUPTED` are process-level outcomes.

### Run status and dataset resolution

`--max-error-rate` defaults to **0.0**. A cell exceeding this endpoint-failure
fraction is `status=FAILED`; a cell with zero completed requests always fails,
even with `--max-error-rate 1`. A completed but incorrect model answer is still
a successful request for this gate; accuracy is reported separately. The
process exits **3** and prints `SUITE-FAILED`, not `SUITE-DONE`, if any requested
cell fails. Exit **0** means all requested cells passed the run gate. Invalid
CLI configuration exits **2**; requirement-INVALID attempts fail the cell/run even
when other tasks complete and endpoint error tolerance is permissive. SIGINT exits
**130**. Deadline truncation exits **4**, taking precedence over ordinary failure
but not SIGINT; underlying requirement and endpoint counts remain available.

A workload absent because its data has not landed may opt out explicitly with
`"not_landed": true` in the suite. Only this explicit marker permits a missing
or empty workload without failing the run; summaries retain `NOT-LANDED`.
Missing active datasets are never silently optional.

Shipped `tools/benchsuite/...` dataset paths resolve from the checkout root,
found from the suite location or `--root` ancestors. Passing either `--root
$REPO` or the launcher's `--root $REPO/tools/benchsuite` therefore selects the
same files. Absolute dataset paths are unchanged. Other relative paths resolve
under `--root`, with a suite-file-directory fallback for portable custom suites.
Resolved paths are also used for hashes, so loading and reporting cannot differ.

### Global dispatch budget and network grace

`--deadline-min MINUTES` optionally sets one global dispatch window for all
workloads, repeats, and concurrency cells. It must be finite and positive. The
monotonic clock starts after CLI/interpreter validation, before output setup,
workload loading and requirement preflight. No cell resets it. At cutoff, no new
task or subsequent tool turn is sent. `--deadline-grace-s SECONDS` (default **120**,
finite and nonnegative) allows already-active HTTP operations to drain until the
same cutoff plus grace; zero requests immediate cancellation at cutoff.

Tasks never sent are journalled as `NOT-DISPATCHED`. A started request cancelled
at grace, or a tool session unable to start its next turn, is `TRUNCATED` with no
pass/fail score, not an endpoint failure or wrong answer. Both populations stay
outside accuracy, speed, usage-completeness, error-rate and cost denominators and
numerators. `scheduled`, `not_dispatched`, and `deadline_truncated` counts retain
coverage; the existing `truncated` count still means model output hit its token
limit. Partial reported usage remains on excluded journal rows for billing audit;
headline cost is **not** a total bill for a deadline-aborted run. Zero eligible
attempts yield unavailable accuracy/rates/cost, not invented zero scores.

Every affected cell and the run use `status=TRUNCATED-BY-DEADLINE`; partial latency
is labelled `PARTIAL-CELL`, not `MEASURED`. Later cells retain their unstarted task
identities. The runner flushes a terminal deadline record and summary and exits
**4**, printing `SUITE-TRUNCATED-BY-DEADLINE` instead of `SUITE-DONE`.

When a run budget is enabled, each HTTP operation runs in a bounded child process
using the runner's interpreter, so grace cancellation kills and reaps transport
work even during DNS, connection or header stalls. `summary.json` records
`transport_mode=isolated-http` (`direct-http` without a budget). Request latency
is measured inside the child; process startup/IPC still adds to cell wall and
reduces throughput. Compare like transport modes. A request's ordinary `--timeout`
still applies independently; ordinary timeouts before cancellation remain endpoint
failures. Answers completed during grace may be graded normally. Hidden pytest
already running is allowed its own grading timeout (120 seconds), so grading and
bounded process cleanup may extend exit beyond the HTTP grace window. This is not
an unconditional wall-clock kill of every subprocess.

### Separate grading interpreter

Use `--grader-python /absolute/path/to/grading-venv/bin/python` to select the
interpreter for both dependency-version probes and hidden pytest. The default is
the runner's own Python; relative paths are made absolute without resolving
virtualenv symlinks. The selected Python must be 3.12 or newer and have pytest for
code-edit workloads; unusable interpreters fail before HTTP work. No dependencies
are installed automatically. Keep the grading environment hash-locked separately
from the serving runtime: shipped coding rows require NumPy **2.2.6**, regardless
of the NumPy installed in the server or controller environment.

Requirement results are cached by interpreter and requirement. Missing/mismatched
requirements produce structural `requirement_invalid` counts and fail the run,
not merely a warning. These attempted checks remain in `accuracy_all`, unlike
unstarted deadline records. The selected `grader_python` is recorded in the run
summary. Existing grading isolation/guards and process timeout remain unchanged;
selecting a different interpreter does not create an OS sandbox.

## Fixed stable-ID session subset

Use the committed, stratified selection for paired session runs:

```bash
.venv/bin/python -I tools/benchsuite/build_task_subset.py --check-only
# Add these flags to run_suite.py alongside endpoint/model/output arguments:
# --concurrency 10 --task-subset tools/benchsuite/data/task-subset-aa-session.json
```

The seed `20261109` selects **340 tasks**: code 48, math/science 69 each, tool-use
34, each contextual repo-QA bucket 20, and their exact 60 closed-book twins. The
[dataset specification](../../tools/benchsuite/DATASETS.md) documents strata,
pairing and the proportional 250-minute planning rationale—not a runtime
guarantee. Use a fixed subset rather than comparing whichever tasks happened to
finish before different deadlines.

`--task-subset FILE` accepts this strict JSON schema:

```json
{
  "schema_version": 1,
  "workloads": {"math": ["math-aime-000"], "science": []},
  "dataset_hashes": {"math": "FULL_SHA256", "science": "FULL_SHA256"}
}
```

This example illustrates two workloads; **every workload in the selected suite
must appear exactly once**. Unknown/missing workloads, unknown/duplicate IDs,
non-list selections, absent/ambiguous stable dataset IDs, invalid schema versions,
and pinned dataset-hash mismatches exit **2 before endpoint work**. Hashes are
optional for custom stable-ID subsets but, when present, must cover every
workload; the committed subset pins all eight full dataset-file hashes. There is
no unpinned index-selection fallback. An explicit empty list intentionally omits
a workload, producing `SELECTED-EMPTY` rather than a missing-dataset failure.
Selection preserves dataset order, original task indices, and `task_id`. The
subset-file SHA-256 enters `manifest.json` and the resolved execution-plan hash.

## Token pricing and separate compute cost

The primary `cost_per_task` uses provider-reported usage:

```text
sum((prompt_tokens - cached_tokens - cache_write_tokens) * input_price
    + cached_tokens * cached_input_price
    + cache_write_tokens * cache_write_price
    + completion_tokens * output_price) / 1,000,000 / attempted_tasks
```

Reasoning is already included in completion tokens; it is **not added twice**.
All attempted tasks, including client HTTP 4xx failures, remain in the cost
and `accuracy_all` denominators. Reported usage from failed requests/earlier turns
is retained for billing. This cost convention is labelled
`cost_denominator=attempted (AA unspecified)`: AA's published Cost per Task
definition does not specify how failed or invalid requests enter its denominator.
Do not infer a cost exclusion from AA's endpoint-error exclusions for invalid or
too-long requests; client 4xx other than 408/429 remain client failures, not
endpoint failures. Missing cached-token detail counts all reported prompt input
as uncached, with an explicit assumption flag.
A completed response lacking total usage yields `INCOMPLETE_USAGE` and a labelled
known-usage subtotal. Endpoint failures returning no usage are priced at **$0**,
labelled `failed_requests_priced_at=0`, and remain in the per-attempt denominator;
`failed_requests_without_usage` counts that assumption. Reported usage on failed
requests and prior successful tool turns is still billed. The zero-price rule is
an explicit convention, not proof that a failed provider request is free.
Separately reported cache-write usage with no known rate yields
`INCOMPLETE_PRICING`.

The default model prices are unset (`UNPRICED`). Explicit
`--price-profile deepseek-v4.1-flash-1017` selects verified list prices of
**$0.30 input, $0.006 cached input, and $1.20 output per million tokens**, from
[AA's 1017 model page](https://artificialanalysis.ai/models/deepseek-v4-1-flash-1017)
(98% cache-hit discount). Cache-write price is **unknown**, left null. Selecting
an evaluation profile alone never enables prices. Custom rates can be set with
suite `price_input_per_mtok`, `price_cached_input_per_mtok`, and
`price_output_per_mtok`; never silently assume they match the served model.

Node rental cost stays separate: set `price_node_per_hour` from an actual invoice.
`SUITE-COMPUTE` / `compute_cost_per_task_usd` uses cell wall × node price / 3600 /
attempted tasks, labelled **NOT-AA(compute cost)**. It never replaces token cost.
An optional `SUITE-COST` blended $/Mtok line is also distinct from $/task.

## Machine-readable scorecard inputs

`tasks.jsonl` is the task-row source, not the human `SUITE` lines. Each task row
has the following stable contract (terminal run markers lack `task` and are not
task rows):

| Field | Meaning |
| --- | --- |
| `workload`, `c`, `task`, `repeat` | Exact workload name, concurrency, zero-based dataset index, zero-based repeat |
| `status` | Exactly `VALID`, `INVALID`, `NOT-DISPATCHED`, or `TRUNCATED` |
| `correct` | Boolean for `VALID`/`INVALID`; null for the two deadline statuses |
| `prompt_tokens` | Provider total input, including cached input; null if incomplete |
| `cached_tokens` | Cache-hit subset of input; missing cache detail assumes zero with an explicit flag |
| `completion_tokens` | Provider total output, including reasoning; null if incomplete |
| `reasoning_tokens` | Reasoning subset of output summed across requests, null if any detail is unknown |
| `request_spans_s` | Ordered clean send-to-last-body-byte durations; observed failed-request spans are retained |
| `wall_s`, `request_wall_s` | Both equal `sum(request_spans_s)`; no tools, client setup, parsing or IPC |
| `task_id` | Stable source dataset string ID; `task` retains its original dataset position even for subsets |
| `cap_hit`, `request_cap_hits` | Task-level any-request hit and ordered per-request flags; unknown is null |
| `finish_reason` | Final response reason, or length if any completed tool turn hit length |
| `tool_time_s` | Simulated tool execution time only; zero for single-turn tasks |
| `parent_wall_s` | Parent task span through response handling, excluding post-answer grading; diagnostic only |
| `endpoint_failure`, `http_status` | Failure classification, independent of correctness |

Existing `concurrency`, `passed`, `tokens_in`, and `tokens_out` remain aliases.
Unknown token counts are null, not inferred from characters. A truncated row may
carry partial observed usage/spans for audit but is not a completed token sample.
The runner's existing `accuracy_all` excludes deadline bookkeeping rows. A
scorecard may instead count `correct=null` as wrong and report skipped/truncated
counts separately; that is its explicitly labelled accuracy constraint, not a
reinterpretation of the runner summary.

A request hits its cap when `finish_reason=length` **or** reported completion
usage is at least its actual resolved `max_tokens`. Unknown usage without a length
reason yields null, not false. A task hits if any request hits; summing multiple
sub-cap tool responses does **not** create a hit. Each cell prints `cap_hit_rate`
and `cap_hit_missing`: the rate is hits / normally completed tasks with a known
flag. Counts and task flags support detecting the bias when both comparison arms
are capped; missing flags are not silently counted as uncapped.

`answers.jsonl.gz` retains one identity/status record per task, independently of
correctness, with full `answer_text`, streamed string `reasoning` or
`reasoning_content` as `reasoning_text`, tool calls, usage, cap and finish metadata
for each answered request. `requests` preserves tool-turn order. Full text is not
duplicated in `tasks.jsonl`. The archive is flushed on each task and finalized on
graceful interruption. It is model output, not trusted code: re-scoring still
requires the same isolation precautions as live grading.

`capture_complete` is explicit at request and task level. A cancelled child may
have no retrievable in-flight answer text; it is **not fabricated**, and that
request/task is marked incomplete. Earlier completed tool turns are retained;
never-dispatched tasks have empty requests and incomplete capture. This file
supports offline judging/re-scoring completed responses without another model
run, not reconstruction of bytes the client never retained. Archive serialization
and compression happen after the measured HTTP receive span.

HTTP error responses retain a redacted `http_error_body` in the task row and
answer-archive task record; row `detail` contains the same diagnostic. Persisted
text is capped at **1024 UTF-8 bytes** after key redaction, with
`http_error_body_truncated` marking clipping, read limits or an incomplete body.
Reads stop at 64 KiB or the existing request deadline. JSON errors retain reported
usage when available; plaintext/HTML errors remain useful diagnostics. This does
not turn a client HTTP 400 into an endpoint error or a scored answer. The old
pilot's missing error body cannot be reconstructed retrospectively.

`manifest.json` identifies `task_rows=tasks.jsonl`, `answers=answers.jsonl.gz`,
optional `task_subset`/`task_subset_hash`, `schema_version`, `run_id`,
`model`, optional `model_revision`, full SHA-256 `suite_hash`, per-workload
`dataset_hashes`, `plan_hash`, and resolved `sampling_profile`. `--model-revision`
records the served immutable revision without guessing it from the model name.
By default `plan_hash` hashes suite/dataset hashes, concurrency and resolved
sampling settings; `--plan-hash` may supply the launcher's pinned identifier,
with `plan_hash_source` and the independent `execution_plan_hash` retained.
`sampling_profile` includes the named profile and fully resolved workload
settings. Pair task indices only under identical dataset hashes and comparison
profiles; run IDs identify runs, not equivalence. Missing model provenance is
unknown, not evidence that two runs served identical weights.

## Journaling, interruption, and notifications

Completed attempts are flushed immediately to `tasks.jsonl` in completion order;
rows include workload, concurrency, repeat, and task identity. `summary.json`
keeps cells separate and is refreshed after each cell. Starting a run in an
existing output directory overwrites its journal; this is not a resume feature.

SIGINT stops new submissions and subsequent tool turns, drains active requests,
writes a partial summary and one `INTERRUPTED` JSONL marker, then exits **130**.
The marker and unstarted tasks do not enter task denominators. Interruption is
**graceful, not immediate**: active requests finish or hit `--timeout`, the
whole-request deadline, before the runner drains them. During streaming the
client checks elapsed time while reading bounded chunks (not just complete SSE
lines) and limits each socket wait to the remaining budget. Thus a continuously
trickling body, including partial SSE lines, cannot evade the deadline. Expiry is
an endpoint timeout, with zero output speed and separately recorded failure time.
Connection and response-header establishment still use urllib's socket timeout;
a pathological trickling header is not covered by the body-read deadline checks.

Notifications are off unless `SUPERINFER_NOTIFY_WEBHOOK` is set or `--notify`
is passed. Without a webhook, `--notify` prints locally; with a webhook it sends
run/log summaries to that external destination. Review the destination
intentionally. See the [notifier guide](../../tools/notify/README.md) for start,
hourly, and exit messages. One notifier wraps the entire matrix and stops in
cleanup, not once per concurrent task.

## Data provenance and validation

See the [dataset specification](../../tools/benchsuite/DATASETS.md),
[coding guide](./coding_task_dataset.md), and
[69-task semantic audit](../../tools/benchsuite/data/code-edit-audit.md).
Public competition, textbook, repository, and MBPP+ data may have been seen in
training; these scores do not establish novel generalization.

```bash
.venv/bin/python -I -m pytest tools/benchsuite -q
.venv/bin/python -I tools/benchsuite/build/build_numeric.py --check-only
```

For the separate recorded-session speed workload, see the
[trace provenance report](../../tools/benchsuite/data/agentic-traces.md) and
[replay guide](../../tools/benchsuite/data/agentic-traces-replay.md). The replay
defaults to closed-loop sessions (the model's own replies enter later turns, so
prompt-cache reporting is meaningful) and still supports `--mode open-loop`. Those
traces measure workload shape and replay speed, not task-success accuracy or
AA-comparable agentic task duration.

The fixed-length real-text prompt sets for `vllm bench serve` are documented in
[DATASETS.md](../../tools/benchsuite/DATASETS.md#fixed-length-aa-speed-prompts).
