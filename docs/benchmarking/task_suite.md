# Task Suite: Accuracy, Time, and Cost

`tools/benchsuite/run_suite.py` evaluates open task datasets against a
chat-completions endpoint. It reports per-workload accuracy, request wall time,
TTFT, token usage, repeat spread, and cost when actual prices are supplied.
This is a paired serving-regression suite, **not Artificial Analysis's benchmark
or an AA Intelligence Index score**.

## Run the committed suite

From the repository root, with a Python 3.12 environment:

```bash
uv pip install --python .venv/bin/python -r tools/benchsuite/requirements-code.txt
.venv/bin/python -I tools/benchsuite/run_suite.py \
    --suite tools/benchsuite/suite.json --root . \
    --url http://127.0.0.1:8000 --model MODEL --out /tmp/task-suite \
    --concurrency 1
```

The endpoint must already be running. Model requests are the only network work
required to score the committed datasets. Coding answers execute on the client:
run untrusted output in an isolated container; the Python I/O guards are not an
OS sandbox. The coding checks require pytest and NumPy **on that client**.

The suite-level default remains `repeats: 3` for workloads without an override.
All eight accuracy workloads explicitly use **`repeats: 1` at temperature 0**:
repeated greedy answers measure nondeterminism rather than adding independent
accuracy evidence.
The separate fixed-shape AA timing cells use **three repeats** to measure timing
variation; they are not the accuracy suite. Workload generation caps are 32,768
tokens; code tasks explicitly override this to 2,048. No GPU is required on the
client. Set `price_node_per_hour` from the node invoice to report compute cost;
zero means `UNPRICED`, not zero cost. Cost per task is the workload's elapsed
wall time times `$/h` divided by attempted tasks, so it stays correct under
concurrency; it is labelled `NOT-AA(compute cost)`. Token prices are optional and
only add a separately labelled `$/Mtok` line.

| Workload | Tasks | AA v5 category proxy | Check |
| --- | ---: | --- | --- |
| `code-edit` | 69 | coding | Contract-audited expanded MBPP+ pytest checks |
| `math` | 100 | science | Exact numeric competition answers |
| `science` | 100 | science | SciBench numerical answers, `rel_tol=0.05` |
| `tool-use` | 50 | agentic | Multi-step tool workflow reaches expected state |
| `repo-qa-1k` | 30 | knowledge | Repository context, about 1K tokens |
| `repo-qa-10k` | 30 | knowledge | Repository context, about 10K tokens |
| `repo-qa-100k` | 30 | knowledge | Repository context, about 100K tokens |
| `repo-qa-closed` | 90 | knowledge | Same questions without supplied context |

Repo-QA files are committed as deterministic `.jsonl.gz`; the runner loads them
directly. They use exact-match with accepted reference alternatives. Return a
single value on the last `ANSWER:` line. Compare with-context accuracy against
the paired closed-book questions per bucket and question kind: public vLLM facts
may have been memorized, so raw retrieval accuracy alone is not a context-use
claim. The 1K bucket includes only one default-value question; use the larger
buckets for per-kind comparisons. See the
[repo-QA specification](../../tools/benchsuite/DATASETS.md#long-context-repo-qa-set).

Category labels group proxies only; there is no equal-category weighting or
aggregate intelligence score. The `code-edit` name denotes function generation,
not a repository patch. Tool-use runs sequential turns against a deterministic
local environment, not commands in a real repository. Recorded SWE-smith speed
traces are evaluated separately from these accuracy tasks.

## Concurrency and results

`--concurrency N` controls simultaneous task attempts within a workload; the
default is **1**, and values below 1 are rejected. For example,
`--concurrency 8` permits eight independent attempts in flight. A multi-step
tool task's own turns remain sequential. Each request retains its own measured
wall time and TTFT; concurrency does not divide or synthesize those timings.

Results are appended to `tasks.jsonl` as each attempt finishes, so an
interrupted run keeps what it already measured; the in-memory rows and
`summary.json` are ordered by repeat and task. `SUITE-LOAD` and `summary.json`
record concurrency. Always compare baseline and candidate with the **same
concurrency**: request latency and time per task at concurrency 8 are not
directly comparable to concurrency 1.

The SUITE line leads with `accuracy_all` (passed / attempted): endpoint failures
and timeouts count against the endpoint, as AA does. `accuracy_valid` excludes
`INVALID` attempts and is reported next to it, not instead of it. A timed-out
task enters the time sample at the timeout value and is counted as `censored=N`.
For coding, missing functions and syntactically invalid Python are test failures,
not collection errors excluded from accuracy. A check that genuinely cannot run
(for example, a missing client dependency) is `INVALID`; inspect invalid counts
rather than reporting the valid-only accuracy by itself. Missing datasets are
`NOT-RUN`, never a fabricated zero score. Missing usage leaves derived timing and
token-based cost unavailable rather than guessing token counts.

Scoring takes the last number on the last `ANSWER:` line, then a `\boxed{...}`
value, then the last number in the reply. A hedged line such as
`ANSWER: 902 (or 903)` therefore scores as 903; the final value should stand
alone.

Derived time is AA-v3 only when `--aa-output-speed TOK_S` supplies an output
speed measured on the sweep's c=1 cells; without it the line reports a
ratio-of-sums task-level speed and is labelled `NOT-AA`. TTFT is the first
output token of any kind, including `delta.reasoning`, which is AA's definition.

## Progress notifications

Notifications are off unless `SUPERINFER_NOTIFY_WEBHOOK` is set or `--notify`
is passed. `--notify` without a webhook prints progress locally; a configured
webhook sends run/log summaries to that external destination. The notifier posts
at start, hourly, and at exit. Set up and review the destination deliberately:
see the [notifier guide](../../tools/notify/README.md) for payloads, redaction,
run-start timing, and budget metadata. The notifier starts and stops around the
whole suite, not each concurrent task.

## Data provenance and validation

See the [dataset specification](../../tools/benchsuite/DATASETS.md) for numeric
sources, license policy, deterministic selection, manifests, and paired-test
interpretation. The [coding dataset guide](./coding_task_dataset.md) documents
the pinned MBPP+ source, full canonical/malformed-answer validation, and its
contamination limitations. Public competition, textbook, and MBPP+ problems may
have been seen in training; these scores do not establish novel generalization.

Builder and runner tests share one location:

```bash
.venv/bin/python -I -m pytest tools/benchsuite -q
.venv/bin/python -I tools/benchsuite/build/build_numeric.py --check-only
```

Numeric checks verify committed hashes and all references without network.
Other builders can rebuild to a temporary output path and compare their
committed SHA256. Build caches and private inputs are ignored; builder source
under `tools/benchsuite/build/` is tracked without force-adding.

For the separate recorded-session speed workload, see the
[trace provenance report](../../tools/benchsuite/data/agentic-traces.md) and
[replay guide](../../tools/benchsuite/data/agentic-traces-replay.md). The replay
defaults to closed-loop sessions (the model's own replies enter later turns, so
prompt-cache reporting is meaningful) and still supports `--mode open-loop`. Those
traces measure workload shape and replay speed, not task-success accuracy or
AA-comparable agentic task duration.

The fixed-length real-text prompt sets for `vllm bench serve` are documented in
[DATASETS.md](../../tools/benchsuite/DATASETS.md#fixed-length-aa-speed-prompts).
