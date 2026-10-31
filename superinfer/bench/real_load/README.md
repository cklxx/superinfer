# Recorded coding-agent replay

**Workload:** recorded SWE-smith agent trajectory prefixes (generated tasks), not live traffic.
This measures serving throughput and speculative acceptance, not task success or model accuracy.
Never execute commands embedded in the corpus.

## Frozen data and provenance

Data lives in `superinfer/reports/data/real-load/`:

- Dataset: `SWE-bench/SWE-smith-trajectories`, revision
  `08e109b4a59eaeebf80e4675cd125d42e7ac99a4`.
- Published executed agent histories on generated bug tasks, not invented dialogues.
  Only XML calls embedded in message content are selected: the recorded system text
  already contains tool descriptions. No missing schemas are invented.
- [Pinned dataset card](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories/blob/08e109b4a59eaeebf80e4675cd125d42e7ac99a4/README.md),
  [paper](https://arxiv.org/abs/2504.21798),
  [publisher reconstruction code](https://github.com/SWE-bench/SWE-smith/blob/9b74ac08118a85c39c356802f7961893af73e07f/swesmith/train/traj_mgr/utils.py).
  The publisher calls history reconstruction approximate; blocked-action requeries
  can be missing. That code revision is not established as the dataset build revision.
  Claim published-prefix fidelity, not exact original provider API traffic.
- MIT dataset declaration; the bundled license/card and embedded third-party notices
  are preserved. The gzip contains recorded system, user and assistant text.
- Target tokenizer revision: `314113f8a7dadb388215396ba5fbee2c610a04d6`.
  Its SHA256 and the native encoder SHA256 are pinned in the manifest.
- Archive SHA256: `7d2d64ec4e8ccf21c4d36606bb24861785b325240fe1cb5dad171ac4c57291b2`.
  `histories.sha256` permits checking the 3,643,356-byte blob independently.

862 unique prefixes from 93 trajectories, ordered by shard/row/message. ISL
min19,996, median74,210.5, max157,115. Output budget236,469 tokens;73 outputs capped
at1024. These are CPU-counted corpus facts, not serving measurements.

| Native-framed input tokens | Requests |
| --- | ---: |
| 16,384–32,767 | 11 |
| 32,768–65,535 | 10 |
| 65,536–99,999 | 722 |
| 100,000–131,071 | 89 |
| 131,072–199,999 | 30 |
| 200,000–262,144 | 0 |

The selection is deliberately length-stratified, not a traffic-frequency sample.
No padding or duplicate rendered prompts. Sparse coverage above131K is not a
substitute for a longer-context workload. Later requests retain their recorded
histories; newly generated text never replaces recorded messages.

## Run against an existing server

The caller owns server startup, readiness, shutdown and the existing
`superinfer/bench/collect_aiperf.py`. This hook never launches/stops the server.
Use a dedicated client environment matching `client-freeze.txt` exactly; do not
install into the model runtime. The freeze contains agentx-harness1.0.12.

```bash
export TMPDIR=/data/tmp
uv venv --python 3.12 /data/tmp/replay-client
uv pip install --python /data/tmp/replay-client/bin/python \
  -r superinfer/reports/data/real-load/client-freeze.txt
export AX=/data/tmp/replay-client
O=/data/tmp/replay-arm # existing directory containing the server's serve.log
bash superinfer/bench/real_load/run-real-load.sh "$O" http://localhost:8000 --smoke
bash superinfer/bench/real_load/run-real-load.sh "$O" http://localhost:8000
"$AX/bin/python" -I superinfer/bench/collect_aiperf.py "$O"
```

Server requirements:

- TP4, DSpark k5, `draft_sample_method=probabilistic`,
  `rejection_sample_method=standard`, `enable_adaptive_verification=false`.
  All must appear explicitly in the logged non-default launch arguments.
- Served model ID is the accessible local snapshot directory ending in the exact
  target revision. Symlinked parent directories are supported. The client checks
  its tokenizer hash and generation configuration.
- Primary sampling is server-default temperature1/top_p1, omitted from requests.
  No temperature-zero comparison is included.
- Each payload uses concurrency1, `n=1`, `ignore_eos=true`, streaming usage, and
  `max_tokens=min(1024, recorded_next_assistant_content_tokens)`. Framework exit
  sentinels and outputs shorter than32 tokens are excluded. EOS suppression fixes
  work amount; it does not claim semantic fidelity after a natural stop.

`REAL_LOAD_DATA_DIR` overrides the data directory (the Python CLI also has
`--data-dir`). `AX` selects the dedicated client environment. Inherited
`PYTHONPATH`/`PYTHONHOME` are cleared for client processes.

Smoke uses the first two prefixes under fresh `$O/real-smoke`; cap160s+20s kill
grace, at most3min. Full-run counters exclude smoke. Full replay has a1320s+20s
client cap and1440s+20s whole-hook cap. These are failure-only limits, not valid
truncation: request count862 is normal termination. Do not shorten/reorder between
comparison arms. Budget startup, smoke and cleanup separately.

The native-framed input count is checked through `/tokenize` for first/last requests
and the largest input in every occupied band; every exported request's server
ISL/OSL must then match exactly. This catches Python/Rust renderer differences.

## Outputs and acceptance scope

The hook writes `real-manifest.json`, raw payload/config, effective package/default
checks, before/after Prometheus snapshots, client exit status and
`real-load-summary.json`. Collector owns top-level `profile_export*` and
`request_keys.json`; normal client exports remain under `aiperf_artifacts/`.

- Per-user tok/s p50/mean and per-ISL bands, with exact ordered request keys.
- Accepted-draft-plus-bonus length: `1 + delta(accepted_tokens) / delta(drafts)`.
- Pooled decode-wall proxy:
  `1000 * delta(request_decode_time_seconds_sum) / delta(drafts)`.
  This is **not GPU kernel-step timing**. The numerator spans last-token minus
  first-token wall time; first-token and asynchronous statistics-publication
  boundaries remain. Preemptions are rejected.
- Missing/nonfinite/reset counters, wrong population, client errors/cancellation,
  wrong order/ISL/OSL, and partial output fail closed.

`report_acceptance.py OUT --engine vllm|sglang [--preflight]` also supports the
external-reference export layout (`metrics-before/after.txt`, server info or
launch log, top-level aiperf summary). SGLang's scheduler AL is lifetime-scoped;
its emitted-token counter ratio is not accepted-draft AL. Do not pool the two.

`cleanup_owned_group.sh PGID FRESH_LOG` stops **only the caller's own setsid
process group**. Supply the PID saved when launching that group, never a PID
found through pattern matching. It treats zombie-only groups as stopped, fails
closed on process-inspection errors, and refuses to overwrite logs. It is not an
ownership-discovery tool; the caller must supply its own group.

## Reproduce the corpus

The committed blob permits exact replay without downloading the full dataset.
`reconstruct_histories.py` reuses local pinned parquet shards or explicitly fetches
missing shards. A fresh reconstruction needs six shards totaling876,888,358 bytes
(about877MB), not just the small gzip. Use an interpreter with pyarrow installed
(the pinned client has it):

```bash
export TMPDIR=/data/tmp
"$AX/bin/python" -I superinfer/bench/real_load/reconstruct_histories.py \
  /data/tmp/rebuilt-histories.json.gz --shard-dir /data/tmp/cached-shards
# Or opt in to a download into a NEW directory:
"$AX/bin/python" -I superinfer/bench/real_load/reconstruct_histories.py \
  /data/tmp/rebuilt-histories.json.gz --download-dir /data/tmp/new-shards \
  --base-url https://hf-mirror.com
```

Both shard hashes and final deterministic archive hash must match. Downloaded
shards are data only, separate from these scripts. Run Python with `-I`.

`scan_prefixes.py` inventories fully framed token counts from pinned parquet shards
and HF API metadata. `select_prefixes.py` deduplicates prompts and selects under an
explicit runtime model; it is provenance tooling, not an instruction to reselect
between arms. `verify_selected.py --encoder PATH --tokenizer PATH DATA_DIR` verifies
every prompt hash, input count and recorded output cap. These use tokenizers/pyarrow
from the chosen environment; `--deps` optionally names a trusted installed package
directory. Never point it at downloaded data.

**MODEL runtime:**1,119.86s/arm (18.66min), not measured SWE-smith runtime.
`selection.txt` records the formula and reference inputs: modeled8,355,168 prefill
tokens /19,558.693556tok/s +236,469 output tokens /381.661392tok/s +862*0.05s +30s.
It assumes adjacent-prefix cache retention without eviction. Startup/compilation
and cleanup are additional; real-content acceptance/cache behavior is unmeasured.

## CPU validation

These are executable black-box CLI checks, not GPU tests:

```bash
export TMPDIR=/data/tmp
"$AX/bin/python" -I superinfer/bench/real_load/test_report.py
"$AX/bin/python" -I superinfer/bench/real_load/test_prepare.py
"$AX/bin/python" -I superinfer/bench/real_load/test_helpers.py
"$AX/bin/python" -I superinfer/bench/real_load/test_agentx_mock.py \
  --client "$AX" --collector "$PWD/superinfer/bench/collect_aiperf.py" \
  --tokenizer /path/to/pinned/tokenizer.json
# Repeat with --arm B for a second full run, or --smoke for two requests.
```

The full mock runs the actual pinned client on every real frozen message and
checks862 ordered requests, server/export ISL/OSL, package freeze and collector.
Its replies/counters are synthetic fixtures; its reported throughput/AL is **not
model performance**. Reporter mutants cover wrong order/counts, NaNs, resets,
preemption, impossible AL, client errors and cancellation. Helpers are exercised
on both engines' fixture counters and a newly created owned process group.

Not verified by CPU checks: live H200 rendering, model accuracy, throughput or
acceptance, GPU kernel timing, and deployment startup/cleanup overhead.
