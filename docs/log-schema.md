# Run log schema

This is the prose. The machine-checked schema is `superinfer/logs/run_log.schema.json` (JSON Schema 2020-12).
The writer and reader are `superinfer/logs/run_log.py` (`RunLog`, `read_run`, `collect`), and both validate every
record against it. Consumer: `lab/compare.py --rows deepinfer,mpk[,ref]`. Producer on the node:
`scripts/run-v41-mpk.sh`. Contract: `docs/mpk-v41-run.md` §10, I-3 to I-5.

## Layout

There is one directory per row per session: `lab/runs/<engine>-<UTC stamp>-<sha7>/` (a clash gets a `.2`, `.3`,
... suffix). It holds:

| File | Written by | Content |
|---|---|---|
| `run.jsonl` | `run_log.py` | the records below. Once a file passes 64 MiB the writer continues in `run.1.jsonl`, `run.2.jsonl`, ...; read them in that order |
| `summary.json`, `records.jsonl`, `config.yaml` | `lab/run.py`, copied in by `collect` | the lab run the numbers come from |
| `server.log` | the server, `--log-format json` | the source of the MPK `mpk_*` events |
| `kernels-probe.jsonl` | `python -m superinfer.kernels.probe --platform sm90 --json` | DeepInfer row only |

## Records

Every record has `type` and `time` (ISO 8601 UTC, `Z`, microseconds: the moment it was written). Any other key,
or a missing one, is refused.

| type | fields | notes |
|---|---|---|
| `run` | `model` {`path`, `revision`, `config_sha256`}, `commit` {`sha`, `dirty`}, `engine`, `runtime`, `load` {`config_sha256`, `batch`, `input_len`, `output_len`, `repetitions`, `seed`}, `device`, `start` | exactly one per run, first. `model.config_sha256`: sha256 of the checkpoint's `config.json`. `commit`: for `ref`, `sha` is the external server's `/version` (else the first `/v1/models` card's `version`, else `unknown`) and `dirty` is `null`. `engine`: `deepinfer` \| `mpk` \| `ref`. `runtime`: `deepinfer` \| `mirage` \| `cpu` \| `external` (`null` if the server never said). `load.config_sha256`: sha256 of the lab load object (`lab/run.py` `_load`, the load-relevant part of the config; equal for `s3_serve.yaml` and `s3_mpk.yaml`). `device`: {`name`, `cc`, `count`} or `"cpu"` |
| `step` | `request_id`, `step`, `token_id`, `latency_us`, `hbm_bytes` | one per generated token. **Client** steps have `request_id` `m<lab measurement index>`, so the same load pairs across rows. Their `latency_us` is TTFT for step 0 and the stream interval after that (`null` unless the stream carried one token per event), and `hbm_bytes` is `null`. **Server** steps (MPK row, from `mpk_step`) keep the server's request id, `step` = position, `hbm_bytes` = `peak_hbm_bytes`. The lab record's `detail.request_id` links the two |
| `kernel` | `role`, `op`, `kernel`, `launches`, `total_us` | MPK: the last `mpk_kernels` event; `kernel` is `null` for a plan op with no SM90 task. DeepInfer: the probe's resolved role rows, with `op`, `launches` and `total_us` `null`. Ref: none |
| `summary` | `ttft_ms`, `itl_p50_ms`, `itl_p95_ms`, `tok_s`, `peak_hbm_bytes` | the five numbers, from the lab run's rule evaluations: medians over requests, `peak_hbm_bytes` the max. If there are several, the last counts |

## Missing measurements: `pending device`

An explicit `--drop-engram-layers` MPK run adds `excluded_engram_layers` (the layer IDs) and `subset` to its run
record and collected `summary.json`. For the release, `subset` is exactly
`ENGRAM-FREE SUBSET: layers 1,14 lookups not run`. `lab/compare.py` also prints this line from the run record.
The original checkpoint config and its hash are retained; the numbers describe an incomplete decoder.
When the checkpoint config is available, collection also records `excluded_engram_table_bytes_per_rank` in both
files: rank-ordered bf16 table capacity excluded over the collector's `--gpus` ranks, using integer row boundaries.
These are config-derived capacity bytes, not measured HBM traffic or allocations. A one-rank CPU rehearsal has
one entry; an eight-rank node run has eight entries. The original layer IDs remain visible even when the tiny
rehearsal has fewer decoder layers than the release.

A value that was not measured is `null`, never zero and never an estimate. `compare.py` prints `pending device`
for a `null`. It also prints it for every number of a run with `device: "cpu"` (the CPU adapter): those are wall
times of CPU arithmetic, recorded but not device measurements. A row with no run directory (`pending` on the
command line) is all `pending device`.

`collect` refuses a synthetic lab run (`lab/run.py --dry-run`, fake backend), because its numbers are invented.
A row that did not run (`--dry-run` steps 2 and 4, or a failed step) gets a `run` record from the config and the
checkout, plus an all-`null` `summary`.

## Producing one by hand

```sh
python -m superinfer.logs.run_log collect lab/runs/mpk-<stamp>-<sha7> --engine mpk --runtime mirage \
  --model $M --gpus 1 --lab <lab run dir> --server-log <server.log>
python -m superinfer.logs.run_log show lab/runs/mpk-<stamp>-<sha7>      # validates, prints run + summary
```
