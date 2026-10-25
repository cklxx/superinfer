# MPKLOGCMP summary: logs, comparison, the one command

Branch `mpk-logcmp`, from `6fdaabd`. Not pushed, not merged. Brief: `docs/brief-mpklogcmp.md`. Where it
disagreed with the lead's contract (`docs/mpk-v41-run.md` §10, received mid-run from the lead session), the
contract won, as §10 says.

## Delivered

| Brief item | Files | State |
|---|---|---|
| 1. log schema + writer | `docs/log-schema.md`, `superinfer/logs/run_log.py`, `superinfer/logs/run_log.schema.json` | done |
| 2. three-row comparison | `lab/compare.py` (`--rows deepinfer,mpk,ref`, `serve` alias kept) | done |
| 3. the one command | `scripts/run-v41-mpk.sh <model-dir> [--ref-url URL] [--dry-run]` | done. The `ref` step has no client (below) |
| 4. operator sheet | `docs/mpk-v41-run.md` §0–§9 rewritten; §10 verbatim from `lead3` (incl. the I-2 tokenizer correction) | done |
| tests | `tests/server/lab/test_run_log.py`: 3 black-box tests (the refusal test is parametrized over 5 fields: 7 cases) | pass |

## Decisions (where the brief and §10 differ, §10 won)

- **File and fields.** The file is `run.jsonl` (rotating to `run.1.jsonl`, ... at 64 MiB), not one file per event
  stream. Every record has `type` and `time`, plus §10's nested `model`, `commit`, `load` and `device`. The
  brief's "tokens/s" is `tok_s`. The writer and the reader both validate every record against the JSON Schema
  (`jsonschema`, already in `requirements-server.txt`), so a record without a timestamp cannot be written or read.
- **Run directory.** It is `lab/runs/<engine>-<stamp>-<sha7>/` and is shared with the lab run: `collect` copies
  `summary.json`, `records.jsonl` and `config.yaml` next to `run.jsonl`.
- **`load.config_sha256`.** This hashes the lab load object (`lab/run.py` `_load`), not the YAML file. The two S3
  YAMLs differ in `engine`/`name`, so hashing the file would make §10's `load.*` refusal fire on every
  deepinfer/mpk pair. The load object is equal for both (checked).
- **Step records.** Client steps (`m<index>`) come from the client's stream. For per-token latency this needed
  one line outside the brief's files: `lab/backends.py` now keeps `detail.intervals_ms` (commit `5a4d57f`). Server
  steps come from `mpk_step` in the server log and keep the server's request id. The token diff uses client steps
  only.
- **Refusals.** `compare` refuses on model revision, model config hash, any `load.*`, `commit.sha` (deepinfer vs mpk)
  and a dirty tree. The brief's "model, load or commit" maps onto these.
- **Pending cells.** A fake-runtime or cpu run prints `pending device` in every number, even though `collect` records
  its CPU wall times. `VERDICT: pending device` counts only the deepinfer and mpk rows, so an absent optional `ref`
  row does not block a verdict.
- **No synthetic data.** `collect` refuses a synthetic lab run (`lab/run.py --dry-run`): fake-backend numbers would
  otherwise pass as measurements. In the dry run, DeepInfer and ref are passed to `compare` as `pending` rather
  than as invented run directories.
- **Missing dependencies.** When MPKWEIGHT/MPKBIND are absent, the dry run's `mpk` step prints
  `FAIL (dependency absent: <module>)` (exit code 10 inside the script), records a pending run and continues.

## Verified (no GPU)

- This branch alone: `bash scripts/run-v41-mpk.sh --dry-run` exits 0. `mpk` reports
  `FAIL (dependency absent: superinfer.mpk.builders.weights, superinfer.mpk.builders.bind)`, the run directory is
  created, every numeric cell reads `pending device`, and the last line is `VERDICT: pending device`.
- Scratch merge of `lead3@b14414b` + this branch (a detached worktree; no branch moved): the dry run exits 0, all five
  STEP lines PASS. The fake-runtime server reaches `/health` in about 5 s, `/generate` returns 32 ids, and blackbox
  gives `14 passed, 0 failed`. The S3 lab run ends `COMPLETE`. `run.jsonl` holds 1 run, 2869 steps (1280 client,
  1589 server), 24 kernel and 1 summary records.
- `pytest -q tests`: this branch **73 passed, 21 skipped**, the scratch merge **79 passed, 21 skipped**, 0 failed.
  `scripts/gate.sh` passes.
- Real mode with a bad model dir: stops at `STEP preflight ... FAIL`, names the step, exit 1.
- Bugs found on the way and fixed here: the old sheet's `/generate` curl had no `Content-Type: application/json`, so
  the server answered 400. The fake runtime reports `kernel: null` for ops without an SM90 task, and the schema
  now allows it.

## Needs a device (commands recorded, not run)

| What | Command | Expected |
|---|---|---|
| the session | `bash scripts/run-v41-mpk.sh $M` on 8×H200 (setup in `docs/mpk-v41-run.md` §2) | `deepinfer` PASS with the S3 numbers; `mpk` FAIL at the MirageRuntime memory refusal (1102.93 GB > 0.85 × 141 GB) |
| comparison of the reached rows | `lab/compare.py --rows deepinfer,mpk,ref lab/runs/deepinfer-<tag> pending pending` | DeepInfer numbers, `VERDICT: pending device` |
| binding refusals | `docs/mpk-v41-run.md` §7 G1–G4 | as tabled there |

No number in this branch is a device measurement. The first-token figures in the sheet (6.5 ms/step, ≈ 26 ms,
≈ 13.3 s) are floors from arithmetic and are labelled as such.

## Open

- **`ref` row:** no client in the repo measures an external vLLM/SGLang server. `lab` `ServeBackend` and
  `superinfer.bench serve` both read `/server_info`, and `lab` requires its engine to equal the config's. With
  `--ref-url`, the step says so and the row stays pending.
- **Merge:** `docs/mpk-v41-run.md` conflicts textually with `lead3`, which added an MPKBIND section before §10. This
  branch folds that section into §7, so on merge take this branch's version. §10 is unchanged.
- **Packaging:** `setup.py` `package_data` does not list `superinfer/logs/run_log.schema.json`, so a non-editable
  install would lack it. It is outside the brief and was not changed.
- `.venv` in this worktree is a symlink to `~/projects/superinfer/.venv` (gitignored).
