# MPKLOGCMP summary: logs, comparison, the one command

Branch `mpk-logcmp`, from `6fdaabd`. Not pushed, not merged. Brief: `docs/archive/brief-mpklogcmp.md`. Where it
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

## Follow-up on `mpk-logcmp-2` (from `lead3@85e6041`, at the lead's request)

- **Dtype gap first.** The full checkpoint fails at `map_parameters`: FP8/FP4 tensors against BF16-only SM90
  tasks. That comes before the memory refusal. `docs/mpk-v41-run.md` §0 and §9 now say so; §10 is unchanged.
- **Ref client.** `lab/run.py --backend ref --url URL` (`lab/backends.py` `RefBackend`) streams the same S3 load
  through `/v1/completions`. It sends `prompt` as token ids, `max_tokens` 256, `temperature` 0 and `logprobs` 0,
  and it reads no `/server_info`. A 1-token probe sends the extras `ignore_eos` and `return_tokens_as_token_ids` and
  drops each one the server rejects with a 400, choosing the extra the error names. The summary records what held
  as `ref_extras`. Without `ignore_eos`, a short run is an error. Without token ids, the steps carry
  `token_id: null` and the diff is `pending device`. The lab summary reports engine `ref`. In `run.jsonl` the row
  has runtime `external`, and `commit.sha` is `/version`, else `/v1/models[0].version`, else `unknown`, with
  `dirty` null.
- **Script.** `--ref-url` runs that backend. In a dry run the URL is a CPU stand-in: the row borrows the mpk row's
  synthetic model facts and records `device: cpu`, so it stays `pending device`.
- **Verified.** `--dry-run --ref-url` against `--engine stub` exits 0 with five STEP PASS lines and a ref row
  `external | cpu | pending device ×5`. Our strict server refuses both extras: `ref_extras: []`,
  `server_version: unknown`. `pytest -q tests`: 80 passed, 21 skipped. `scripts/gate.sh` exit 0.
- **Device-only, not run:** the ref row against a real vLLM/SGLang server on `$M`. It shows whether
  `return_tokens_as_token_ids` holds there, which is what makes the deepinfer-vs-ref token diff real.

## T8 and T12 on `mpk-logcmp-2` (docs/GOAL-mpk-v41.md, at the lead's request)

- **T8:** `lab/optimise.py top <run>` ranks the 3 roles with the largest summed `total_us` and names each one's
  implementations from the first table of `docs/kernel-matrix-v41.md`, or `no candidate`. On a fake/cpu run, or one
  with any null `total_us`, it prints `pending device` and ranks nothing. `lab/optimise.py judge <before> <after>`
  uses compare's loaders and refusals (model, load, dirty). It prints KEEP only if p95 drops and the first 32 ids are
  identical in every request, otherwise REVERT, and `pending device` when unmeasured. It appends a ledger row.
- **T12:** `scripts/run-v41-mpk.sh` calls `lab/optimise.py ledger-check` before spending anything and refuses
  smoke/full runs under rules (a), (b) and (c), exit 3, naming the rule. `--after-fix <commit>` lifts a rule only
  for a commit in HEAD that is newer than the triggering run. Every run appends one row to `lab/runs/ledger.jsonl`
  from an EXIT trap: stamp, kind, commit, step reached, failed step and line, GPU-min at the caps, verdict.
  `--smoke` is the T6 run (1 GPU, 4-layer synthetic checkpoint, Mirage forced, 8 tokens, cap 5 min) so that rule
  (a) has rows to count.
- **Verified:** scratch merge of `lead3@dd56d1e` + this branch: `pytest -q tests` 85 passed, 21 skipped. The dry
  run exits 0 and books a `dry` row. `top` on its MPK directory prints `pending device` (fake runtime).
- **Role names:** the MPK runtime's `kernel` records use the roles `attn`, `embed`, `head` and `moe`. The kernel
  matrix uses `attention`, `moe`, ... and the match is exact, so on a real run only `moe` would find a candidate.
  One vocabulary has to give: MPKBIND's roles or an explicit alias table. Not guessed here.
- **Device-only, not run:** `--smoke` on 1×H200, and a judged iteration on real timings.
