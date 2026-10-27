# Lead status — V4.1 MPK/W4A8 line (branch `o55-lead`, base main `36bc44a`)

One line per item: `done|doing|blocked|postponed` plus the confirming line and the command that produced it.

| # | item | state | confirming line / evidence |
|---|------|-------|----------------------------|
| 1 | main is green | done (si-green) | `BB-GATE: PASS at 700347d` (`bash /data/tmp/si-briefs/bb-gate.sh`); bench_eight test on the manifest route (`64e3ddd`, `700347d`); crosscheck test fixed on `si-manifest`. Full suite not run (black-box rule, 12:20) |
| 2 | manifest cross-check | — | not started |
| 3 | Engram host-resident | — | not started (o55PLAN owns the code) |
| 4 | `world=4` | done (si-world4) | in main since `6a44326` (PR #10): `--world {4,8}` at `scripts/bench_eight_w4a8.py:375`. `bash scripts/bench-eight-w4a8.sh --dry-run --world 4` at `cf09a96` → `OK plan: world=4 weights=w4a8 collectives/token=[81, 81, 81, 81]`, `70.82 GiB on the device (max rank; min 70.82 GiB), budget 0.85 x H200 111.62 GiB`, `ALPHA n/a: no 4-rank allreduce measured`, `BENCH-eight-W4A8: PASS dry-run planning only`; `--world 8` → `[81, 81, 81, 81, 81, 81, 81, 81]`. 70.82 = 2 × 36.32 − 1.81 GiB replicated per rank (`docs/reports/world4.md`). 4-card device run UNMEASURED |
| 5 | eight-card device run | postponed | kailun's decision; no GPU, no `vastai` calls |
| 6 | preflights catch old failures | — | not started |
| 7 | delete non-goal code | — | not started |

## Item 1 notes

- Failure 1 is real on main. `codex-manifest` (6f88f89) made `--no-copy` the default and the 0677015 merge dropped the
  `LINK rank` route from `scripts/bench_eight_w4a8.py`. The test still asserted the link route, which no longer exists, and its
  HTTP fetch now hits `--no-copy requires W4A8_LOCAL_DIR`. Fix: the test now exercises the manifest route (the HTTP fetch passes
  `--copy`, the local snapshot is read through `manifest.json` with no `.safetensors` in the rank dir, and the bytes equal the
  sparse HTTP fetch). A new test pins the refusal without a local snapshot.
- The "2 failed" report: the only gate log on this machine naming two failures is `/data/tmp/CX1-merge-focused.log` (2026-10-26,
  CX1 merge, `2 failed, 47 passed`): `tests/mpk/test_bench_w4a8.py::test_bench_two_cpu_layouts_emit_the_smoke_fields_and_the_measured_alpha`
  (`target_device_refusal` was None) and `tests/mpk/test_single_card.py::test_the_dry_run_passes_with_every_g6_field` (verdict
  line lacked `1 card,`). On main `36bc44a` both pass: `2 passed in 282.22s` (`python -m pytest <those two ids> -q`). They were
  CX1-branch merge artefacts, not main failures. No `430 passed` log exists locally; the driver runs over ssh (`sshd-session →
  fish -c bash -s`), and `~/.hermes/scripts/worker-driver.sh` does not exist on this machine.
- The real failure on main is the stale link-route test above (failed under `-x` on main's tree).
- `tests/mpk/test_bench_eight.py` with the fix: `18 passed in 127.17s` (`python -m pytest tests/mpk/test_bench_eight.py -q`).
- In one full run my new test showed `F` but passed alone (`1 passed in 23.18s`). Load-induced `invoke(timeout=90)` is suspected,
  and the `--tb=short` full run will settle it.

## Observations

- (c) `/data/tmp/codex-session.sh /data/tmp/wt-{cm,cc,ca}` is running in panes `cm`/`cc`/`ca`, logged with `tmux pipe-pane` to
  `/data/tmp/{cm,cc,ca}.log`. The interactive `codex` TUI fails to boot (`account/read failed during TUI bootstrap … code
  -32603`), so the workers are driven by `codex exec` / `codex exec resume --last` inside the persistent pane. Liveness:
  `READY fadb05b` from `cc`.
- (b) `grep model_reasoning_effort ~/.codex/config.toml` → `4:model_reasoning_effort = "high"`.
- Load: the driver's gate starts a full `pytest tests -q` in `~/projects/superinfer` every ~10 min without waiting for the
  previous one. Three were running at once (40, 38 and 26 min old, ~820% CPU), with load 50 on 16 cores. A full suite here
  takes well over an hour as a result.
- The Codex panes `cm`/`cc`/`ca` are bare fish shells. The "You are idle…" nudges went to fish (`fish: 未知的命令：You`), so no worker
  received them.
