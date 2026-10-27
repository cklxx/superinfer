# Lead status — V4.1 MPK/W4A8 line (main; items merged by PR on cklxx/superinfer, 2026-10-27)

One line per item: `done|doing|blocked|postponed` plus the confirming line and the command that produced it.

| # | item | state | confirming line / evidence |
|---|------|-------|----------------------------|
| 1 | main is green | done (si-green) | `bash scripts/gate.sh` (black-box since PR #51) at main `b3131fa` → `GATE PASS pytest (99 s): 149 passed, 0 failed, 0 errors, 0 skipped`, `GATE: PASS at b3131fa in 114 s`. Main's two failures fixed: the local-snapshot test follows the manifest route (PR #4) and the crosscheck test pins the copy route (PR #6). Three cross-branch regressions the repo gate caught after merging were fixed in PRs #67-#69 |
| 2 | manifest cross-check | done (si-manifest) | `.venv/bin/python scripts/manifest-crosscheck-release.py /data/tmp/si-manifest-headers /tmp/v41-headers` at `b3131fa` → `MANIFEST-CHECK: PASS 0 mismatches over 8 ranks of 95819 release text tensors` (13 s; the 48 release headers, rev `1bae0e1`, are not in the repo). PRs #6, #7; `docs/reports/manifest-crosscheck.md` |
| 3 | Engram host-resident | done (si-engram) | gate checks at `b3131fa`: `ENGRAM-PLAN: PASS host: layers [1, 14], ops engram_gate, engram_gather, engram_hash, engram_projection, no refusal`; `ENGRAM-TABLES 2 layers, world 8: 202,758,032,400 B (188.83 GiB) in pinned host memory, one copy for all 8 ranks; per rank 0 B of HBM` (45.78 GiB per rank is the BF16-widened figure); `ENGRAM-PLAN: REFUSED decoder: …` (rc 1). PRs #8, #9. Device path UNTESTED; the decoder plan still refuses Engram (it needs a device n-gram producer and the hc trunk) |
| 4 | `world=4` | done (si-world4) | in main since `6a44326` (PR #10): `--world {4,8}` at `scripts/bench_eight_w4a8.py:375`. `bash scripts/bench-eight-w4a8.sh --dry-run --world 4` at `cf09a96` → `OK plan: world=4 weights=w4a8 collectives/token=[81, 81, 81, 81]`, `70.82 GiB on the device (max rank; min 70.82 GiB), budget 0.85 x H200 111.62 GiB`, `ALPHA n/a: no 4-rank allreduce measured`, `BENCH-eight-W4A8: PASS dry-run planning only`; `--world 8` → `[81, 81, 81, 81, 81, 81, 81, 81]`. 70.82 = 2 × 36.32 − 1.81 GiB replicated per rank (`docs/reports/world4.md`). 4-card device run UNMEASURED |
| 5 | eight-card device run | postponed | kailun's decision; no GPU, no `vastai` calls |
| 6 | preflights catch old failures | done (si-preflight; rows 7-8 si-engram) | every mode produced on purpose, 16 FAIL rows with command and line in `docs/reports/preflight-failure-modes.md` (the six modes, plus compile paths and the four stage); the black-box mode tests in `tests/mpk/test_launch.py` pass in the gate. PRs #11-#17, #47, #62-#64 |
| 7 | delete non-goal code | done (si-green) | `docs/reports/non-goal-removed.md`: 15 audit modules deleted whole, 2 in part, 2 kept with reasons (GLM/Kimi planners for the server dry run; `convert-w4a8.py`'s BF16 path); 3,091 lines plus 30 interface-surface entries; local tag `archive/pre-item7` = `f7ad8b6`. PRs #22, #26, #27, #32, #35, #36, #39, #43, #45 |

## Beyond the seven items

Merged PR evidence, read with `gh pr view N --repo cklxx/superinfer --json number,title,body,mergedAt` for N=83…90. These are the PR bodies' confirming lines, not fresh measurements from this docs-only update.

| PR | Step | Confirming line / remaining limit |
|---|---|---|
| [#83](https://github.com/cklxx/superinfer/pull/83) | Hyper-connections B1: CPU runtime glue | Queue gate: `GATE PASS pytest (162 s): 173 passed, 0 failed, 0 errors, 0 skipped`; `GATE: PASS at 0a3bc26 in 178 s`. CPU ops are inert until the builder emits them |
| [#84](https://github.com/cklxx/superinfer/pull/84) | Hyper-connections B1: builder emission and explicit device refusal | Release CPU plan: 1303 ops, all 240 hc tensors mapped. Device plan: `REGISTER-ONLY PASS: 984 of 984 ops registered`; hc refused (402 ops), `COMPILE-ONLY PASS`. Eight-card dry run remains `BENCH-eight-W4A8: PASS dry-run planning only`; no SM90 hc tasks |
| [#85](https://github.com/cklxx/superinfer/pull/85) | Hyper-connections B1: fp64 reference CLI | `python -m superinfer.mpk.adapters.cpu.hc_check` → `HC-CHECK: PASS world 1`, max hc difference 1.276e-06 (atol 0.001), max logits difference 2.344e-02 within one BF16 step 3.540e-02; ids equal over prefill + 8 decode steps. `--world 8` has identical per-step lines |
| [#86](https://github.com/cklxx/superinfer/pull/86) | Hyper-connections B1: accurate Engram refusal | Decoder refusal now says `engram_gate needs the hc_mult trunk, which the device plan does not carry (hyper-connections have no SM90 task)`, not that hc is unmodelled. Shared queue verdict: `GATE: PASS at 0a3bc26 in 178 s` |
| [#87](https://github.com/cklxx/superinfer/pull/87) | DSpark step graph: golden-token gather | TaskType 184 (`v41_dspark_golden_sm90`, patch 0010) gathers `verified[accepted - 1]`. Queue gate: `GATE PASS pytest (138 s): 180 passed, 0 failed, 0 errors, 0 skipped`; `GATE: PASS at 8a92490 in 154 s` |
| [#88](https://github.com/cklxx/superinfer/pull/88) | DSpark step graph: verify/commit/golden/heads/scatter/prepare module | `wire --register-only <release config> --packed --dspark-step 5` → `REGISTER-ONLY PASS: 42 of 42 ops registered`; `--compile-to DIR` → `COMPILE-ONLY PASS: the 42-op plan, sm_90`. Device dry-run: `DSPARK-PLAN: PASS`, but still missing the k+1-row target verify and k-row draft block passes; no device execution |
| [#89](https://github.com/cklxx/superinfer/pull/89) | Test reduction 3h: lab compare/run-log CLI boundaries | Removed one white-box function and stripped five; lab compare runs as a process, stub-server refusal uses real HTTP. Queue gate: `GATE PASS pytest (138 s): 180 passed, 0 failed, 0 errors, 0 skipped`; `GATE: PASS at 8a92490 in 154 s` |
| [#90](https://github.com/cklxx/superinfer/pull/90) | Test reduction 3i: manifest-route test asserts CLI output | Payload totals compare CLI lines (352 B), with route byte equality guarded by identical eight-rank REPORT in `test_cpu_bench_reports_identical`. Queue verdict: `GATE: PASS at 8a92490 in 154 s` |

CPU hyper-connections are implemented; device hc remains refused. The DSpark step module compiles offline, but the multi-row decoder passes remain missing. Neither milestone establishes H200 numerical parity, DSpark acceptance or device timing.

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
