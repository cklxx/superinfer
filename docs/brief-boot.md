# Boot-readiness brief — prove it is safe to rent 8×H200, or make it true

Owner's verdict: 「当前的进展还不足以开机。让 o55 向我证明可以开机了，如果没有就做到可以开机为止。」

Repo `~/projects/superinfer`, `main` at `fab7c89`. You are the lead for this round. You may fix code,
dispatch codex workers, and merge. You may NOT approve the rental without evidence, and you may NOT leave a
failing row unfixed if it is fixable on this machine.

## The four verifier reports already found real defects — start there

Read `docs/verify/V1.md` … `V4.md` in full. Each graded 部分, and each named blocking facts:

- **V1**: `/server_info` returns `disagg` and `disagg_reason` that `docs/openapi.yaml` does not
  declare (`additionalProperties:false`), and the three generation routes have
  `response_model=None`, so the served `/openapi.json` advertises empty schemas. The documented
  contract and the running service disagree.
- **V2**: `docs/okr.md` says 56 kernel rows; the table, probe and parity test say 57. Engram
  conversion is rejected at `deepinfer/platform.py:271`. The GLM and Kimi runtime factory is still a
  TODO at `superinfer/models/ports/worker.py:8`.
- **V3**: `_make_native_engine()` rejects prefix reuse (`deepinfer_adapter.py:598`) and PD (`:603`).
  No network or device KV transport exists.
- **V4**: a real bug — `PlatformFacts.has()` validates against the default capability table even when
  the facts came from an alternate table (`platform.py:32` vs `:212`), so a valid custom table raises
  `ValueError: Unknown capability`. And `_create_backend` unconditionally raises (`mpk.py:57`).

## Definition of SERVICE-GATE — all six, each with a command

Write these as `docs/readiness-to-boot.md`, one row per criterion, with the command and its real
output. A row that fails lowers `SERVICE-GATE: n/6` and blocks the rental.

1. **No contract drift.** The served `/openapi.json` equals `docs/openapi.yaml` where they overlap:
   every declared route present, no undeclared field in a served response, and every generating
   route carries a documented response schema. Test it; do not eyeball it.
2. **No local defect left from V1–V4.** Each named defect above is either fixed with a new test, or
   documented as a genuine hardware item with the exact resource needed. The `PlatformFacts.has()`
   bug is a code bug: fix it.
3. **Preflight is one command, with an exit code.** `scripts/boot-check.sh` must, on a machine with no
   GPU: run the gate, run the public-API black box over all 8 routes, validate `docs/openapi.yaml`,
   resolve the precision profile for all three families from their real `config.json`, and print a
   `LOCAL-CHECK: PASS|FAIL` line. Exit 0 only when every check passes.
4. **A dry-run for the real engine.** `python -m superinfer.server --engine deepinfer --dry-run
   --model <dir>` must validate: checkpoint config parses, family resolves, precision profile
   resolves for this platform, kernel roles all resolve, memory estimate printed, and every missing
   prerequisite named in one line. It must not import CUDA or load weights. This is what stops the
   first H200 hour from being spent on a config typo.
5. **A GPU session plan with per-step pass/fail and cost.** `docs/boot-plan.md`: the exact ordered
   commands for one 8×H200 node, M1 → M2 → M3 → M7, each with the acceptance number, the GPU-minutes,
   the abort condition (numerical, capture, or OOM), and what to write down. Total must stay at or
   under 3 GPU-hours. Include the single command that produces the four metrics per run (TTFT, p50,
   p95, tok/s) so no one hand-crafts a benchmark at the console.
6. **A rollback.** What to tear down, what to keep, how to prove the machine is clean before
   releasing it.

## How to work

- Fix the defects yourself or dispatch codex workers via `scripts/launch-group.sh`, one worktree per
  fix, integrated in dependency order, gate green after every merge.
- Every fix carries a test that would fail on the old code. State the test name in the report.
- Keep `docs/okr.md` honest: update the row counts and statuses to what V1–V4 measured, not what the
  round reports claimed.

## Report

`docs/readiness-to-boot.md` carries `SERVICE-GATE: <n>/6` after its criteria table and ends with one
`RENTAL:` line, the only one in the repo (`docs/vocabulary.md`): approved, with <n> checks green and
no failing row; or `NO-GO`, naming each blocking row, its missing item and who must supply it.

Plus `docs/reports/boot-readiness.md`: the defects fixed with commit hashes and test names, the two
defects you chose not to fix with the reason, `scripts/boot-check.sh` output pasted verbatim, and the
GPU-hour estimate with how you got it.
