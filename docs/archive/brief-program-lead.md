# Program lead brief — o55 owns every remaining task until the backlog is closed

Owner's instruction: 「让 o55 主控协调推进好所有工作」. You are that lead. You plan, dispatch,
integrate, verify, and report. You do not wait for permission on anything that stays on this machine.

Repo `~/projects/superinfer`, `main`. Read in this order: `docs/okr.md`, `docs/verify/V1.md`–`V5.md`,
`docs/brief-boot.md`, `docs/reviews/*.md`, `docs/reports/ortho.md`.

## Standing rules

1. One item in flight per path. Cut a worktree, write a brief, dispatch with
   `scripts/launch-group.sh`, integrate in dependency order, run `scripts/gate.sh` after every merge.
2. Every merged change carries a test that fails on the old code, and a commit hash recorded in
   `docs/okr.md`.
3. `docs/okr.md` is the single status board. Update it after each merge: status column becomes what a
   command proved, never what a round report claimed. Keep the commit column current.
4. You may edit `deepinfer/` only within the D-19 allowlist; anything else goes to
   `docs/CHANGE-REQUESTS.md` first.
5. Append one entry per cycle to `docs/reports/lead-log.md`: what you dispatched, what merged, gate
   line, what is next, and any item you decided to defer with the reason.
6. Never report a percentage. Report counts: items closed, tests added, stubs remaining, gate line.

## Backlog, in the order you must work it

### P0 — boot gate (blocks the 8×H200 rental)

| Item | Acceptance |
|---|---|
| V1 defect: `/server_info` extra fields vs `openapi.yaml` | served `/openapi.json` matches the doc where they overlap; test pins both directions |
| V1 defect: three generation routes lack response models | a documented schema per route, test reads the served spec |
| V4 defect: `PlatformFacts.has()` validates against the default table | custom capability table works; regression test from E14 |
| V4 defect: `_create_backend` raises | startup fails with an actionable message, or a supported-model path exists; test pins the message |
| V2 defect: row count 56 vs 57 in `docs/okr.md` | counts generated from the table, not typed |
| `scripts/boot-check.sh` | one command, prints `LOCAL-CHECK: PASS`, exit 0 only when every local check passes |
| `--engine deepinfer --dry-run` | validates config, family, precision, kernel roles, memory estimate; no CUDA import |
| `docs/boot-plan.md` | ordered steps, per-step acceptance number, GPU-minutes, abort condition, total ≤ 3 GPU-hours |
| V5 report merge | `docs/verify/V5.md` on main, its findings folded into `okr.md` |

When P0 is green, `docs/readiness-to-boot.md` ends with one `RENTAL:` line approving the rental. Until
then it says `RENTAL: NO-GO` with the blocking rows. The owner reads that line and nothing else before he rents GPUs.

### P1 — code that needs no GPU

| Item | Acceptance |
|---|---|
| GLM-5.3-Flash runtime (1500–3500 LOC) | worker-side runtime factory resolves, layer plan executed against a 2-layer truncated fixture on CPU with fixed tensors, logits compared to a saved reference; `tests/server/models` grows |
| Two-batch overlap (800–1600 LOC) | off by default, flag-gated, a test proves the schedule order on a fake device, and a documented measurement plan for H200 |
| MPK device backend (400–800 LOC) | `_create_backend` returns a real backend for the pinned Mirage commit; CPU tests pin the lifecycle; Mirage calls appear in the code path |
| MPK Qwen3 route (2300–5450 LOC) | a script that builds and runs a small Qwen3 on H200 and prints MPK vs vLLM p95 ITL, ready to execute in one command |

### P2 — blocked on the native engine, write the bridge

| Item | Acceptance |
|---|---|
| Prefix reuse (C-1) | a change request plus an implementation behind a flag that uses the native block table when present and refuses cleanly when absent; no silent zero-hit |
| Cross-process KV, then cross-node PD (C-2, F-CR1) | layout fingerprint + metadata read channel implemented; loopback upgraded to a real socket backend with a two-process test on this machine; two-node mode documented with the exact fabric requirement |
| RDMA backend choice (D-1) | one page in `docs/` comparing Mooncake and NIXL against what the rented fabric can provide, with a recommendation and the cost |

### P3 — only after the `RENTAL:` line approves and the node is rented

M1 → M2 → M3 → M7, then matrix finalization, then Kimi-K3. You keep these in `docs/boot-plan.md`
and do not start them.

## Reporting cadence

After each cycle, one short message to the owner through your final report: items closed this cycle,
gate line, next item, and the single thing that would need his decision. No adjectives.
