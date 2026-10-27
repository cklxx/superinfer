# 4×H200 hang investigation — 2026-10-27

Offline investigation log maintained by si-clean. Baseline: main `58b8754`; assignment: `/data/tmp/si-briefs/hang.md`. The [run report](h200x4-run-2026-10-27.md) records the device observations; this log separates those observations from proposed causes. No new rental or device run is authorized by this investigation; the user decides the next rental.

## Established observations

- Release W4A8, 40 layers, world 4, (4,4,4) cut, 1386 ops/rank, 81 collectives/token/rank, hc enabled (402 plan ops), Engram dropped. Evidence: `docs/reports/h200x4-run-2026-10-27.md:46–51`.
- Single node, all 12 peer links NVLink, OpenMPI 4.1.2; NVSHMEM 3.8.0 wheel per the shared brief (`/data/tmp/si-briefs/hang.md:4–5`). Bootstrap passed; this does not prove runtime collective correctness. Evidence: `docs/reports/h200x4-run-2026-10-27.md:37`.
- Both attempts (`c52787e`, `7e55d78`), all four ranks: `[MPK INIT] Total tasks: 57010, Total events: 2208`; no completed first request. The second attempt had per-warmup progress logging but no `warmup 1/2` after five minutes. Evidence: `docs/reports/h200x4-run-2026-10-27.md:17–19,40–41`; each `rank-{0,1,2,3}.stdout:64` in both attempt directories below.
- Every rank logs `ibrc.cpp:1952: error status: 7 (NVSHMEMX_ERROR_INTERNAL) no IB devices found` before MPK INIT (`rank-{0,1,2,3}.stdout:62`, both attempts). This is an observed transport warning, not proof that missing IB caused the hang; NVLink is present.
- At 16:47 CST: GPU utilization 100%, memory utilization 0%, approximately 125 W/card; no device error printed. This is consistent with waiting/spinning but does not identify the task or distinguish H1–H3. Evidence: `docs/reports/h200x4-run-2026-10-27.md:21–28`; `docs/reports/artifacts/h200x4-20261027/node/system/hang-nvidia-smi-q.txt:24,66,141,183,258,300,375,417`.
- No `SYS_PTRACE` in the container, so py-spy was refused; no task trace identified the wait. The successful historical H200 configuration was an 8-layer, single-card fixture without hc or NVSHMEM, not this release/world-4 configuration. Evidence: `docs/reports/h200x4-run-2026-10-27.md:73–79`.

Evidence roots: committed logs under [artifacts/h200x4-20261027/](artifacts/h200x4-20261027/), with attempts at `node/attempt1-c52787e/` and `node/attempt2-7e55d78/`. Full collected data, including `task_graph_rank*.json`, is local at `/data/tmp/four-run/pulled/final-x/final/` (shared brief, lines 2–3); it is not implied to be committed with this report. Do not execute collected scripts to inspect evidence.

## Hypotheses and owners

| ID | Hypothesis / isolating work | Owner | Initial status |
|---|---|---|---|
| H1 | NVSHMEM at 4 PEs: allreduce tasks, teams, signal/wait, transport initialization without IB | si-manifest | open; static team-allocation finding below |
| H2 | Unsatisfiable event graph / task dependencies, including hc tasks | si-preflight | open beyond the static audit's modeled checks |
| H3 | Host multi-rank request lifecycle: launch, barriers, metadata, step counter, first-request prefill | si-engram | open |
| H4 | Fast isolating configuration (few layers, world 4, hc on/off, NVSHMEM on/off where possible) and watchdog naming the stuck task | si-world4 / si-preflight | open; diagnostic work, not a causal claim |

## Findings ledger

Times are CST on 2026-10-27. `received` means the worker supplied no execution time; it is the scribe's receipt time, not a reconstructed measurement time. Each row records one finding. `supports` is evidence for a hypothesis, not device confirmation; `rules out` applies only to the named modeled failure; `open` means unresolved. Worker-reported CLI results are not represented as rerun by the scribe. Missing command paths, revisions or log artifacts are requested directly and added in follow-up rows.

Runtime source paths abbreviated as `runtime/` below are under `superinfer/mpk/adapters/mirage/runtime/` at baseline `58b8754`, unless a row names another revision.

| Time (CST) | Worker | Hypothesis | Finding and evidence (file:line or CLI line) | Verdict |
|---|---|---|---|---|
| 17:03–17:04 received | si-preflight | H2 | Worker reports `python -m superinfer.mpk.adapters.mirage.event_audit <graphs>` → `EVENT-AUDIT: PASS` for both node world-4 attempts: 57010 tasks, 2208 events, 3201 allreduce tasks/rank, 1608 hc tasks; attempts' rank-0 graph MD5 `8550fb8fb4f7efefc42361464affce74`. World-8 offline graph at 2048+256 also PASS (49370 tasks). Model covers trigger counts, 128-worker round-robin queues (`runtime/include/mirage/persistent_kernel/persistent_kernel.cuh:1429–1470`), cross-rank allreduce rendezvous and hc read-after-write. Exact graph paths, audit commit and output artifact requested. | rules out — modeled static trigger/queue/rendezvous/hc-dependency faults in the audited graphs; runtime execution remains open |
| 17:03–17:04 received | si-preflight | H2 | Audit negative controls reportedly detect a dropped trigger (`FAIL triggers ...`) and same-worker inversion (`FAIL schedule ... queued behind ...`). These are worker-provided abbreviated CLI lines; complete command/output artifact requested. | open — supports audit sensitivity to those planted faults, not a separate device-cause verdict |
| 17:03–17:04 received | si-preflight | H1 | `runtime/multigpu.py:75–80` overwrites the team count; allreduce registration calls it at line 192. Worker reports final argmax grid 1 leaves one allocated team while node allreduce task offsets span 0–39. Allocation uses the resulting count at `runtime/include/mirage/persistent_kernel/persistent_kernel.cuh:1736–1758`; `runtime/tasks/hopper/allreduce.cuh:58` indexes `teams[task_offset]`. Scribe confirmed the overwrite, call, allocation and indexing sites on `58b8754`; graph-offset/registration-order evidence requested. | supports — potential out-of-bounds team access for offsets 1–39; device causality unproven, fix pending with H1 owner |

No root cause is closed by the initial rows. H3 and H4 findings have been requested from their owners. A static PASS, compile-only PASS or proposed fix does not establish a successful four-card request, numerical parity or performance.
