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

## Provenance follow-up and team-bound checks

On receipt at 17:06, si-preflight supplied graph paths and then corrected initially supplied execution-time estimates (17:35–18:00, which were later than receipt). Corrected times below are worker-supplied file-mtime bounds or estimates, not independent wall-clock measurements of execution. The earlier ledger rows retain their receipt times.

| Time (CST) | Worker | Hypothesis | Finding and evidence (file:line or CLI line) | Verdict |
|---|---|---|---|---|
| ~16:56–16:58; received 17:06 | si-preflight | H2 | Node audit provenance: `event_audit.py` written at 16:56:26 in `/data/tmp/wt-si-preflight/superinfer/mpk/adapters/mirage/`; uncommitted on main `58b8754` plus worker stack. Executed graph globs under `/data/tmp/four-run/pulled/final-x/final/`: `runs-attempt1/bench-eight-w4a8-20261027T075534147129Z-c52787e/mpk-v41-*/task_graph_rank{0..3}.json` and `runs/bench-eight-w4a8-20261027T083030935311Z-7e55d78/mpk-v41-*/task_graph_rank{0..3}.json`. Reported `EVENT-AUDIT: PASS`; scribe independently checked all eight files' MD5s (below), not the audit execution. | rules out — modeled static faults only; both attempts use byte-identical per-rank graphs |
| 16:57:09 graph mtimes; received 17:06 | si-preflight | H2 | Planted-fault artifacts located at `/data/tmp/si-pf-b3/mut/{m1,m2}`; earlier abbreviated CLI outcomes `FAIL triggers ...` and `FAIL schedule ... queued behind ...`. Audit commit and complete output still pending. | open — negative-control provenance supplied, device causality unchanged |
| after 17:00:49 graph generation; received 17:06 | si-preflight | H2 | World-8 graph paths `/data/tmp/si-pf-b3/graphs/w8/r{0..7}/task_graph_rank*.json`; generated via `wire --register-only <release> --packed --world 8 --rank R --drop-engram --tokens 256 --prompt <2048 ids> --compile-to DIR`, with nvcc stubbed by `/data/tmp/si-pf-b3/graph_only.py`. Reported `EVENT-AUDIT: PASS` (49370 tasks). | rules out — modeled static faults in generated graphs; stubbed nvcc means this is not compilation or device execution evidence |
| by 17:04:13, worker-reported; received 17:06 | si-preflight | H1 | Before max-allocation fix, `wire --register-only <release> --packed --world 4 --rank 0 --drop-engram` with the new guard → `REGISTER-ONLY refused after 1386 of 1386 ops: MPK wiring: 1 NVSHMEM teams for allreduce task offsets 0..39: a tile task would read a team past the allocated array`. Guard added in `wire._register`; exact fix/guard commits pending. | supports — offline reproduction of one allocated team versus offsets 0–39; does not prove which device task hung |
| by 17:04:13, worker-reported; received 17:06 | si-preflight | H1 | After changing allocation to retain the maximum, all world-4 ranks 0–3 and world-8 ranks 0–7 report `REGISTER-ONLY NVSHMEM teams 40 >= max task_offset+1 40`. Scribe checked line 1 in all 12 `/data/tmp/si-pf-b3/teams-w{4,8}-r*.txt` files. Worker reports guard also prevents device binding with insufficient teams; gate running, expected log `/data/tmp/si-pf-b3/gateF.log`, no completed verdict yet. | supports — proposed fix satisfies the static team-array bound across all tested ranks; gate and device verification remain open |

Per-rank MD5s, independently reproduced by the scribe from both node attempts: rank 0 `8550fb8fb4f7efefc42361464affce74`; rank 1 `66d50e1a0ed19482d24eec43d21ce059`; rank 2 `3b8ed4c0e66ce93b6027f44b0fa981fc`; rank 3 `38e8110099618fc97c35188513c3a3c3`.

## Host-lifecycle review and independent team-count evidence

si-engram reviewed main `58b8754`. These rows use receipt times as requested by the worker; their initial ~16:30 analysis-time estimate is not used to timestamp later-collected second-attempt artifacts.

| Time (CST) | Worker | Hypothesis | Finding and evidence (file:line or CLI line) | Verdict |
|---|---|---|---|---|
| 17:08–17:09 received | si-engram | H1 (from H3 review) | `/data/tmp/si-b2/h3/resolve-world4-rank0.txt:1–82` records release-plan CPU resolution at `58b8754`: 80 allreduces at 5120 columns/40 tasks, followed by step 1383 `argmax_allreduce` at 32 columns/1 task. Scribe checked all 81 entries. Combined with `runtime/multigpu.py:80,192` overwrite and `runtime/tasks/hopper/allreduce.cuh:58` indexing, 80 × 39 = **3120 of 3201** allreduce tasks use indices ≥1 with only one team allocated. | supports — independent static evidence for H1; 39/40 applies per 40-task collective, not to all tasks; device causality remains open |
| 17:08–17:09 received | si-engram | H3 | Deterministic prompt generation: `superinfer/mpk/adapters/mirage/single_card.py:112–114`. Rank-independent metadata reset in `superinfer/mpk/adapters/mirage/wire.py:1171–1175` sets tokens/prompt length/step/num_new_tokens; generate calls `self.pk()` at 1190 then synchronizes at 1191 (poller synchronization at 1187). | rules out — missing common reset/seed logic in these source paths; not proof that actual rank state or device writes were identical |
| 17:08–17:09 received | si-engram | H3 | Per-request barrier exists before warmups and repetitions: `single_card.py:278,296`; rank entry supplies `barrier=comm.Barrier` at 839, with outer barriers at 838/855 (same adapter directory as above). | rules out — absent host request-barrier wiring; no runtime proof that every barrier completed |
| 17:08–17:09 received | si-engram | H3 | Split-launch selection is unconditional at `runtime/include/mirage/persistent_kernel/persistent_kernel.cuh:1800`, also used by the successful world-1 path. | rules out — split launch being unique to world 4; correctness of multi-rank scheduling still open |
| 17:08–17:09 received | si-engram | H3 | Host `nvshmem_barrier_all` at `persistent_kernel.cuh:1977` precedes worker/scheduler enqueue at 1996/2004. Worker explicitly corrected the earlier claim that utilization proved barrier completion: no post-barrier trace exists, and 100% GPU utilization does not distinguish persistent workers from e.g. `prepare_kernel`. | open — completion inferred conditionally from code order, not traced; host barrier is not ruled out by utilization alone |
| 17:08–17:09 received | si-engram | H1 | `runtime/tasks/hopper/allreduce.cuh:60–63` comments out `tile_collective_wait_block` for `NVLS_ONE_SHOT_PULL_NBI`; semantics referred to H1 owner. | open — missing wait is observed in source, causal significance not established |
| 17:08–17:09 received | si-engram | H3 | `docs/reports/artifacts/h200x4-20261027/node/system/hang-nvidia-smi.txt:10,14,18,22` shows card 0 at 77996 MiB versus 76426 MiB on cards 1–3, a 1570 MiB difference. Lines 31–37 also show three other rank processes with 518 MiB each on card 0; card totals are not solely rank-0 allocation. | open — memory asymmetry observed, cause and relation to hang not established |

No device root cause is closed by these rows. H4 findings have been requested from its owners. A static PASS, compile-only PASS or proposed fix does not establish a successful four-card request, numerical parity or performance.
