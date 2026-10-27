Your audit is merged (docs/reports/audit-main-2026-10-26.md). Now execute the items you marked as judgment calls, in this
order, one branch each, tests green at every step. kailun's rule stands: 边界清晰, 没有多余的东西, 没有第二份实现.

## Do these

1. **§3.2** Move the bench section (`single_card.py`, the bench/dry-run/eight-card block) into `superinfer/bench/` as the
   Experiment measurement helper. Keep `single_card.py` as the CLI entry that imports it. No behaviour change; the
   `BENCH-W4A8` verdict and the REPORT schema must stay byte-identical except for the `[layout ...]` label that `ffb0643`
   added.
2. **§3.1** Move `kv_reuse.py` to `scripts/`, and this time fix `ROOT = parents[2]` in the test to `parents[1]` (you
   already diagnosed that as the reason the first move looked expensive). One import change, one `-m` argument, one ROOT
   line.
3. **§2.2** Delete the three re-checks of the collective count and the six tests that only exercise the copies. Keep one
   guard in `bench_eight` phrased as a layer-plus-weights check, derived from `check_tp_shards`, not a literal 81.
4. **§2.3** One `tp_shard.rank_tensor(name, dtype, shape, data, rank, world, n)` used by both `rank_loader` and
   `CPUGroupRuntime._upload`. Delete the duplicated dtype table.
5. **§2.4** One `device_problem(cards, need_bytes)`; delete `eight_card_device_problem`.
6. **§2.5** Merge `bench_plan` and `bench_cpu` into `dry_run(world)`.
7. **§5.2/§5.3** Fix the two documents: the bench verdict line in `docs/reports/bench-harness-dryrun.md` now prints
   `[layout (8, 8, 8)]`, and the line citations in `kv-block-reuse.md` that drifted since `5066503`.

## Do not do

- Do not touch §1.1 (the spec REPORT): dspark-fusion.md plans to use it and kailun wrote it.
- Do not change any public interface, any test's measurement standard, or the REPORT schema.
- Do not touch `superinfer/mpk/adapters/mirage/runtime/`.

## Reporting

One branch per item, named `refactor-<n>`, each with `python -m pytest tests -q` tail in the commit message body. When all
seven are green, tell me the seven branch names and their test counts so I can merge them in order; do not merge into main
yourself.
