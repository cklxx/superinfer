# world=4: the (4, 4, 4) cut planned on the CPU; 4-rank alpha n/a

Item 4 of `docs/brief-o55-lead.md`. `scripts/bench-eight-w4a8.sh --world {4,8}` (default 8) plans and fetches the
(N, N, N) cut. Device runs stay 8-rank only: `bench_rank` takes 8 MPI ranks, and no 4-rank alpha has been
measured. `--world 4` without `--dry-run`/`--fetch-only` fails with
`BENCH-eight-W4A8: FAIL ValueError: world 4 device run is not wired (bench_rank is 8-rank, alpha n/a); ...`
before it downloads anything.

## Closing numbers (CPU, branch si-world4 on main 36bc44a)

| | world 8 | world 4 |
| --- | --- | --- |
| collectives per token per rank | `[81]` x 8 | `[81]` x 4 |
| device weight bytes per card (mapped, max rank) | 38,994,460,928 B = 36.32 GiB | 76,045,198,848 B = **70.82 GiB** |
| stored rank bytes (`SHARD`, includes the Engram table rows) | 64,776,101,896 B (max) | 127,148,460,360 B (max) |
| Engram tables per rank, beside the weights | 45.78 GiB, fits (headroom 29.5 GiB) | 91.56 GiB, **does not fit**: headroom -50.76 GiB |
| alpha | 34.68 us (`alpha-measured-8xh200.md`) | **n/a**: not measured, not inherited |
| strict ownership per rank (analysis only) | 63.664 GB | 127.329 GB |

```
export TMPDIR=/data/tmp
scripts/bench-eight-w4a8.sh --dry-run --world 4
  ALPHA n/a: no 4-rank allreduce measured; .../alpha-measured-8xh200.json is 8-rank and is not inherited
  OK fabric: dry-run requirement only, UNMEASURED: all 12 peer links NVLink
  DRY release cut: 40 layers, w4a8 weights, 4 ranks of 984 ops; collectives per token per rank [81] (after argmax 1, after moe_combine 40, after o_proj 40)
  DRY map: 0 unmapped ops, 46408 packed tensors, packed refusal none; 70.82 GiB on the device (max rank; min 70.82 GiB), budget 0.85 x H200 111.62 GiB
  DRY engram tables: 384006168 + 384016682 rows x 256 x 2 B = 366.22 GiB, 91.56 GiB per rank over 4; resident beside the weights 162.38 GiB, headroom -50.76 GiB per rank (does not fit on the device; the tables must stay in host memory)
  DRY collective time: 81 x alpha n/a (no 4-rank allreduce measured; the 8-rank alpha is not inherited)
  OK plan: world=4 weights=w4a8 collectives/token=[81, 81, 81, 81]
  COMMAND n/a: the device bench (bench_rank) is 8-rank only; world 4 is planned, not run
  BENCH-eight-W4A8: PASS dry-run planning only; device timing, determinism and fabric UNMEASURED
scripts/bench-eight-w4a8.sh --dry-run            # world 8
  OK plan: world=8 weights=w4a8 collectives/token=[81, 81, 81, 81, 81, 81, 81, 81]
```

`collectives.txt` in the two run directories: `[81, 81, 81, 81]` and `[81, 81, 81, 81, 81, 81, 81, 81]`.

At world 4, full Engram therefore needs item 3's host-resident tables. The weights alone fit: 70.82 of 111.62 GiB.

## Why 70.82 GiB and not the brief's ~72.6

72.63 GiB is 2 x 36.32 GiB, i.e. world 8's per-card bytes doubled. Only the split part doubles, though. The
tensors the serving cut keeps whole on every rank (`ownership.SERVING_REPLICAS`) have the same size at either world.
With per-card bytes h(w) = R + S/w, the two dry-run points give:

    R = 2 h(8) - h(4) = 1,943,723,008 B = 1.81 GiB   replicated on every rank (device layout)
    S = h(4) - R      = 74,101,475,840 B = 69.01 GiB  the split weights
    h(4) = 2 h(8) - R = 72.63 - 1.81 = 70.82 GiB

```
.venv/bin/python -c "
from superinfer.mpk.adapters.mirage import single_card as sc
h={w: max(sc.target_plan(w, sc.PROTOCOL, log=lambda m: None, alpha=None)['rank_bytes']) for w in (4,8)}
R=2*h[8]-h[4]; S=h[4]-R
print('held', h); print('R', R, round(R/2**30,4), 'GiB; S', S, round(S/2**30,4), 'GiB; 2*h8', round(2*h[8]/2**30,4))"
held {4: 76045198848, 8: 38994460928}
R 1943723008 1.8102 GiB; S 74101475840 69.0124 GiB; 2*h8 72.6328
```

R is measured in device-mapped bytes, so it is not the stored 2,403,743,168 B that `test_ownership.py` pins for the
checkpoint's replicas. That figure counts tensors at their stored width, including any the plan does not map.

## World 8 output is unchanged

Dry run of main 36bc44a (a detached worktree) against this branch, with the run-directory path removed:

```
diff <(sed 's/bench-eight-w4a8-[^ ]*//;s#/data/tmp/si-world4-runs/[a-z]*##' base-w8.txt) \
     <(sed 's/bench-eight-w4a8-[^ ]*//;s#/data/tmp/si-world4-runs/[a-z]*##' new-w8.txt)
4c4
< ALPHA 34.68 us from /data/tmp/wt-si-world4-base/docs/reports/artifacts/alpha-measured-8xh200.json; NCCL estimate, not measured Mirage time
---
> ALPHA 34.68 us from /data/tmp/wt-si-world4/docs/reports/artifacts/alpha-measured-8xh200.json; NCCL estimate, not measured Mirage time
```

The checkout root is the only difference. The world-8 REPORT `target` field is still `release (8,8,8) shard`; it is
now built from `world`.

## Ownership TSV

`docs/reports/artifacts/v41-ownership-w4.tsv`: 1,613 rows, 127.329 GB owned by each rank, 0 replicated by name.
Regenerated under the default MoE layout (tp): the routed experts' rows now split by intermediate columns, w1/w3
along axis 0 (`0:0-576;1:576-1152;...`) and w2 along axis 1 (`0:0-288;1:288-576;...`), instead of whole experts
(`0:0-96;...`, axis `expert`). The byte totals are unchanged: a column cut of every expert holds as many elements
as a block of whole experts. `v41-ownership-w8.tsv` regenerates byte-identical under either layout's totals; it is
the ep map and is left as committed.

```
C=tests/server/models/checkpoints/deepseek_v4_1
.venv/bin/python -m superinfer.mpk.builders.ownership --tensors $C/tensors.tsv --config $C/config.json --world 4 --out docs/reports/artifacts/v41-ownership-w4.tsv
  rank 0: owns 127328868432 B = 127.329 GB   (ranks 1-3: 127328869040, 127328868776, 127328879792)
  owned 509315486040 of 509315486040 B (1613 rows); replicated by name: 0
```

## Still open

- The 4-rank alpha: one 10,240 B allreduce over 4 H200s, measured the same way as `alpha-measured-8xh200.md`. Until
  then every world-4 collective time is n/a.
- A world-4 device run: `bench_rank`/`sc.bench --layout` take 8 ranks only.
- `--cpu-fixture` is refused with `--world 4`.

Tests: `tests/mpk/test_world4.py` (dry run, argument refusals, device-run refusal, rank-1-of-4 manifest slices under
the default tp layout, `target_plan(4, alpha=None)`).
