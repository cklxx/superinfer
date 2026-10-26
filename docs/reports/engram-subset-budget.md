# Engram subset capacity audit

Based on `lead3` at `9898b7e`, with CX2's preflight/subset commits
`b1ccb5d`, `7a3c9ba`, and `e50951f` applied locally. Work is on
`cx-engram-plan-audit`; `main` was not changed.

Implementation commits: `df47553` validates explicit omissions and rejects wired
consumers; `f74e354` records the dropped tables and validates the capacity budget.
The preflight runs on CPU using bundled configuration and tensor headers. No GPU
was rented, no checkpoint was downloaded, and the added tests use real plans and
header metadata without substitute implementations.

The baseline below provisions BF16 Engram row tables alongside the wired task
weights. It is a capacity calculation, and SM90 Engram execution remains refused.
The audit excludes KV, activations and runtime workspace. It includes the wired
weights' FP8 row-scale expansion, using the same rank parameter mapping as the
runtime's weight budget.

```sh
PY=/home/ckl/projects/superinfer/.venv/bin/python
$PY -m superinfer.mpk.adapters.mirage.run_preflight \
  --drop-engram-layers 1,14 --ranks 8 --record /data/tmp/cx3-engram-plan.json
```

Exact stdout (exit 0):

```text
ENGRAM-FREE SUBSET: layers 1,14 lookups not run
DROP Engram layer=1 table=layers.1.engram.embed.weight dtype=bf16 table_bytes=196611158016 owners: rank=0:rows=[0,48000771):bytes=24576394752 rank=1:rows=[48000771,96001542):bytes=24576394752 rank=2:rows=[96001542,144002313):bytes=24576394752 rank=3:rows=[144002313,192003084):bytes=24576394752 rank=4:rows=[192003084,240003855):bytes=24576394752 rank=5:rows=[240003855,288004626):bytes=24576394752 rank=6:rows=[288004626,336005397):bytes=24576394752 rank=7:rows=[336005397,384006168):bytes=24576394752
DROP Engram layer=14 table=layers.14.engram.embed.weight dtype=bf16 table_bytes=196616541184 owners: rank=0:rows=[0,48002085):bytes=24577067520 rank=1:rows=[48002085,96004170):bytes=24577067520 rank=2:rows=[96004170,144006255):bytes=24577067520 rank=3:rows=[144006255,192008341):bytes=24577068032 rank=4:rows=[192008341,240010426):bytes=24577067520 rank=5:rows=[240010426,288012511):bytes=24577067520 rank=6:rows=[288012511,336014596):bytes=24577067520 rank=7:rows=[336014596,384016682):bytes=24577068032
MPK weight capacity: wired task device weights plus configured BF16 Engram row tables; excludes KV/activations/workspace
wired baseline is capacity only; SM90 Engram execution remains refused
per-rank budget_bytes=119850000000 (0.85 x 141000000000)
wired plan (8 ranks):
rank wired_task_bytes engram_table_bytes total_bytes headroom_bytes
0 38994460928 49153462272 88147923200 31702076800
1 38994460928 49153462272 88147923200 31702076800
2 38994460928 49153462272 88147923200 31702076800
3 38994460928 49153462784 88147923712 31702076288
4 38994460928 49153462272 88147923200 31702076800
5 38994460928 49153462272 88147923200 31702076800
6 38994460928 49153462272 88147923200 31702076800
7 38994460928 49153462784 88147923712 31702076288
TOTAL 705183386624
subset plan (8 ranks):
rank wired_task_bytes engram_table_bytes total_bytes headroom_bytes
0 38994460928 0 38994460928 80855539072
1 38994460928 0 38994460928 80855539072
2 38994460928 0 38994460928 80855539072
3 38994460928 0 38994460928 80855539072
4 38994460928 0 38994460928 80855539072
5 38994460928 0 38994460928 80855539072
6 38994460928 0 38994460928 80855539072
7 38994460928 0 38994460928 80855539072
TOTAL 311955687424
```

All eight ranks own row blocks of both tables. Layer 1 drops 24,576,394,752 bytes
per rank. Layer 14 drops 24,577,067,520 bytes per rank except ranks 3 and 7, which
each drop 24,577,068,032 bytes. The total reduction is 393,227,699,200 bytes.
Each printed table sums exactly to its stated total. For every rank, the tests
independently derive dropped bytes from `rank_slice` and assert
`subset_bytes + dropped_bytes == wired_bytes`. The subset's wired task bytes also
match the existing `release_cut(8)` calculation independently.

Failure coverage includes a consumer retained in a dropped layer, missing table
metadata, an incorrect stated total, corrupted owner bytes, a one-byte mismatch
on each of the eight ranks, and a transfer between ranks that preserves the global
total but violates the per-rank identity. The printout and `plan.json` must carry
the same audit. The existing exact subset-message assertion was extended to
require the complete new output.

Validation command:

```sh
PY=/home/ckl/projects/superinfer/.venv/bin/python \
/home/ckl/projects/superinfer/.venv/bin/python -m pytest -q \
  tests/mpk/test_engram_budget.py tests/mpk/test_engram_selection.py \
  tests/mpk/test_engram_subset.py tests/mpk/test_run_preflight.py \
  tests/mpk/test_engram_refusal.py tests/mpk/test_engram_cpu.py \
  tests/mpk/test_tp_shard.py tests/mpk/test_v41_builder.py \
  tests/mpk/test_weight_budget.py tests/mpk/test_wire.py \
  tests/server/http/test_wiring.py tests/server/lab/test_run_log.py \
  tests/server/lab/test_compare_rows.py -m 'not gpu'
```

Pytest tail:

```text
....................................................                     [100%]
=============================== warnings summary ===============================
../../superinfer/.venv/lib/python3.12/site-packages/starlette/testclient.py:45
  /home/ckl/projects/superinfer/.venv/lib/python3.12/site-packages/starlette/testclient.py:45: DeprecationWarning: The anyio.abc.BlockingPortal alias is deprecated, use anyio.from_thread.BlockingPortal instead.
    _PortalFactoryType = Callable[[], AbstractContextManager[anyio.abc.BlockingPortal]]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
124 passed, 1 warning in 108.14s (0:01:48)
```

An earlier invocation without `PY` had 123 passes and one environment failure:
the ledger script could not find this worktree's `.venv/bin/python`. Supplying
its supported `PY` setting resolved that failure; no assertion was relaxed.
Import/error lint checks, `bash -n scripts/run-v41-mpk.sh`, `git diff --check`,
and a scan of added code for the forbidden word also passed.

The final base refresh from `f0b2d6d` to `9898b7e` changes only the supervisor's
documentation. The tested Python and shell source trees are identical after
that refresh.
