# Single-card smoke Engram config provenance

The CPU reproduction on this branch identified an input-selection problem before `_unmodeled`:

1. `single_card.run --dry-run` called `dry_run(base)` without forwarding `--fixture`.
2. `dry_run` called `fixture.fixture_index()` without a config.
3. `fixture_index` called `fixture_config()`, whose source was
   `copy.deepcopy(dict(config or weights.release_index().config))`.
4. That release template declares Engram layers `[1, 14]`. Cutting to `SMOKE_LAYERS` retains layer 1, so the
   generated config has `engram_layer_ids=[1]`, even if the selected on-disk config has no Engram keys.
5. `_unmodeled` correctly records that declaration, and the device guard correctly refuses it.

The generated smoke checkpoint omits Engram tables. Its default config now omits the Engram module too.
Passing an explicit config to `fixture_config` retains its declarations. The dry-run now reads the selected
fixture's `config.json` when present, using a header-only fixture index; if absent, it checks the generated
default without writing a full checkpoint. Existing configs that declare Engram still refuse, including the
eight-card release. Neither `_unmodeled` nor the Engram wiring guard was weakened.

The reported direct call `build_v41_graph(cfg, seq_len=2048, max_new=256)` returning an Engram omission for a
config with no Engram keys did **not** reproduce on this checkout. With all Engram keys removed from the
release-width fixture config, the existing builder returns 196 ops and unmodeled keys
`['hc_mult', 'quantization_config', 'candidate_topk_blocks']`, without mutating its input. Regression coverage
checks absent, empty and nonempty declarations for both flat and nested configs, and checks that an explicitly
Engram-bearing on-disk fixture still ends the dry-run with an Engram refusal.

Validation uses the existing Python environment, CPU execution only, with `TMPDIR=/data/tmp`, hidden CUDA
devices, single-thread BLAS settings, `PY` set to the environment's Python and `LD_LIBRARY_PATH` including its
`site-packages/z3/lib`. A dry-run PASS checks planning, native registration when available, and the tiny CPU
protocol. It does not establish GPU execution or performance.

CPU results before committing:

```text
python -m pytest tests/mpk -q
257 passed, 77 skipped, 2 warnings in 268.51s (0:04:28)
```

```sh
export TMPDIR=/data/tmp
LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/z3/lib" PY="$PWD/.venv/bin/python" bash scripts/smoke-w4a8.sh --dry-run
```

The command exits 0, reports `REGISTER-ONLY PASS: 196 of 196 ops registered` (offline, no compile or launch),
and ends with:

```text
SMOKE-W4A8: DRY-RUN PASS mpk/cpu 1 card, bf16 activations, w4a8 weights, in 16 out 8: 0 collectives/token = 0.0 ms at alpha 34.68 us, ttft 645.376 ms, itl p50 40.404 / p95 40.658 ms, 24.75 tok/s decode (8.62 e2e), peak HBM n/a, ids [1491, 2516, 4737, 8004, 24938, 19968, 31464, 23220]
```
