# Make the eight-card fetch a manifest, not a copy

Work in this worktree on branch `codex-manifest`. CPU only — the account has no GPU credit, so nothing may need a device.

## The problem, with the numbers we measured

`scripts/bench_eight_w4a8.py:fetch()` writes a per-rank copy of the checkpoint: eight ranks × 64,776,101,6xx B =
**518 GB copied** on a node that already holds the 476 GB snapshot. It took **25 minutes** of a 2 h 37 min run and made
`/workspace/src` grow from 476 GB to 968 GB. The convert step before it was worse: `CONVERT PASS … 510,286,023,000 bytes,
0 requantised groups` proves the release is **already** W4A8 (MXFP4 experts, FP8 dense), so it rewrote the checkpoint
byte for byte for 65 minutes.

`superinfer/mpk/builders/tp_shard.py:rank_slice(name, shape, rank, world, n_experts)` already returns the slice a rank
stores, computed from the name and shape alone. So the rank's view can be **described** instead of materialised.

## What to build

1. `fetch()` gains a manifest mode: for each tensor the rank stores, record `(source shard file, dtype, shape,
   data_offsets, slice)` where `data_offsets` come from the safetensors header already parsed there. Write it as
   `rank-N.manifest.json` in the cache dir. No shard bytes are copied.
2. A reader the loader can use: `read_tensor(manifest, name)` returning the bytes for that rank's slice, read with
   `os.pread` on the source file. It must handle expert tensors that the rank stores only partly.
3. `--no-copy` (default on) and `--copy` (the old behaviour) so the two can be compared.
4. The bench must run end to end with `--no-copy` on a CPU-sized fixture, and the report must be identical to the
   `--copy` run's report when the fixture is the same (this is the acceptance test).

## Constraints

- `export TMPDIR=/data/tmp`. No GPU rental, no `vastai` calls.
- Black-box tests in `tests/mpk/test_bench_eight_manifest.py`: build a tiny synthetic checkpoint (2 layers, 2 experts is
  enough), run both modes, assert identical tensors and identical report fields.
- Do not change the REPORT schema, the verdict line, or `single_card.py`.
- `python -m pytest tests -q` must stay green (main is at 479 passed / 103 skipped).

## Report back

The manifest size for a real rank (compute it from the header data you already parse — no download), the bytes read per
rank in no-copy mode, the test count, and the one thing a real run would add that CPU cannot.
