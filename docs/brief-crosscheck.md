# Cross-validate the manifest approach against the copy approach

You are the independent checker. Another worker is converting `scripts/bench_eight_w4a8.py:fetch()` from "copy each
rank's 64.78 GB slice" to "describe each rank's slice as a manifest of (file, byte range) and read it on demand".
Your job is to find where that claim is false. Do not take their word for anything.

Work in this worktree on branch `codex-crosscheck`. CPU only: the account has no GPU credit.

## Build your own oracle, from the code that exists today

1. Read `superinfer/mpk/builders/tp_shard.py:rank_slice`, `split_axis`, and `scripts/bench_eight_w4a8.py:fetch()`.
2. With a **synthetic** checkpoint you write yourself (2–4 layers, 4 experts, small dims), compute for rank 0…7:
   - the set of tensors each rank stores and the slice it stores (call `rank_slice` directly);
   - the expected bytes of each slice, taken from the synthetic data with a plain numpy slice.
3. Then compare against the manifest route: for every tensor in every rank's manifest, read through the new reader and
   assert it equals the numpy slice byte for byte.

## Then attack it

Look for the cases where a manifest cannot equal a copy:

- Layer-parallel tensors sliced on dim 0, expert-parallel tensors sliced on the expert dim, and tensors no rank but one
  stores (None from `rank_slice`).
- `data_offsets` are per shard, not per tensor: check the arithmetic for a shard with many tensors and for the two
  101.5 GB shards where offsets exceed 2^31 (the release has them).
- Tensors split across a shard boundary — do they exist in the release index? Prove it from the index file's offsets.
- The mtp.* tensors: `docs/reports/artifacts/v41-ownership-w8.tsv` says 7.933 GB of them are owned by nobody.

## Deliverable

`docs/reports/manifest-crosscheck.md`: the oracle you built, every mismatch with the exact tensor name and byte offset,
and a verdict line `MANIFEST-CHECK: PASS|FAIL <one clause>`. If a case cannot be settled without a device or the real
checkpoint, say which and mark it open — do not guess.
