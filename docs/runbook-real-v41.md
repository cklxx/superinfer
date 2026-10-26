# Runbook: V4.1-Flash on 8×H200 with the MPK engine

Numbers first: the released checkpoint is **475 GiB** (510.29 GB) across 48 shards, FP8/FP4 on disk (`docs/reports/g0-storage-map.md`). One H200 holds 143 GB, so
8 cards (1.1 TB) is the smallest safe layout; 4 cards (563 GB) leaves nothing for KV and activations.
8×H200 on vast.ai is about **$27/h**; a 2-hour round is about **$55**.

## Before renting (already done, keep them done)

- `scripts/build-mirage-native.sh` builds the patched tree; `build-mirage-vendor.sh` does not (it skips
  the V4.1 task patches and the runtime then rejects every `v41_*` task).
- python 3.12, torch 2.8, cmake >= 3.24, and the z3 the core links against must all be on the node.
- First tokens through `/v1/completions` were produced on 2026-10-26 (docs/reports/h200-first-tokens.md).

## The round

1. Rent `gpu-8x-h200` with **600 GB** disk. Put the checkpoint on the same disk.
2. In parallel: start the 475 GB download (`huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash
   --local-dir /workspace/v41`) and the native build. Neither waits on the other.
3. `scripts/node-preflight.sh` on the real checkpoint: every plan weight resolves to a shard tensor, the
   tokenizer loads, `flashinfer.mla` present if the deepinfer engine is used for the baseline.
4. MPK first, 8 greedy tokens, then a fixed benchmark: 1 request, batch 1, in 2048, out 256, 100 warmup,
   3 reps, report TTFT / ITL p50 / p95 / tok/s / peak HBM, plus the first 32 token ids for determinism.
5. Baseline in the same round: `--engine deepinfer` with the same protocol. Two engines, one protocol,
   otherwise the comparison means nothing.
6. Destroy the instance the moment the numbers are recorded.

## Abort rules

- If the weights do not resolve to shard tensors at step 3, stop: the mapping is wrong and nothing after
  that is meaningful.
- If the megakernel does not compile in 20 minutes, keep the log and destroy (the compile is deterministic
  for a given plan; a slow compile is a real finding about the plan, not a reason to wait).
- Never leave a stopped instance: stopped still bills the disk.

## Open gaps this round will not close

- `max_batch_size = 1` in `superinfer/engine/mpk.py`: batch is one request at a time.
- No prefix reuse: the native block table is not exposed, so every request is cache-less.
- PD separation is refused by `_make_native_engine()`; this round is UNIFIED only.
