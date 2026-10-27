# Task: KV cache reuse and where blocks should live (L2), for the MPK path

Work in this worktree on branch `cx-kv`. CPU only, no GPU rental. Owner: this worker.

## The problem, in kailun's words

> 很多 KV 块都是复用的，这么加载到 L2 得思考一下.

So: many KV blocks are reused across steps, and how those blocks are staged (kept in L2, re-read, or
re-uploaded) decides the decode cost. Answer it with numbers from this repo, not with advice.

## What the code says today (verify every line before relying on it)

- The engine steps one token at a time: `superinfer/engine/mpk.py:37` `max_batch_size = 1`.
- The plan the adapter wires has a page size of 64 (`PAGE_SIZE` in `superinfer/mpk/adapters/mirage/wire.py`)
  and the runtime allocates `max_num_pages` pages (`persistent_kernel.py`, `max_num_pages=`).
- The design's KV budget is in `docs/reports/g6-single-card-memory.md`: about 990 B per token across all
  layers, and 0.54 MB of sliding windows for the 2048-token request. Recompute those two numbers yourself
  from `config.json` (1 KV head, `head_dim` 512, `qk_rope_head_dim` 64, 40 layers, `sliding_window`,
  `index_topk`) and state whether they match.
- Whether the native block table is reachable from the engine: earlier work recorded that it is not
  exposed, which is why prefix reuse is off. Find the current truth with file and line.

## Deliverables

1. `docs/reports/kv-block-reuse.md`: the reuse map. Which blocks a decode step touches, which of those were
   touched by the previous step, and the hit ratio over a 256-token decode with the 2048-token context.
   Give the numbers per layer and per step, plus the bytes re-read per step if nothing is cached.
2. The L2 argument, with the hardware numbers: H200 L2 size from `nvidia-smi -q` on the laptop card is not
   valid, use the H200's published L2 and say where the number comes from. Then: how many of the hot blocks
   fit, what an `cudaAccessPolicyWindow` (persisting L2) would pin, and what that buys per step in
   microseconds at the measured 2.7 TB/s.
3. A block table interface proposal: the smallest change that lets the engine say "these blocks are still
   valid", where it lives (engine seam, adapter, or runtime), and what it would have broken in the
   single-card smoke.
4. A black-box test that does not need a GPU: a synthetic block sequence (a sliding window plus sparse
   gathers) driven through whatever reuse policy you implement or propose, asserting the hit ratio and the
   bytes re-read that your document claims. If you implement nothing, assert the arithmetic of the proposal
   against the plan's own numbers.

## Boundaries

- No rental. `export TMPDIR=/data/tmp` in every command; heavy artifacts stay on /data.
- Do not edit `superinfer/mpk/adapters/mirage/runtime/` (pinned upstream).
- Do not change `max_batch_size` or the step contract.
- One commit per idea, message states the finding, and paste the proving command's output in the message.
