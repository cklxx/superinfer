# Brief: the 8-card design for V4.1 on MPK — attention TP, MoE EP

Owner: o55 (program lead). Output: `docs/reports/8card-design.md`, plus the task list it implies.
No GPU needed for the design. The document is the deliverable; do not start renting.

## The question to answer, in this order

1. **Is one card per replica (single-stream, 8 independent replicas) viable at all?** The released
   checkpoint is 475 GB bf16 (90 shards, measured). One H200 holds 143 GB. If the answer is "no", say so
   with the division that proves it, and move on. That rules out DP without debate.
2. **attn TP + MoE EP**: is that the right split for V4.1, or should attention also be EP? Give the reason
   from the shapes: attention in V4.1 is MQA with one shared KV head (`kv_lora_rank` 512), so the KV cache
   does not shard the way multi-head attention does. Say what that costs when TP=8, and what it saves.
3. **How the 384 experts are distributed** over 8 cards, and what happens to the shared expert and to
   `n_shared_experts=1`.
4. **The communication plan**: which collective at which boundary (allreduce after attention's output
   projection, all-to-all for expert routing, or a replicated-routing alternative), how many bytes per
   token each costs, and whether Mirage's existing `allreduce` task covers it or a new task is needed.
5. **What runs today**: `world_size=1, mpi_rank=0` is hardcoded in `wire.py:702`, `max_batch_size=1` in
   `superinfer/engine/mpk.py:37`, and the builder has no per-rank sharding. The document must state which
   of these three changes first, and why that order.

## What the document must contain

- **Memory per card, as a table of real tensor groups** (attention weights, routed experts, shared expert,
  embeddings, KV cache for in 2048/out 256), with the byte count of each group and the division applied.
  Every number derived from `config.json` and the shard headers, not estimated by feel.
- **A per-step latency budget** for one decode token: the GEMM time is not the deliverable, the
  communication time is. Give bytes per token per collective and the count of collectives per token.
- **The failure modes**: what happens when a token routes to zero local experts, when the all-to-all is
  uneven, and what limits batch to 1 today.
- **An ordered task list**, each task with its acceptance test, and a note on which tasks a single H200
  can verify (build, sharding math, wiring) and which need the 8 cards (anything with a collective).

## Rules

- No adjectives where a number fits: "每卡 59 GB 权重" not "占用较低".
- Every claim about Mirage's support cites the file and line in the pinned tree
  (`superinfer/mpk/adapters/mirage/runtime/`, or `MIRAGE_SRC`).
- Do not write code in this pass. The document and the task list are the deliverable.
- The judge of the design is kailun: he reads 单流 vs TP+EP, 怎么分配, attn TP + MoE EP. Answer exactly
  those three, then the numbers behind them.
