# Brief (revised): the design follows one objective — the fastest single stream

This replaces `docs/brief-8card-parallel.md`. That version baked my opinion (attn TP=8 + MoE EP=8) into
the question, which is wrong. The objective comes from kailun and only from him:

> 目标：单流跑得最快。然后从目标推 TP 应该是几、EP 应该是几，或者必须 TP8 / EP8。

So the design is a **derivation**, not a preference. Every choice must fall out of the numbers for
batch = 1, one request, one token per step.

## The facts to derive from (measured, not assumed)

From the released `config.json` (fetched 2026-10-26):

| field | value |
| --- | --- |
| hidden_size | 5120 |
| num_hidden_layers | 40 |
| num_attention_heads | 64 |
| num_key_value_heads | 1 (MQA) |
| head_dim | 512 |
| qk_rope_head_dim | 64 |
| q_lora_rank | 1280 |
| o_lora_rank | 1024 |
| o_groups | 8 |
| moe_intermediate_size | 2304 |
| vocab_size | 129280 |
| quantization | weight fp8, block 32x32, expert_dtype fp4 |

The checkpoint is **475 GiB** (510.29 GB) across 48 shards (measured from the shard headers, `docs/reports/g0-storage-map.md`).
That 475 GiB is already fp8/fp4, not bf16, and 188.83 GiB of it is Engram n-gram tables that can live in host memory, which leaves
285.76 GiB on the GPU. One H200 is 143,771 MiB (140.4 GiB). So the card count is bounded from below by memory: 285.76 / 140.4 ≈ 2.04, and
with KV, activations and the persistent kernel's own buffers, the real floor is above that. Compute the
floor; do not assume 8.

**Our builder is bf16-only today** (`weights.py` raises `DtypeMismatchError` when the checkpoint dtype
differs from the plan dtype). That is a blocking constraint for the real model and must appear in the
task list before any parallelism work: you cannot measure a split until the weights load at all.

## What the document must produce

1. **The objective function, written down**: per-token latency for batch 1 = compute + communication, with
   the terms named. The design is the minimiser of that expression, not a slogan.
2. **A table over the search space**: card count N (the smallest that fits, then N+1 … up to 8), and for
   each N the viable (TP, EP) pairs, with per-card weight bytes, per-token collective bytes, collectives
   per token, and the resulting latency term. Mark every cell that does not fit as infeasible with the
   byte count that rules it out.
3. **The recommendation it implies**, with the margin over the runner-up. If the answer is TP8+EP8, say so
   because the table says so; if it is TP4+EP2 on 4 cards, say that instead.
4. **KV cache under each split**: one KV head means the KV cache cannot be split by head. Say exactly what
   that costs per token per card, and whether it forces any split.
5. **What must be measured on hardware** versus what is derived on paper, and the smallest rental that
   settles the difference.
6. **The ordered task list**, each with an acceptance test, starting with whatever unblocks the first
   measurement.

## Rules

- No opinion without a number next to it. "Latency is better with fewer collectives" is fine only with the
  bytes and microseconds that show by how much.
- Cite Mirage's support with file and line in the pinned tree.
- No code, no rental in this pass. The document is the deliverable.
- If the numbers say the fastest single stream is a single card at fp8/fp4 (i.e. the model fits), that is
  a legitimate answer and must be reported as such — the objective is speed, not the number of cards.
