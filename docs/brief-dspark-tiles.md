# Task: the DSpark verification tile problem — expert work scales with draft length

Owner: the worker reading this file. Work in the worktree it sits in, on the branch named in your queue
item. CPU only, no GPU rental. Two workers get this same brief and must answer **independently**: do not
read the other worker's document before you commit your own numbers.

## The question, from kailun

> dspark 部分关键点是验证的时候专家数量是 token 倍的，所以怎么预取和分 block 是关键，tile 的形状怎么分
> 是最合理的看看，针对一卡里，多卡里怎么分通讯最少速度最快。

So: verified drafts multiply the expert work, prefetch and block splitting decide the cost, the tile shape
decides the efficiency, and the answer must be given twice — inside one card, and across cards where the
collective is the floor. Then cross-check with the other worker.

## The constants (measured, do not re-derive unless you find them wrong)

From the release `config.json` (fetched 2026-10-26):

| field | value |
| --- | --- |
| hidden_size | 5120 |
| num_hidden_layers | 40 |
| n_routed_experts | 384 |
| num_experts_per_tok | 6 |
| n_shared_experts | 1 |
| moe_intermediate_size | 2304 |
| sliding_window / index_topk | 128 / 512 |
| expert dtype | MXFP4 (E2M1, one ue8m0 scale per 32 values of a row), stored packed |

EP over 8 cards gives 48 experts per card (`docs/reports/8card-design.md`). Measured collective cost:
alpha = 34.68 µs per 10,240 B allreduce on 8×H200 (`docs/reports/alpha-measured-8xh200.md`).

## What to produce

1. **Pairs and experts.** For a draft length k = 1…8: expert-token pairs = 6k; the number of *unique*
   experts touched; and, on one card of the 8-way EP split, how many of those pairs are local. State the
   distributions you assume for the unique count (independent uniform over 384) and show the arithmetic for
   at least k = 1, 2, 4, 8. If the harness can sample it instead of assuming, sample it.
2. **Prefetch.** Expert weights are 2 × 2304 × 5120 values per expert at 4 bits plus scales. Compute the
   bytes for the union of routed experts at each k, per card, and say what must be prefetched before the
   verify step, in what order, and what the prefetch must overlap with to be free. Name the runtime call
   that would carry it, or state that none exists and what is missing.
3. **Tile shapes.** Compare at least these grouped-GEMM tiles for the expert GEMM (M = tokens routed to an
   expert, N = 2×2304, K = 5120): 64×128, 64×256, 128×128, 128×256. For each, give: tiles per expert per k,
   lane waste at the small M that batch 1 produces, whether the shape satisfies the SM90 task constraints the
   pinned runtime enforces (find them in `runtime_header.h` / the hopper task headers and cite the line),
   and the number of tasks the persistent kernel would register. Recommend one shape with the reason and the
   number behind it.
4. **One card.** The whole verify step on a single card: bytes moved, tasks, and the estimated microseconds at
   2.7 TB/s HBM, with the shared expert and the combine included.
5. **Across cards.** Two options for the combine and the routing exchange at batch 1: (a) replicated routing,
   each card computes its 48 experts and the results are summed by the existing allreduce; (b) all-to-all of
   the tokens to their experts' owners and back. Give bytes per step for both at k = 1, 2, 4, 8, the number of
   collectives, and the per-step time at alpha = 34.68 µs. State which one wins and at which k the answer
   flips.
6. **The prefetch/block policy in one page.** How blocks are laid out so a prefetch of k drafts is one
   contiguous read per expert, and what changes if the drafts are variable length (the DSpark case): the
   block must be sized for the maximum k, or refilled — say which and why, with the waste in bytes.

## Rules

- Every number in the document must be reproducible by a command in the same document.
- Cite file:line for every claim about the runtime's constraints.
- A test, not a prayer: whatever policy you recommend, back it with a CPU test that checks the arithmetic
  against the plan (pair counts, bytes, tile counts) with the numbers your document prints.
- `export TMPDIR=/data/tmp` in every command. No rental. One commit per numbered section at most, message
  states the finding.
