# Worker brief — VREUSE: what we can take from vLLM, and how

Repo `~/projects/superinfer`, worktree cut from `main`. Read `docs/brief-common.md`.

## Established facts (do not re-derive by opinion)

- `grep -rn vllm deepinfer/ superinfer/` returns **0** matches. This engine is not vLLM-derived; it is
  DeepSeek's own framework. Any claim of lineage is wrong.
- Both are Apache-2.0, so code may be copied with attribution and a change note in the file header.
- We already lean on vLLM-adjacent code: the two indexer kernels were built from
  `vllm/model_executor/kernels/attention/dsa/sparse_mqa_logits.py` plus DeepGEMM's SM90 impls; GLM's
  sparse MLA uses FlashInfer's SM90 backend; Kimi's 4-bit MoE uses marlin.

## Your job — the inventory first, no code

`docs/vllm-reuse.md`, one row per candidate, in three sections:

1. **Take as-is** (drop the file in, add the attribution header): pure kernels whose inputs we already
   produce, with the exact upstream path and the commit you read.
2. **Take with an adapter** (a thin shim mapping our call sites to their signature): list the shim's
   input/output mapping, the diff in argument names, and the file in our tree that calls it.
3. **Do not take** (their assumption breaks ours): state the assumption and the property we would lose
   — e.g. batch-invariant output, deterministic sampling, our KV layout, our disagg protocol.

Cover at least these areas, and skip none without a line saying why:

- model support: config parsing, weight-name mapping, per-family layer plans, the model registry list
- tokenizer and chat templates
- attention: FlashInfer MLA backends, vLLM's DSA indexer, paged KV layouts
- MoE: marlin, cutlass fused MoE, grouped GEMM adapters
- sampling and structured output (xgrammar plumbing)
- scheduler and KV manager (expected answer: do not take; prove it)
- disagg / PD transport (expected answer: do not take; prove it)

Each row: upstream `repo:path@commit`, what it does, our equivalent today (`file:line`), verdict,
effort (LOC), and the licence header text to add.

Then **`docs/vllm-reuse-plan.md`**: the ordered adoption list, cheapest-first, each step with the
acceptance command. Do not implement any step in this round.

## Report

`docs/reports/vllm-reuse.md`: counts per verdict (take-as-is / adapter / do-not-take), the three
items with the best value-to-effort, and the one area where copying vLLM would silently break a
property we already test for.
