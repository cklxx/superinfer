# Worker brief — IDXC: candidate MQA logits kernel (SM90/SM89) for the `candidate_index` role

Hardware for validation: this LAN box has one RTX 4070 Ti SUPER, compute capability 8.9 (SM89),
16 GB, CUDA toolkit 13.4. That is the microbench target the owner approved: 「microbench 本地局域网验证就行」.
H200 is not available, so an SM90 run is out of reach; write code that compiles for both, prove
correctness and speed on SM89, and state plainly what remains for SM90.

Environment: the shared venv has no torch. Build `.venv-gpu` in your worktree
(`uv venv .venv-gpu --python 3.12` then install the torch CUDA wheel that works on this driver) and
record the exact command. Use `.venv-gpu` only for device tests; keep `scripts/gate.sh` on the shared
venv.

## The kernel you are writing

The role today falls back to `torch_candidate_mqa_logits` on SM90. DeepGEMM's own SM90-supporting
variants are FP8 MMAs with FP32 scales; the FP4 input path is SM100-only. You are writing a Triton
kernel for the same math, targeted at SM90 first and runnable on SM89:

- inputs: Q `[tokens, heads, 128]` fp8 or bf16, a paged KV cache of latent K `[pages, page_size, 128]`,
  a page table, sequence lengths, and (for the paged variant) a per-token candidate page list;
- output: logits `[tokens, candidates]` fp32, plus the top-k indices the caller selects;
- semantics: exactly the reference's, including the causal/sink handling the caller passes in.

## Required work

1. Read the existing call sites so the signature matches what the engine passes. Do not invent a
   new interface: fill the existing one.
2. `superinfer/kernels/indexer/`: the Triton kernel, a torch fp32 reference, and one correctness test
   with a stated tolerance over at least three shape combinations (small, real-model head count, and
   a long-context page table).
3. Register it in `deepinfer/kernels.toml` as an ordered option **before** `torch_candidate_mqa_logits`,
   gated on a new capability `triton_indexer`, so SM90 selects it when the capability is declared and
   the torch path stays as the last resort.
4. `bench/indexer_<name>.py`: a microbench that prints, per shape, latency (p50/p95 over N reps after
   warmup), achieved GB/s of KV traffic, and the speedup against the torch reference on SM89. Run it
   and paste the table.
5. Report every number you measured, on which device, and the one shape where Triton loses.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/kernels
```

plus the microbench table pasted in the report.

## Report

`docs/reports/index-<name>.md`: signature filled, kernel structure in one paragraph, correctness
tolerance and observed error, the microbench table, the LOC, the SM90 caveat, and the one thing that
could make this kernel slower than DeepGEMM's on H200.
