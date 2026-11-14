# Kernel analysis plan for the AA decode path

What to measure, in what order, with the thresholds that decide each next
step. Written after the first successful 4xH200 AA run (2026-11-14,
`aa-session-20261114-020146`, commit `e61f855a3`) so the expensive steps have
somewhere to start from.

Everything in "Already established" below was produced on free hardware or
from that run's evidence. Everything in "Needs the host" is scripted here in
advance, because debugging on a paid 4xH200 is what the rental rules in
[`AGENTS.md`](../../AGENTS.md) section 3 exist to prevent.

## Already established, for free

| Finding | How | Source |
| --- | --- | --- |
| Decode is **18-26% of the HBM floor at c=1**, 45-60% at c=10 | SOL from measured resident bytes, measured step time and measured acceptance | run evidence + `config.json` |
| Tokens per step is **3.26-4.02**, not a guess | 11,854 inter-token gaps for 40,000 tokens in `sweep/results/*/run=0.json` | run evidence |
| Expert GEMM tiles are **`block_m=8`**, `block_n=128` (w13) / 256 (w2), Stream-K on for w13 | Humming 0.1.19 `Sm90Heuristics` with the H200 profile | `superinfer/kernels/moe_gemm/humming_config.py --fake-h200` |
| w13 at c=1 launches **0.38-0.45 of one wave** (200-240 CTAs into 528 slots) | grid model over distinct experts | same |
| w13 at c=10/10k sits on a **3.22-wave boundary, ~20% tail** | same | same |
| The five ncu metrics resolve and run | `ncu 2026.3.1.0`, desktop, bf16 GEMM: tensor 47.99%, dram 13.11%, conflicts 27,707, long-scoreboard 0.18% | desktop |
| The pinned wheel ships `sm_90`/`sm_90a` with shape-templated symbols | `cuobjdump --list-elf` / `--dump-elf-symbols` | desktop |

The two conclusions that drive everything below: **at c=1 the machine is
mostly idle by construction** (not bandwidth- or tile-limited), and **at c=10
weight traffic grows with distinct experts**, which is why batching stops
paying well before the GPU count suggests.

## The verified command

Validated end to end on the desktop (`ncu 2026.3.1.0`, sm_89, rc=0, CSV
parses, no `ERR_NVGPUCTRPERM`). Five metrics, no GUI, no full set:

```bash
ncu --metrics \
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct \
  -k regex:"<kernel>" --launch-count 1 --csv <bench command>
```

Read it as: `sm__throughput` = overall SM use; `dram__throughput` = HBM use;
`pipe_tensor_cycles_active` = share of time the Tensor Cores do work;
`data_bank_conflicts` = shared-memory conflicts; `stalled_long_scoreboard` =
warps waiting on memory, i.e. latency the pipeline fails to hide.

## Needs the host (bundle into one rental, with a GO)

Ordered so each step's result changes whether the next is worth running.

### 1. `nvbandwidth`, ~1 minute

The SOL denominator is the one input that could not be measured: the numbers
above use `0.85-0.90 x 4.8 TB/s` datasheet, and method 1 warns explicitly
against datasheet peaks. One `nvbandwidth` run collapses every SOL% in this
document to a single figure.

**Decision:** if the measured HBM is below ~4.0 TB/s, the c=10 cells move into
the 60s and the batching story changes; above it, they do not.

### 2. Kernel name harvest, ~2 minutes

`-k regex:` needs real names. Do not guess them on the clock: run one decode
step under `torch.profiler` with `activities=[CUDA]`, dump the kernel table
sorted by total time, and keep the top ~15. Those names, joined with
`tools/ci/kernel_symbol_map.py` when a csrc build exists, attribute each
kernel to its source.

**Decision:** the two or three kernels that own the 5.1 ms step are the only
ones worth profiling. Everything else is noise at AA's shapes.

### 3. The 5-metric set on those kernels, ~5 minutes

Run the command above at **AA's exact shapes**, which the SOL work pinned:
c=1 -> 3.37-4.02 token positions, 20-25 distinct experts; c=10 -> 32.6-37.0
positions, 154-171 distinct experts. Cold cache, per the
`kernel-microbenchmark` skill: rotating buffers past L2, never a flush kernel.

Expected pattern if the free analysis is right, and what each outcome means:

| Observation at c=1 | Reading | Action |
| --- | --- | --- |
| `sm__throughput` low **and** `dram__throughput` low | Confirms under-occupancy: 0.38 wave | Attack the launch/dispatch structure, not the kernel: fuse layers, persistent kernels, or raise work per launch (more drafts per step) |
| `stalled_long_scoreboard` high | Latency not hidden despite idle SMs | Prefetch/pipeline depth in the expert GEMM |
| `pipe_tensor_cycles_active` very low with `sm__throughput` moderate | CUDA cores starving the Tensor Cores (address math, dequant unpack) | Method 3: read the SASS mainloop for `IADD3`/`SHF`/`LOP3` density |
| `dram__throughput` >= 85% | The free SOL estimate is wrong and decode is already at the roofline | **Stop.** No kernel work pays |

At c=10, the question is narrower: does w13 at the 10k shape show the
predicted tail? Compare `sm__throughput` between the c=10/1k (2.94 waves) and
c=10/10k (3.22 waves) shapes. A gap of roughly the predicted size confirms the
boundary effect; no gap means Stream-K already absorbs it and the 20% is only
a model artefact.

### 4. Only if step 3 points at the pipeline: `%globaltimer` Gantt

Do not build this. `global_timer_ns()` already exists as a CuteDSL op
(`vllm/models/deepseek_v41/nvidia/ops/cute_dsl/primitives.py`) and
`superinfer/kernels/moe_gemm/CLAIMS.md` already analyses stamped per-phase
spans. Point the existing stamps at the decode step at AA's shapes rather than
writing a new harness.

**Cost of steps 1-3:** under 10 minutes of GPU time. At the $17.56/h observed
rate that is about $3, inside a short rental that also re-runs the AA cells —
but it still needs an owner GO, and it still states experiment -> decision ->
gate -> cost first.

## Free work still available, before any rental

- **Narrow the spill scan to the decode path.** `cuobjdump -res-usage -arch
  sm_90` over the pinned wheel reports 3,838 kernels in `_C` and 1,584 in
  `_moe_C`, with non-zero stack frames on 780 and 511 of them and register
  counts reaching 255 and 199. That is *not* a finding yet: it covers every
  kernel in the build, most of which AA never launches, and a non-zero stack
  frame is not by itself a spill. It becomes actionable only after step 2
  names the kernels that matter. Then method 3 applies: `-Xptxas -v` on the
  JIT kernels, `LDG.E.128` vs four `LDG.E.32` in the mainloop, `STL`/`LDL`
  presence.
- **Stub-math / stub-memory ablation (method 2)** can be prepared on the
  desktop against an sm_89-capable stand-in to get the harness right, so the
  paid run only executes it.
