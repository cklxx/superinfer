# P0: pipelined MoE kernel on one H200 — frozen before GPU

Prototype test of [PIPELINE.md](../../../../kernels/moe_gemm/PIPELINE.md) §5 and
[CLAIMS record 6](../../../../kernels/moe_gemm/CLAIMS.md) with its addenda
(A1-static, M1 layout, correctness gate ruling, P0 fixture rulings). No speed claim beyond the
readings below; no e2e claim.

## Execution contract

```bash
bash run.sh --dry-run  # CPU only: syntax, grades, SASS gate on the reference cubin
bash run.sh            # one idle GPU 0, private runtime, fresh output/work dirs
```

- `P0_PY` selects the image interpreter.
- Output defaults to `/workspace/out/p0`, work to `/workspace/p0-work`.
  `P0_OUT`, `P0_WORK`, `P0_GPU`, `P0_VLLM`, `P0_VLLM_DIST` override them.
- `default-stack.tgz` is `superinfer/align/pack_overlay.sh` of the P0 commit.
  Alignment checks the private pristine copy, then applies the overlay.
- Refused: an occupied GPU, existing directories, and node knobs (`SI_MOE_*`,
  `SI_PIPE_MUTANT`, `ALIGN_SKIP_PACKAGES`).
- No rentals, no instance actions, no machine-wide cleanup. Only process groups
  the launcher created are killed on timeout.
- One monotonic deadline from launcher entry: setup + build ≤ 420 s, the whole
  pack ≤ 900 s. Missing samples are INVALID, never a smaller denominator.
- `PULL_SHA256SUMS` is written after the final DONE line.
- The 4070 (`P0_LOCAL_PLUMBING=1`, optional `P0_ALLOW_BUSY=1`) is plumbing only:
  reduced sm_89 build, no DeepGEMM, so its verdict and R1 readings mean nothing.

## Order on the node

1. **Build evidence** (`capture_build.py`): the node-built `.so`,
   `cuobjdump -res-usage` and SASS are kept. SASS gate:
    - every `moe_pipeline` instantiation is REG 152, STACK 0, LOCAL 0;
    - no LDGSTS;
    - every inner HMMA loop is ≤ 181 instructions, with at least two such loops
      (W13, W2). An inner loop is a backward branch whose body holds HMMA and is
      ≤ 400 instructions.
    - The probe is REG 56, STACK 0, LOCAL 0.
    - CPU reference cubin: loops 144 / 154 (`resource-reference/`).
2. **Runtime resource gate, first.** `cudaFuncGetAttributes` + the occupancy API
   for all 6 timed and untimed instantiations:
    - 152 registers, LOCAL 0, static + dynamic ≤ 230,400 B, 1 CTA/SM;
    - ≥ 5,376 registers and ≥ 1 KB of shared memory left per SM;
    - probe at 56 registers.
    - A failure here stops the run before any fixture: INVALID.
3. **Fixture.** 40 layers:
    - recorded D22 routes (`routes-d22.json` of run 31);
    - seeded MXFP4 routed weights and a two-expert stand-in;
    - a clamped bf16 input per layer;
    - real-shape MXFP8 shared weights for A0;
    - one mHC `S` case per layer (`mhc_stats_ref.make_case`).
4. **Eager correctness**, the ruled gate, on layers 0, 5, 10, 15, 20, 25, 30, 39:
    - every policy (dynamic ahead 1, dynamic ahead 2, static) × 3 stamped
      replays + 1 unstamped, with scratch 0xFF and NaN out before each launch;
    - then 50 back-to-back dynamic launches.
    - All must be bitwise equal and finite.
    - Error vs the FP32 oracle: concatenated ≤ min(0.01, 1.10 × A0's), each layer
      ≤ min(0.01, A0_layer + 1e-4).
    - A failure is KILL.
    - The four mutants are graded on the 4070 (M2/M3 logs), not rebuilt here.
5. **big_fuse calibration.** One eager `S` under CUPTI records big_fuse's launch
   args. The probe runs with big_fuse's observed grid.
6. **One graph per arm**, 40 layers. Per layer:
    - the `S` fork at layer input on a side stream (prenorm GEMM + big_fuse);
    - for A0, the shared branch on a second side stream;
    - on the main stream, `router_proxy` (router stand-in, ruling (b): 6 CTAs,
      a spin read from device memory), then `route_producer`, then the MoE work;
    - the `S` join after the MoE.
    - After capture, A1-family outputs must be bitwise equal across arms and to
      the eager gate (KILL otherwise).

| Arm | MoE per layer | `S` |
| --- | --- | --- |
| A0 | `w13_ring → w13_act → w2_ring → w2_sum`, + Humming MXFP8 shared branch, + bf16 add | real |
| A1 | pipelined kernel, dynamic, claim-ahead 1, stand-in fused | real |
| A1-noS | A1 | none (R1 control) |
| A1-probe | A1 | prenorm + R1 probe instead of big_fuse |
| A1-static | static strided claims | real |
| A1-ahead2 | dynamic, claim-ahead 2 (diagnostic, not graded) | real |

7. **Router pilots.** Up to 4 pilot rounds over the five graded arms, taken
   exactly as timed samples. They tune the spin until the median
   routes-ready − fork (the layer's first kernel start) is 9.15 µs. Not graded.
8. **20 rounds**, rotated and reversed on odd rounds. Before each sample:
    - stamps zeroed, outputs NaN, 256 MB read flush, synchronize;
    - then one profiled replay.
    - The full Chrome trace and the npz stamps (every layer) are kept.
    - A1-family outputs must equal the first replay in every round (KILL).

## Readings and frozen grades (`grade.py`)

CUPTI only: X = `route_producer` end → MoE end, per layer. The MoE end is the
pipelined kernel's end in A1-family arms, and the bf16 join add's end in A0.
Stamps use globaltimer only. The two clocks are never subtracted.

- **Paired:** per round, median over layers of X(A0) − X(A1). The saving is the
  median over rounds.
- **R1 (1), probe:** share of A1-probe layers in which every probe CTA starts while
  our CTA on its SM is running.
- **R1 (2), timing:** share of A1 layers in which big_fuse's CUPTI end precedes
  the kernel's.

Grades:

- **HIT:** median X(A1) ∈ [41.0, 51.4] and A1 < A0 in 20/20 rounds.
- **MISS:** otherwise, if not KILL. Continue only on the coordinator's ruling.
- **KILL:** saving < 4.4 µs/layer; either R1 reading < 95%; any correctness or
  bitwise gate failure.
- **INVALID:** fixture ruling (b): any graded sample's median routes-ready −
  fork outside 9.15 ± 1 µs, or the prenorm starting after the MoE work in
  > 5% of a graded `S` arm's layers. Also: resource gate, SASS gate, CUPTI launch args (ours: grid 132,
  block 384, 152 regs, smem as runtime; probe ≠ big_fuse's twin), not an H200,
  no DeepGEMM (S would be a stand-in), or any missing or malformed sample or
  stamp.
- **Harness-only:** A0 X outside 70.9 ± 10% is flagged as no transfer.

Secondary, from A1 stamps:

- end skew ≤ 3 µs;
- h-wait ≤ 5% of consumer time;
- X(A1) − X(A1-noS) ≤ 2 µs;
- 132 SM ids.

M1 addendum readings: x_ready relative to the first CTA start, and the first W13
claim's x wait.

A1-static: band [41.0, 58.7]. P1 adopts static if A1-static − A1 < −1.0 in
≥ 15/20 rounds; it stays dynamic if > +1.0; otherwise tie, dynamic.

Diagnostics:

- prenorm end relative to routes-ready (serving +0.48 µs). The DeepGEMM
  prenorm fills its SMs (65,280 regs, 232,448 B), so it must launch before the
  MoE kernel takes them.
- GPU clocks, temperature and throttle reasons after the probe
  (`device-after.log`).
- A0 bitwise stability across rounds. Humming may use atomics.
- A1-ahead2 − A1.
