# H200 experiment pre-registration

This catalogue registers eight bounded experiments before device measurements. The executable
configs are the source of each hypothesis, family, decision rule and measurement grid. Costs are
estimates from `lab/estimate.py`, rounded **up** to 0.1 GPU-minute; they are not measured runtimes.
The two added kernel ablations have executable synthetic protocols and fail closed on real backends
until their measurement adapters exist. No GPU result or optimized W4A8 implementation is claimed.

Regenerate the table and the matching report table after a config changes:

```sh
.venv/bin/python lab/check_experiments.py --write
```

<!-- cx-expts:generated:start -->
| Experiment | Hypothesis | Model family | Config | Decision rule | Artifact | GPU-minutes |
|---|---|---|---|---|---|---:|
| M1 | The SM90 FP8 path (FP32/128 scales converted at load, deep_gemm.fp8_gemm_nt) is numerically equivalent to fp32 math on the same FP8 operands at every real dense and expert shape, M in {1,8,32,128,512}. | `deepseek_v4_1` | `lab/configs/m1_gemm.yaml` | Keep the converted FP8 dense/expert GEMMs on SM90 if kernel_rms_rel_err <= 1e-2 at every shape; a FAIL skips S3, because a wrong FP8 GEMM makes every model output wrong. The latency rule decides whether a dispatch/policy change (BF16 auto-dispatch vs deterministic DeepGEMM) is better, worse or inconclusive. | `lab/runs/m1_gemm-*/{config.yaml,records.jsonl,summary.json}` | 7.0 |
| M2 | The SM90 sparse-attention path is numerically equivalent (max_abs_err <= 1e-2) to dense fp32 attention over the same decoded FP8 KV at B in {1,32,128} and context in {8K,128K}. | `deepseek_v4_1` | `lab/configs/m2_attention.yaml` | A FAIL skips S3. The latency rule decides whether a replacement attention kernel (e.g. an SM90 FlashMLA port) is worth more SM90 fusion/DSM work: better needs >= 10% lower median chain latency on >= 80% of points. | `lab/runs/m2_attention-*/{config.yaml,records.jsonl,summary.json}` | 10.0 |
| M3 | FP8 non-MX indexer logits select the same top-k as BF16 logits: worst mean top-k overlap >= 0.95 at context in {8K,128K}, B in {1,32}. | `deepseek_v4_1` | `lab/configs/m3_indexer.yaml` | A FAIL does not skip S3 but marks its quality unproven. The latency rule decides whether a different index kernel is faster for score + top-k. | `lab/runs/m3_indexer-*/{config.yaml,records.jsonl,summary.json}` | 5.6 |
| M7 | At M in {1,2,4,8,16} the BF16 dense projections are accurate (rms_rel_err <= 2e-2) and one of the two candidates is consistently faster, which selects a split-K/cuBLASLt policy. | `deepseek_v4_1` | `lab/configs/m7_low_m.yaml` | Record only: a FAIL does not stop S3. The latency rule, compared between a baseline and a policy run, selects the adapter/policy; adding native split-K to DeepGEMM is library work. | `lab/runs/m7_low_m-*/{config.yaml,records.jsonl,summary.json}` | 4.1 |
| S3 | The real engine on 8xH200 serves the O7 fixed load with every run returning 256 tokens; its TTFT, inter-token p50/p95 and tok/s are the O0 criterion 4 baseline. | `deepseek_v4_1` | `lab/configs/s3_serve.yaml` | No threshold this session (no H200 number exists yet). Later runs compare against this baseline: better needs >= 5% on >= 80% of the paired requests. | `lab/runs/s3_serve-*/{config.yaml,records.jsonl,summary.json}` | 20.0 |
| M-PRECISION | On identical seeded DeepSeek V4.1 projection weights and inputs, W4A16 or W4A8 can reduce median latency by at least 5% versus FP8 without source RMS relative error exceeding 0.15. This is a pre-registered synthetic protocol until native precision adapters are implemented. | `deepseek_v4_1` | `lab/configs/m_precision.yaml` | Screen each candidate separately against FP8: both arms must have max source_rms_rel_err <= 0.15, paired geometric-mean latency improvement >= 5%, and >= 80% of seed/shape/batch pairs must improve. A passing synthetic arm validates the harness only; actual measurements screen adapters for later model-quality evaluation and do not select a production precision default. | `lab/runs/m_precision-*/{config.yaml,records.jsonl,summary.json}` | 9.7 |
| M-SPEC | At batch 1, 2048 in / 256 out per 8xH200 replica, DSpark with DFlash confidence-scheduled verification and some depth cap k in {1,3,5} cuts inter-token latency by >= 15% against k=0 with median acceptance >= 0.6, and every request returns exactly the k=0 tokens. | `deepseek_v4_1` | `lab/configs/m-spec.yaml` | Ship DSpark on by default, at the smallest depth cap k that passes, only if all three hold for that k: the geometric mean of paired itl_p50 ratios improves by >= 15% with >= 80% of pairs improving (rule itl_p50_vs_k0), median acceptance_rate >= 0.6 (rule acceptance), and tokens_identical == 1 on every paired request (rule tokens_identical). Otherwise default stays DEEPINFER_USE_NEXTN_DECODE=0 and the report names the failing rule. | `lab/runs/m-spec-*/{config.yaml,records.jsonl,summary.json}` | 736.0 |
| M-FUSION | Fusing residual-add/RMSNorm and SiLU/multiply at DeepSeek V4.1 decode widths reduces latency by at least 5% while keeping RMS relative error <= 0.02. This is a pre-registered small-op protocol; native integration of the bench/small implementations remains unavailable and is refused. | `deepseek_v4_1` | `lab/configs/m_fusion.yaml` | Screen fusion on only if both arms pass max rms_rel_err <= 0.02 and on improves paired geometric-mean latency by >= 5%, with >= 80% of seed/operation/width/batch pairs improving. Synthetic success checks the harness only; eventual native success screens adapters and does not establish end-to-end serving benefit or change the production fusion policy. | `lab/runs/m_fusion-*/{config.yaml,records.jsonl,summary.json}` | 2.2 |

Estimated total: **794.6 GPU-minutes** (13.24 GPU-hours).
<!-- cx-expts:generated:end -->

Every artifact directory contains the verbatim config, one JSONL record per measurement/candidate,
and a summary with provenance, estimator inputs, correctness rules and decisions. Dry-run directories
end in `-dry` (with a collision suffix when necessary), and their records have `synthetic: true`.
Recipe identifiers in a synthetic ablation identify paired input recipes, not real checkpoint bytes.

The price is computed as

```text
groups = grid points * seeds
calls = groups * timed loops per point * (warmups + repetitions)
GPU-minutes = ceil(10 * GPUs * (setup_minutes
              + groups * seconds_per_point / 60
              + calls * seconds_per_iteration / 60)) / 10
```

The precision and fusion arms are grid axes, so all arms and their reference work are charged.
The YAML cost comments state the setup, input preparation and per-call assumptions; budgets are
separate abort allocations. Increasing a grid or seed count changes the price automatically.
Downloads, adapter implementation and debugging are excluded. Single-GPU microbench estimates
exclude idle GPUs on a whole-node rental; DSpark explicitly prices all four resident replicas.

Protocol boundaries matter when comparing this catalogue with
[`sm90-gaps` section 3](reviews/sm90-gaps.md#3-decisions-that-need-h200-measurements),
the [boot plan](boot-plan.md) and the [kernel ranking](kernels-ranking.md):

- **M1** uses seeded random weights at checkpoint-derived projection shapes. Its kernel error is
  against FP32 arithmetic on the same FP8 operands; the separate BF16 error includes quantization.
  It does not extract real checkpoint tensors or certify model quality, multicast or HBM traffic.
- **M2** tests the implemented sparse decode case over identical decoded FP8 KV. The current grid
  does not cover the review's complete prefill/norm/RoPE/cache chain or query counts {2,6}.
  A future replacement must be measured on the same supported cases before its latency is compared.
- **M3** is kernel isolation, including the 8K and 128K contexts in its config. The separate
  integrated corpus/NLL experiment is not included in this price or a passing overlap result.
- **M7** measures the two existing BF16 dense-projection candidates. It does not implement a new
  split-K kernel, change page sizes or establish allocator savings.
- **S3** is the fixed-load benchmark against an already ready server. Its cost covers the benchmark
  slice, not the boot plan's complete 96 GPU-minute load/routes/memory/shutdown allocation.
  Missing or short outputs are errors; there is no absolute performance acceptance target yet.
- **M-PRECISION** registers `fp8`, `w4a16` and `w4a8` on the same source-weight recipe and activation
  recipe for each seed and shape. A device implementation must derive all representations from
  identical source tensors, retain tensor digests and quantizer details, and separate representation
  loss from arithmetic error. Different separately published quantized checkpoints are not controls.
  The numerical gate is a pre-registered screening tolerance, not a demonstrated quality allowance.
  The SM90 profile currently supports FP8/BF16 experts; the ranking's W4A16 adapter and a validated
  W4A8 backend are prerequisites for device measurement. Synthetic timing cannot select a precision.
- **M-SPEC / DSpark** uses DeepSeek-V4.1's DSpark scheme implemented by the DFlash head, with
  confidence-scheduled verification enabled. The values {0,1,3,5} are draft caps, not a promise to
  verify exactly that many tokens each step. Run four independent, identical EP8 servers, one per
  cap; all four endpoints must be ready when the runner opens them. The estimate reserves **32 GPUs**
  for seven minutes of concurrent loading and sixteen minutes of serial timed/warmup requests.
  This is not an eight-GPU sequential-restart harness or a distributed four-node model. Keep the
  checkpoint, graph settings, prompt seeds, token limits and sampling identical across replicas.
  Record actual server environments and remote memory telemetry separately: the client cannot
  attest to those environments, and its local `nvidia-smi` does not measure four remote nodes.
  Batch-one token identity across caps does not establish invariance with batch neighbours.
- **M-FUSION** registers fused/unfused small-op chains with identical inputs, not a global engine
  toggle. Its numerical and latency rules select individual adapter candidates; they do not predict
  whole-model speedup or validate SM100-only attention fusion on H200.

For M1/M2/M3/M7 and S3, a threshold-free latency rule records the first run; subsequent matched runs
can be judged with `lab/compare.py`. M1/M2 failures block an S3 device session. M3 failures leave
quality unproven; M7 failures are recorded without claiming an improved policy. For precision,
fusion and DSpark, candidates must pass every paired rule against their configured baseline.
NaN/Inf, errors, memory or time-cap violations stop a run according to the config.

Run the complete CPU preflight from a clean committed tree:

```sh
scripts/gate.sh && .venv/bin/python lab/run.py --dry-run lab/configs/m1_gemm.yaml
.venv/bin/python lab/check_experiments.py --dry-run
```

The final command opens every documented config, invokes the estimator for every row, checks the
report copy and total, then executes every dry run. It fails on stale costs, missing/duplicate rows,
missing configs or unsuccessful dry runs, and ends with `SELF-CHECK 8/8 rows agree` on success.
During editing only, `--allow-dirty` explicitly labels uncommitted dry-run provenance.
