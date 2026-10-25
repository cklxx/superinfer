# CX-EXPTS: pre-register the experiments and price them

Implemented the eight requested registrations: M1, M2, M3, M7, S3, precision, DSpark draft caps,
and small-kernel fusion. All costs and this table are generated from the configs by
`lab/check_experiments.py --write`, which invokes `lab/estimate.py` separately for every row.
The scope and controls are recorded in [experiments.md](../experiments.md).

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

The two experiments refused from this catalogue are:

1. **M4 scale-out pure-RDMA versus low-latency EP.** The review requires a controlled two-node
   RDMA fabric and an implemented, pin-compatible alternative backend before the comparison is
   meaningful. Neither is supplied by this worktree; common decision D-1 limits this round to
   loopback. Four independent DSpark replicas do not communicate and are not a substitute for that
   fabric experiment. See [sm90-gaps M4](../reviews/sm90-gaps.md#3-decisions-that-need-h200-measurements).
2. **h128 DSM crossover by padding V4.1's h64 attention heads.** Padding changes the comparison;
   it does not establish a quality-equivalent h128 implementation or credit an h64 launch with a
   two-CTA crossover. A controlled library variant is necessary. The current M2 row is the supported
   sparse decode comparison, without the padding claim. See [ranking E1](../kernels-ranking.md#e1-attention-prefill-is-adoptable-decode-for-v41-is-not-ported).

The precision and fusion configs enumerate every arm and charge reference plus candidate timing for
each arm. Their records preserve arm-independent source-weight/input **recipe** IDs, not hashes of
actual tensor bytes. Their gates require complete matched measurements, passing numerical results on
both sides, and the configured latency effect and consistency. Native execution is explicitly refused
before CUDA probing: this task completes CPU pre-registration, not those adapter implementations.
Synthetic success cannot justify a precision, fusion or DSpark production-policy change.

The existing DSpark config had confidence scheduling disabled and priced four launches as one
eight-GPU sequential deployment, although the runner opens all endpoints up front. It now enables
the DFlash confidence schedule, treats {0,1,3,5} as caps, and prices four resident EP8 replicas.
Seven minutes of parallel loading plus sixteen minutes of serial requests reserve 32 GPUs. The
client does not launch the servers, attest their environment, or collect remote-node HBM peaks;
those are explicit device-run controls in the catalogue. The S3 row prices its ready-server benchmark
slice rather than the boot plan's complete session.

The baseline gate initially exited 1 with **5 failed, 1070 passed, 142 skipped**. All five failures
were existing toxicity-profiler source lookups: the paged indexer now assigns a dense result and
calls a shared fallback alias. Three anchors in `bench/tox/model.py` were updated to the current
scoped call sites. The targeted toxicity tests passed **19 passed, 1 skipped**, including the
unchanged exact 4,088-launch assertion. No `deepinfer/` source or public seam was changed.

Added 40 collected test cases: 19 for ablation pairing, failures and refusal; 12 for catalogue
generation, identity, costs, totals, missing/duplicate rows and runnable configs; one DSpark
confidence/capacity regression; and eight existing parametrized checks expanded by the two new
configs. The new tests also reject missing metrics, duplicate measurements and mismatched recipes.
The focused lab suite passed **152 passed, 4 skipped**. Skips here are the existing real CPU-kernel
tests because this acceptance venv has no torch. The final repository gate passed
**1115 passed, 142 skipped, 1 warning** (the existing Starlette/AnyIO deprecation).

There are no change requests. No D-n decision blocked CPU pre-registration. D-3, D-6, D-12, D-15
and D-16 remain H200-round decisions; this work does not claim to settle them. H200 correctness,
performance, model quality and adapter availability remain unverified by these CPU checks.

Clean-tree acceptance on implementation commit `406d7078dc8e` exited **0**, with no
`--allow-dirty` override:

```sh
scripts/gate.sh && .venv/bin/python lab/run.py --dry-run lab/configs/m1_gemm.yaml
```

The import check loaded 54 modules and the route check listed eight routes. Actual output tail:


```text
1115 passed, 142 skipped, 1 warning in 42.65s
RUN m1_gemm (M1) -> /home/ckl/projects/superinfer-wt/CXEXPTS/lab/runs/m1_gemm-20261025T044830Z-406d707-dry
  git 406d7078dc8e  backend fake SYNTHETIC (fake backend)  arch sm90  measurements 35/35  records 35  errors 0  6.93 min x 1 GPU
  kernels: moe=m_grouped_fp8_fp4_gemm_nt_contiguous  fallback_hits=3 (attention, candidate_index, gate)

  rule                         metric                                value    threshold     n  status
  fp8_gemm_correct             max(kernel_rms_rel_err)            0.002576      <= 0.01    35  PASS
  fp8_gemm_latency             median(latency_p50_ms)             0.008062            -    35  RECORDED

  COMPLETE
  artifacts: /home/ckl/projects/superinfer-wt/CXEXPTS/lab/runs/m1_gemm-20261025T044830Z-406d707-dry/records.jsonl  /home/ckl/projects/superinfer-wt/CXEXPTS/lab/runs/m1_gemm-20261025T044830Z-406d707-dry/summary.json
```

The complete machine check also exited **0** on the clean tree, opening and estimating all configs
and executing every documented dry run. The final repository action repeats this check after the
evidence commit; it does not regenerate or edit either table.

```sh
.venv/bin/python lab/check_experiments.py --dry-run
```

```text
CHECK M1 lab/configs/m1_gemm.yaml: 7.0 GPU-minutes; dry-run exit 0
CHECK M2 lab/configs/m2_attention.yaml: 10.0 GPU-minutes; dry-run exit 0
CHECK M3 lab/configs/m3_indexer.yaml: 5.6 GPU-minutes; dry-run exit 0
CHECK M7 lab/configs/m7_low_m.yaml: 4.1 GPU-minutes; dry-run exit 0
CHECK S3 lab/configs/s3_serve.yaml: 20.0 GPU-minutes; dry-run exit 0
CHECK M-PRECISION lab/configs/m_precision.yaml: 9.7 GPU-minutes; dry-run exit 0
CHECK M-SPEC lab/configs/m-spec.yaml: 736.0 GPU-minutes; dry-run exit 0
CHECK M-FUSION lab/configs/m_fusion.yaml: 2.2 GPU-minutes; dry-run exit 0
TOTAL 794.6 GPU-minutes
SELF-CHECK 8/8 rows agree
```

Files changed (final line counts; no production engine or dependency changes):

| File | Lines |
|---|---:|
| `bench/tox/model.py` | 699 |
| `docs/experiments.md` | 105 |
| `docs/reports/cx-expts.md` | 130 |
| `lab/ablation.py` | 73 |
| `lab/backends.py` | 497 |
| `lab/check_experiments.py` | 161 |
| `lab/config.py` | 456 |
| `lab/configs/m-spec.yaml` | 87 |
| `lab/configs/m_fusion.yaml` | 62 |
| `lab/configs/m_precision.yaml` | 64 |
| `lab/run.py` | 274 |
| `tests/server/lab/test_ablations.py` | 133 |
| `tests/server/lab/test_draft_sweep.py` | 167 |
| `tests/server/lab/test_experiments.py` | 97 |
