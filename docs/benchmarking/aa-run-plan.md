# AA benchmark run plan (cheap first)

Re-planned 2026-11-12 after nine expensive attempts (~$42 across Runcrate and
Vast 4xH200) produced **no benchmark number**. Every failure was plumbing:
provider shims, an ssh port guess, `/root/.ssh` modes, a wheel file collision,
NVRTC builtins, and finally NVCC missing from the base image. All are fixed and
pushed; none needed an H200 to find.

Rules this plan obeys: [`CLAUDE.md`](../../CLAUDE.md) (cheap first; official
vLLM image). Scope: **the AA benchmark only** — no other experiment rides along.

## Goal

One AA-comparable baseline for the pinned stack on 4xH200 SXM:

| Output | Decision it informs |
| --- | --- |
| **A. Speed** — output tok/s per request (send -> last token, errors = 0) at 1K/10K/100K input, 4,000 fixed output tokens, c=1 and c=10 | Is the stack competitive with AA's published numbers for this model, and does optimisation target long context or concurrency? |
| **B. Quality** — 82-task subset at the AA sampling profile | Are A's numbers valid, i.e. does speculative decoding plus our overlay keep answers correct? B failing makes A meaningless. |
| **C. Agentic replay** (c=1, c=10, prefix caching on) | 84.7% of AA's token mix; needed before any scorecard token ratio is comparable. Deferred until A and B land. |

## Pinned versions

| Thing | Value |
| --- | --- |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash` @ `314113f8a7dadb388215396ba5fbee2c610a04d6` (510 GB) |
| vllm wheel | `0.32.1rc1.dev537+g51d2a8559` (`wheels.vllm.ai`, sha256 pinned in `superinfer/pins.yaml`) |
| torch | `2.14.0+cu130` — the stack is **CUDA 13** |
| Serving | TP4, `max_model_len` 1048576, `max_num_seqs` 16, DSpark k5, standard rejection |
| Sampling | AA profile: temperature 0.6, top_p 1, reasoning effort max |
| Image | official `vllm/vllm-openai` **CUDA 13** build (tag resolved on the cheap Vast box; Docker Hub is unreachable from the desktop) |

The image supplies only the CUDA 13 toolkit; the pinned wheel still installs
into its own venv via `superinfer/align/runtime_venv.sh`, and `node_check.sh`
verifies every pinned package against its wheel manifest. **Known conflict:**
the official image ships its own vllm/torch, so the venv must take precedence
on `PATH`/`PYTHONPATH`; if its CUDA major is not 13, the image is wrong for this
stack and the run stops at stage B.

## Pipeline, and how each step is proven cheaply

Stage A runs on the ssh `desktop` (RTX 4070 Ti SUPER 16 GB, driver 615, free).
Stage B runs on one sub-$1/h single-GPU Vast box. Stage C is the only expensive
rental.

| # | Step | Proven in stage A (desktop, free) | Proven in stage B (cheap Vast, <$1) |
| --- | --- | --- | --- |
| 1 | Host reachable over ssh, `/root/.ssh` modes sane | n/a (local ssh) | yes — the `--onstart-cmd` modes fix |
| 2 | Pinned venv installs (`runtime_venv.sh`) | yes (`RUNTIME_NO_GITHUB=1`, GitHub is blocked there) | yes, full lock |
| 3 | Integrity check `node_check.sh --overlay` | yes | yes |
| 4 | **NVRTC** JIT compiles an `sm_90a` kernel (humming) | yes | yes |
| 5 | **NVCC** JIT compiles an `sm_90a` cubin (DeepGEMM `deep_jit`) | yes | yes |
| 6 | Server starts and answers | yes, small model via `HF_ENDPOINT=https://hf-mirror.com` | yes, same small model |
| 7 | One benchmark cell end to end (`vllm bench serve` through `run_plan.py`) | yes, small model | yes, small model |
| 8 | Evidence pull, checksum, teardown, no leak | n/a | yes |
| 9 | A/B/C on the real model | no (needs 4xH200) | no |

Steps 4 and 5 are the two that killed the paid runs; both are now a
`jit_probe` step that runs **before** the 510 GB download, so a broken
toolchain costs seconds instead of 16 minutes of weights plus a model load.

## Cost cap and stop rules

- **Stage A:** $0. **Stage B:** one box, 30-min cap, under $1.
- **Stage C:** only after A and B pass on the same commit, stated in the launch
  report. 4xH200 SXM at the listed rate, `--max-min` sized so
  `rate x cap <= credit`, one stage per rental (`--stage sweep`, then
  `--stage suite`), evidence pulled before teardown, passed stages recorded in
  `~/superinfer-logs/aa-stages.tsv` so nothing is paid for twice.
- **Stop immediately** (destroy, record the host, do not retry the same way) on:
  a failed `jit_probe`, a failed integrity check, a serve failure, cap-exceeds-credit,
  or any failure whose cause is not understood. Fix it on a cheap machine first.
- **No auto-rent of an expensive host.** A watcher may only report availability.
