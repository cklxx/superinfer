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

## Cheap-run evidence (stage A/B, 2026-11-12)

Both cheap stages were satisfied by **one** $0.068/h single-GPU Vast box
(GTX 1660 Ti, driver 580.95.05) inside `vllm/vllm-openai:v0.32.0`; the desktop
could not host it (PyPI at 25 KB/s there makes the pinned venv a ~17-hour
install, and Docker Hub is blocked). Spend: **$0.06**.

| Checked | Result |
| --- | --- |
| Image supplies CUDA 13 | image vllm 0.32.0, image torch cuda 13.0, `/usr/local/cuda -> cuda-13.0`, real `nvcc` present |
| Pinned venv | `RUNTIME-VENV PASS` `0.32.1rc1.dev537+g51d2a8559`, about a minute |
| Integrity | `ALIGN-NODE PASS`; flashinfer-python 0.7.2.post1, 10223 files, 0 differ; overlay 67 vLLM files, all 3679 byte-identical |
| NVRTC JIT | `JIT-PROBE: humming=PASS sm_90a` |
| NVCC JIT | `JIT-PROBE: nvcc=PASS sm_90a` from the venv's own `nvidia/cu13/bin/nvcc` |
| Serve + one cell | `serve: UP after 110s`, 8/8 requests, 16.86 output tok/s (a 0.5B model on a 6 GB card — a plumbing number, not an AA number) |

The two failures that killed the paid attempts (missing `libnvrtc-builtins.so.13.0`,
missing nvcc) are exactly what this proves fixed, so `DEFAULT_IMAGE` is now the
official image.

### The cheap gate must run the launcher's own script

The 2026-11-12 stage A above ran a **hand-written** remote script: the same
pack, but only `runtime_venv.sh`, `node_check.sh --overlay`, a JIT probe and a
hand-rolled serve plus one `vllm bench serve`. The launcher's setup block does
more -- `uv pip compile`/`install --require-hashes` for pandas, the freeze
diff, the grader venv, the cache probes -- and none of it ran cheaply.

The first 4xH200 rental then died in that block, and the cause was the new
image: `vllm/vllm-openai` sets `UV_OVERRIDE=/etc/uv-overrides.txt`, an
**unhashed** `nvidia-nccl-cu13` pin the image needs for its own DeepEP build
(`docker/Dockerfile`). uv applies an override to every resolution, so
`--require-hashes` can never be satisfied. `runtime_venv.sh` is immune only
because it unsets the image's `UV_*` first -- its comment records the same bug
biting once before. The setup block now does the same.

The earlier cheap `--stage setup` passed because it ran on the old
`nvidia/cuda` base image, which sets no override; the uv version differed
between the two runs and was a red herring. Cost of the lesson: $2.49 on
H200s, versus $0.14 for the cheap run that reproduced it exactly and $0 for
the local `UV_OVERRIDE` repro that explained it.

**Rule:** the cheap gate is `--stage setup --setup-host cheap` with the same
`--pack`, i.e. the launcher's own generated script, not a hand-written subset.
Both hash-locked installs now pass `--no-deps` (each lock is already a complete
compiled closure, so nothing is left to resolve).

## Paid bring-up: what the clock actually goes on

Measured on the 2026-11-12 4xH200 attempt (17 Gbps host), from the remote
script's own step timestamps:

| Step | Start (UTC) | Cost |
| --- | --- | --- |
| remote start | 19:04:45 | -- |
| venv + pandas + grader + vastai CLI | 19:04:45 | 1.6 min |
| `node_check` | 19:06:35 | 0.6 min |
| weights fetch + verify | 19:07:12 | **10.3 min** |
| serve (engine init) | 19:17:28 | died 3.8 min in, never measured |

Weights were 81% of bring-up. 510.3 GB across 48 safetensors is irreducible --
every shard is referenced by `model.safetensors.index.json` -- so the levers
are overlap and parallelism, not volume:

1. **Boot-time prefetch** (`--onstart-cmd`, on by default,
   `--no-weights-prefetch` to disable). Vast runs the onstart when the
   container starts, which is minutes before the launcher's ssh comes up and
   before the pack upload, venv build and `node_check`. The fetch now runs
   during all of that instead of after it.

   **A slow host is destroyed, not waited out.** The rate is measured from
   `AA_WEIGHTS_WARMUP_S` (90 s) onward and re-checked every 30 s; the moment
   the projected finish exceeds the weights budget the remote exits 7, the
   launcher destroys the instance, and the machine_id goes to
   `bad-hosts.txt`, which the offer filter and the watcher both read. A
   non-zero prefetch rc (hard download failure) does the same. There is no
   fallback download on a host already judged too slow -- at H200 rates,
   finishing a half-speed download costs more than the rental is worth.

   **The threshold, and where it comes from.** The weights budget is
   `AA_WEIGHTS_BUDGET_MIN`, default **15 min**, which for 510.3 GB means
   **567 MB/s (~4.5 Gbps) sustained**. Sizes are decimal throughout, the way
   `du -sb` counts and Hugging Face quotes the repo: an earlier version
   converted with 2**30 and so read a finished download as 475.3 of 510.3 GB,
   making the gate 7.4% stricter than its own `--help` said. Derivation, at $17.00 credit and the
   cheapest 4xH200 seen (~$20.79/h, so ~49 min of total window):

   | Item | Minutes |
   | --- | --- |
   | Total window inside credit | 49 |
   | Evidence pull + teardown margin | -3 |
   | Setup, `node_check`, JIT probes (measured) | -2.5 |
   | Engine init (never measured; budgeted) | -10 |
   | AA cells (the floor that makes a run worth renting) | -15 |
   | **Left for the weights** | **18.5** |

   15 min keeps ~3 min of slack. The measured 17 Gbps host did 510 GB in
   ~9.6 min (~886 MB/s), so a host that genuinely delivers its listed link
   passes with room; a host at the 2000 Mbps floor the offer filter accepts
   would need 34 min and is now cut after ~90 s instead of after 34 min.
   Listed bandwidth is a claim, measured bandwidth is the fact -- which is
   why the guard exists rather than a stricter listing filter.

2. **Parallel hashing** (`AA_HASH_WORKERS`, default `min(8, cpu_count)`).
   Verification was one sha256 at a time: 1.75 GB/s measured, so ~4.9 min for
   510 GB. At 8 workers the desktop reached 11.95 GB/s, i.e. CPU-bound
   hashing is ~0.7 min. `WEIGHTS-TIME:` now reports the fetch/hash split
   separately so the next run attributes its own minutes.
3. **Xet high performance** (`HF_XET_HIGH_PERFORMANCE=1`). The repo is
   Xet-backed and `hf-xet` is in the runtime lock.

The onstart string also carries the `/root/.ssh` permission fix, so a
malformed one costs the whole rental: ssh never comes up on a billing box.
`--dry-run` prints the exact string between `ONSTART-BEGIN`/`ONSTART-END`,
`scripts/test_aa_session.py` runs `bash -n` over it and asserts both halves
are present, and the string was executed for real in a local
`python:3.12-slim` container (rc=0, `/root` and `/root/.ssh` at 700, weights
under `/data/hf`) for $0.

Model load itself is still unmeasured: every paid attempt died during engine
init. It cannot be cut from here, but it is now instrumented -- the moment a
server reports ready, `scripts/serve_timing.py` reads the server's own log and
prints one line:

```text
SERVE-TIME: ready=40s weights_load=0.2s model_load=2.5s compile=8.9s \
cudagraph=3.0s kernel_warmup=0.0s engine_init=19.8s
```

(that example is a 0.5B model on the desktop, where the chain was proven; the
patterns come from the pinned build's own log). Ranks run concurrently, so
each phase reports the slowest rank rather than the sum, and a phase the
server never logged reads `n/a`, never 0. The first paid run that reaches a
ready server therefore returns a breakdown of those ~10 minutes instead of a
guess, which is what decides whether the next lever is the compile cache, the
cudagraph capture list, or the loader.

### Fail before you pay

Two checks now run in the first ~2 minutes of a rental, before `node_check`
and before the 510 GB download, because both of them used to fail only after
the expensive part was already paid for:

- `check_serve_argv.py` asks the pinned vLLM (`vllm serve --help=all`, ~8 s)
  whether it still accepts every flag `plan.json` renders. Flag names are
  version-sensitive and the server that uses the argv only starts after the
  weights. Measured on the desktop: 20 flags used, 416 known, 0 unknown --
  and a deliberately misspelled flag exits 1 naming it.
- The weights rate guard above, which ends a hopeless host in ~90 s.

## Cost cap and stop rules

- **Stage A/B:** done, $0.06 (see above).
- **Vast only.** No Runcrate; no other provider backend is to be built.
- **Stage C sizing (credit $28.31, 2026-11-12).** Cheapest rentable 4xH200 SXM
  is $20.79/h, so the hard cap is 75 min =**$25.99**, leaving $2.32. Setup
  (boot, venv, integrity, JIT probes, 510 GB of weights, TP4 load) costs
  roughly 40 min of that, so only about 30 min is measurement time. A full
  headline sweep (three input lengths x c=1,10 at 32/16 prompts) needs over an
  hour of cells, so this run measures **1K and 10K only, 10 prompts per cell**
  (`--sweep-workloads 1k,10k --sweep-num-prompts 10`): four cells, a smaller
  sample than the plan's, stated in the result. 100K is marked NOT-AA with the
  reason. 8xH200 ($68.95/h) and 8xB200 ($79.91/h) buy under 25 min of credit --
  less than the download -- and B200 is `sm_100`, which no cheap run has proven.
- **Stage C:** only after A and B pass on the same commit, stated in the launch
  report. 4xH200 SXM at the listed rate, `--max-min` sized so
  `rate x cap <= credit`, one stage per rental (`--stage sweep`, then
  `--stage suite`), evidence pulled before teardown, passed stages recorded in
  `~/superinfer-logs/aa-stages.tsv` so nothing is paid for twice.
- **Stop immediately** (destroy, record the host, do not retry the same way) on:
  a failed `jit_probe`, a failed integrity check, a serve failure, cap-exceeds-credit,
  or any failure whose cause is not understood. Fix it on a cheap machine first.
- **No auto-rent of an expensive host.** A watcher may only report availability.
