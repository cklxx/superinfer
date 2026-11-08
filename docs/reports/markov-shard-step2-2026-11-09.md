# Markov shard Step 2: rows 1 and 8 on 1×H200 SXM, 2026-11-09

`MARKOV-STEP2: DROP. Rows 8 full per-call cost 90.83 us > 90 us (measured shard-cublas
71.33 + exchange MODEL 19.50); rows 1 is 74.18 us. The raw shard-cublas kernel alone is
71.33 us at rows 8, under the bar, but the serving chain also pays the five cross-rank
exchanges. Step 3 is NOT-RUN. Independently, the serving sharded chain requires SM100;
4×H200 SXM is SM90, so the requested A/B there would compare fused against fused, not
the sharded chain.`

One 1×H200 SXM rental, one boot, 4.6 minutes, **$0.47008** settled. The harness is
`superinfer/kernels/draft_markov/time_markov_shard.py` at commit `83c39651d`, run at
TP 4 with rows 1, 2, 4, 6 and 8. Every number below is MEASURED from the logs in
`docs/reports/data/markov-step2-2026-11-09/`, except the exchange term, which is MODEL
from run 24 as the harness prints it.

## The decision this run settles

**Hypothesis.** At the shipped TP 4 Markov geometry, the bitwise vocabulary-sharded loop
plus the cross-rank exchange costs at most 90 µs per call at both rows 1 and rows 8, so
the sharded chain is worth carrying into serving.

**Baseline and control.** The stock fused replicated Markov loop on the same GPU, same
blocks and replays, alternating with the shard arms.

**Correctness gate.** The `shard-cublas` arm is the bitwise arm of CLAIMS record 2: H200
run 25 PASS (200 five-position loops, tokens and logits cache equal to stock; the
local-noise mutant fails rc 1), and the CPU equivalence suite is 33 passing tests. This
run times the same kernel; it makes no new correctness claim.

**Minimum measurable.** The owner's include threshold: full per-call sharded cost,
`shard-cublas + 5 × exchange`, at most **90 µs** at rows 1 and rows 8.

**Decision.** If both rows are at or under 90 µs, proceed to the serving A/B; if either
is above, drop the idea and say so. Rows 8 is above by 0.83 µs, so the idea is dropped.

## Node and build

| | |
| --- | --- |
| Offer | 59380232, `dph_total` $4.358552631578947/h with 60 GB disk (search price $4.3435/h) |
| Geography | Quebec, CA |
| Instance | 59788096, label `markov-step2`, destroyed at the end; `vastai show instances --raw` -> `[]` |
| GPU | NVIDIA H200, 143771 MiB, driver 595.112.07, max SM 1980 MHz, 700 W |
| Host | 224 CPUs, 2015 GiB RAM, 352.9 GB disk on the offer; 60 GB rented |
| Instance image | `nvidia/cuda:12.8.1-base-ubuntu24.04` (CUDA userspace and Python only) |
| Runtime | `superinfer/align/runtime_venv.sh /data/venv`, pinned wheel `vllm-0.32.1rc1.dev537+g51d2a8559`, torch 2.14.0+cu130 |
| Timer | commit `83c39651d`; `time_markov_shard.py` sha256 `319f9cf8367386e1d3d5ea3c93993eb88e731b10e6feab89229c8332408a9d4f`; `markov_shard.py` sha256 `ffedb0840d50b3d2023e43fd209b7001cb397471e0304fc2e0705f3c51d1ca6f` |

The instance image is not the pinned vLLM image; the runtime venv installs the pinned
serve wheel from `superinfer/pins.yaml`, which is the same wheel the shipped serve uses.
The timer loads no model weights and isolates the Markov loop; `--tp 4` is the shipped
serve's tensor-parallel geometry.

## Commands

```bash
# on the node, from /data/si/superinfer/kernels/draft_markov
/data/venv/bin/python -I time_markov_shard.py --rows 1 --tp 4 --blocks 20 --replays 30
/data/venv/bin/python -I time_markov_shard.py --rows 8 --tp 4 --blocks 20 --replays 30
# context only:
/data/venv/bin/python -I time_markov_shard.py --rows {2,4,6} --tp 4 --blocks 20 --replays 30
```

`--exchange-us` is the default 3.9, so the exchange is `5 × 3.9 = 19.5 µs` per call
(MODEL). Rows 1 and 8 were each run twice; rows 2, 4 and 6 once.

## Results (MEASURED, µs per 5-position loop)

| Rows | Stock | shard-cublas | shard-fused | cublas + exchange | fused + exchange | net saving, cublas | net saving, fused |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 176.53 | **54.68** | 57.54 | **74.18** | 77.04 | 102.35 | 99.49 |
| 2 | 193.82 | 57.58 | 61.69 | 77.08 | 81.19 | 116.74 | 112.63 |
| 4 | 204.78 | 62.18 | 74.06 | 81.68 | 93.56 | 123.10 | 111.22 |
| 6 | 219.70 | 66.91 | 106.85 | 86.41 | 126.35 | 133.29 | 93.35 |
| 8 | 234.06 | **71.33** | 117.26 | **90.83** | 136.76 | 143.23 | 97.30 |

"Net saving" is `stock - (arm + 19.5)`. The two rows-1 runs were 54.70 / 54.66 µs
(shard-cublas, CI half-width 0.11 / 0.09) against stock 176.37 / 176.69. The two rows-8
runs were 71.30 / 71.36 µs (CI half-width 0.15 / 0.13) against stock 233.95 / 234.17.

The full per-call sharded cost crosses the 90 µs bar between rows 6 (86.41) and rows 8
(90.83). At rows 8 the cuBLAS arm is 0.83 µs over; the fused arm is 46.76 µs over and is
not bitwise, so it is not a candidate.

## Why the decision is DROP, and what would change it

- The serving chain must exchange a `(score, index)` key on every position; without the
  exchange it cannot produce a token. The per-call serving cost is therefore the measured
  arm plus 19.5 µs, not the measured arm alone.
- The exchange is a MODEL term: 3.9 µs per position is run 24's mean one-shot all-reduce,
  with an observed range of 3.6–5.6 µs. At the low end the rows-8 total is 89.33 µs
  (under 90); at the mean and high end it is 90.83 and 99.33. The central estimate is
  over the bar, so the stated rule drops the idea. The margin is 0.83 µs; a measured
  exchange would settle it, and only the serving A/B can measure it.
- The raw `shard-cublas` measurement alone is 71.33 µs at rows 8. If the owner meant the
  threshold as the measured kernel only, rows 1 and 8 pass; that reading is recorded
  here so the number can be checked. It does not change the next action, because Step 3
  as specified cannot test the sharded chain on H200 (below).

## Step 3: NOT-RUN

Step 3 is gated on Step 2 being under 90 µs; rows 8 is not, so no 4×H200 SXM rental was
made and no serving A/B was run.

There is a second, independent blocker. The serving sharded chain is Blackwell-only:

- `vllm/v1/worker/gpu/spec_decode/dspark/sharded_markov.py:151-152` returns
  `"a GPU older than SM100"` when `torch.cuda.get_device_capability(...) < (10, 0)`.
- `make_sharded_sampler()` logs `Sharded DSpark Markov sampling is off: ...` and returns
  `None` on every rank; it does not raise.
- `vllm/v1/worker/gpu/spec_decode/dspark/flags.py` gates the environment flag only on the
  group's world size, so `SUPERINFER_DSPARK_SHARDED_MARKOV=1` cannot force the chain on
  SM90. On 4×H200 SXM (SM90), `=1` and `=0` both run the fused sampler. The A/B would be
  fused against fused: a null, not a NO-DIFFERENCE result about the sharded chain.

A valid serving A/B needs 4×B200/B300 (SM100) or a Hopper port of the serving chain; the
Triton `superinfer/kernels/draft_markov/markov_shard.py` kernel measured here is not
wired into `vllm`. The Step 3 acceptance format remains: per run, a verdict line, a file
path, and the env value; any difference below the 4.6–6% node spread is NO DIFFERENCE.

## Cost

Credit before the instance: **$6.5682276136617475**. Credit after destroy and settlement:
**$6.098147473661811** (read after the instance was gone). Dollars paid:
**$0.47008013999993636**. The instance was alive from 1794173311.56 to 1794173588,
4.61 minutes; at the quoted $4.358552631578947/h that is $0.33469, so $0.13539 is not
explained by the rate arithmetic (the API key lacks `billing_read`; the delta is the
settled charge). `vastai show instances --raw` returned `[]` after destroy.

## Artifacts

- Committed raw logs: `docs/reports/data/markov-step2-2026-11-09/rows{1-a,1-b,2,4,6,8-a,8-b}.txt`
  and `venv.txt`.
- Local copy: `/Users/flora/markov-step2/`.
- The node was destroyed; no node path remains.

## Tests and claims

- The timer run is the measurement; there is no model-accuracy claim and no served
  request.
- `pytest superinfer/kernels/draft_markov/test_shard_equivalence.py -q` -> 33 passed
  (CPU, commit `83c39651d`).
- The bitwise device check (`check_markov_shard.py`) was not re-run on this node; the
  correctness gate is CLAIMS record 2 / run 25's H200 PASS on the same kernel.

AI assistance: prepared with Claude Code; the human submitter reviews the commands, the
logs and every number above.
