# Temperature and the DSpark post-forward graph (source only)

2026-11-01, si-moe. No GPU, no node. Source tree: `/data/tmp/wt-si-moe` at
`39f8d99e5`. Labels: MEASURED (with source), MODEL (with formula), SOURCE
(code read), Unknown.

## 1. Mechanism (SOURCE)

- `vllm/v1/worker/gpu/sample/states.py:67–72`: a request needs logits
  processing when `temperature != 0.0 and (temperature != 1.0 or min_p != 0.0
  or top_k != vocab_size or top_p != 1.0)`. Greedy (0) and plain temperature 1
  are exempt. Any other temperature, or any non-neutral top-p/top-k/min-p,
  sets it.
- `vllm/v1/worker/gpu/spec_decode/dspark/post_forward.py:954–957`: `run()`
  falls back with reason `logits_processing` for every step of such a request.
  `post_forward.py:529–532`: next-step preparation also refuses with
  `prepare:logits_processing`. The check runs per step, so a 0.6-temperature
  request gets stock post-forward and no draft-prep on every decode step, not
  only at capture.
- The target FULL graph and the drafter are unaffected as kernels. What is lost
  is the post-forward graph (target head, rejection, drafter, commit) and the
  next-step preparation inside it.
- MEASURED, run 25 (`/data/tmp/run25/pull/out/out/shared-probes*/server.log`):
  the post-forward graph was enabled on all ranks (`auto scope=True,
  prepare_next=True`), but no capture followed. The only warmup used
  temperature 0.6, so the capture gate failed.

## 2. Does V4.1 set a default temperature? No.

- SOURCE: `ModelConfig.generation_config` defaults to `"auto"`
  (`vllm/config/model.py:354`). That reads the checkpoint's
  `generation_config.json` and logs `Default vLLM sampling parameters have been
  overridden` when it has sampling keys (`model.py:1891–1899`). The Rust
  frontend reads the same file (`rust/src/text/src/backend/hf/model_files.rs:133,178`).
  Its fallback is `default_temperature() = 1.0`
  (`rust/src/engine-core-client/src/protocol/sampling.rs:21`). Python
  `SamplingParams.temperature` also defaults to 1.0 (`vllm/sampling_params.py:305`).
- MEASURED, runs 23 and 24 on the node (for example
  `/data/tmp/run24/pull/out/out/nxbase/real-load-generation.json`): for the
  served snapshot
  `/workspace/hf/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6`,
  `generation_config` is `{}`. `real_load.py:118–123` reads `{}` when the file
  is absent and asserts temperature/top_p == 1.0.
- MEASURED: no pulled serve log under `/data/tmp/run*/pull` contains the
  override warning.
- `/data/tmp/si-spec-gencfg/generation_config.json` contains the HF response
  `Entry not found`. It is consistent with the above, but its fetch provenance is
  unrecorded, so treat it as supporting only.
- `superinfer/spec_graph/V41.md` ("The checkpoint ships no
  `generation_config.json`") states the same.
- Conclusion: a request that omits temperature runs at 1.0 with neutral
  top-p/k. A server with no `--override-generation-config` gives no default
  that would trip the gate.
- Caveat: a serving deployment that passes `--override-generation-config
  '{"temperature":0.6}'`, or a checkpoint revision that adds a
  `generation_config.json` with temperature, would move every request onto the
  fallback path. The `default_s1` scope pins revision `314113f8`; other revisions
  are outside the default-on scope anyway.

## 3. What the agentx cc-traces load sends: no sampling params

- Client pin: `/data/tmp/si-spec-real-load/client-freeze.txt` has
  `agentx-harness==1.0.12`. The local wheel `/data/tmp/agentx-src/a.whl`
  (sha256 `3d1f06f9…`) is version 1.0.12, unpacked at `/data/tmp/agentx-src/x`.
- SOURCE: `aiperf/endpoints/openai_chat.py:48–72` builds the payload, then adds
  only `endpoint.extra` and the turn's `extra_body`.
- SOURCE: the Weka/cc-traces loaders (`aiperf/dataset/loader/weka_*.py`,
  `semianalysis_cc_traces_weka.py`) set no `extra_body` and no temperature.
  Only `exgentic.py:206–213` copies a recorded temperature, and it is not this
  dataset.
- SOURCE: the agentx scenario injects only `ignore_eos=true` into
  `endpoint.extra` (`aiperf/common/scenario/validator.py:272–293`).
- MEASURED: the node log
  `/data/tmp/run24/pull/out/out/synidx/aiperf_artifacts/logs/aiperf.log:3` shows
  exactly that injection.
- Our batches pass no `--extra-inputs` (`run25/batch.sh:71`, `b25/shared-load.sh`
  measure branch).
- Conclusion: the agentx load runs at temperature 1.0 and is eligible.
- The si-spec recorded real-load kit omits temperature too:
  `real-load-generation.json` says "server default (1.0); omitted from
  request".
- Gap: our benchmark therefore never measures the temperature-0.6 path that
  DeepSeek-style clients use.

## 4. Is a 0.6-temperature client slower? MODEL ≈ 2.4% at fixed acceptance

The post-forward graph's share of the step is **not** the cost. On fallback the
same work runs as stock post-forward; it is not removed.

- MEASURED, run 24 (`verify-headroom.md:52`, 299 matched graph periods): the
  post-forward graph is 1077.48 µs of an 8215.13 µs step, or 13.1%. That is the
  time spent in the graph, not the time saved by the graph.

The right MODEL inputs are the measured on/off deltas of the two lost pieces:

| Piece lost on fallback | Evidence | Value |
| --- | --- | --- |
| Post-forward graph alone (no prep) | MEASURED run 10, `/data/tmp/run10/pull/out/tp4/res/1-on/`, `V41.md` | 315.3 vs 315.2 tok/s p50: no e2e gain (graph saved ≈55 µs/step locally per audit, flat e2e) |
| Graph + next-step preparation | MEASURED run 17, one sequential pair, synthetic acceptance (`V41.md:18`) | 423.98 vs 413.93 tok/s p50 (+2.43%) |
| Same, step time under nsys | MEASURED run 15 s1c (`s1-prepare-next` notes) | 11225 vs 11420 µs/step (−1.7%) |

MODEL, fixed AL:

- `slowdown = 1 − 413.93/423.98 = 2.37%` of per-user tok/s.
- Range 1.7–2.4%, from the run 15 step time and the run 17 e2e pair.
- At the run 24 step, `0.017–0.024 × 8215 µs ≈ 140–200 µs/step` (MODEL).
- Applied to the best default stack, 429.85 tok/s (run 19), this is about
  419–422 tok/s (MODEL).
- Not counted:
  - The extra eager temperature work (divide k+1 logit rows) is Unknown,
    expected small.
  - Non-neutral top-p/top-k adds a sort over the 129K vocabulary per row. That
    cost is Unknown and is not in this model.

What the MODEL cannot say:

- **Acceptance changes with temperature: Unknown, sign unknown.** With
  probabilistic drafting and standard rejection, 0.6 sharpens both
  distributions and may raise AL. That could offset or exceed the 2.4%. No run
  has measured AL at 0.6.
- The run 17 delta is one pair. The run 12 repeat spread was 0.4% (MEASURED,
  run 12 notes), so 2.4% is outside noise but is n=1.
- It assumes conc 1, one request. With more than one active request, stock
  post-forward is used regardless of temperature (`num_reqs` guard).

## 5. Recommendation

- **Serving gap:** clients that send `temperature` other than 0/1, or
  non-neutral top-p/top-k/min-p, lose draft-prep on every step. MODEL cost is
  about 2.4% at fixed AL.
- **Lever:** make the post-forward graph accept per-request temperature as a
  device tensor input, so temperature-only processing stays in-graph.
  - The temperature value must be a static buffer read by the graph, not baked
    in at capture time.
  - Top-p/top-k is a separate, larger change.
  - Owner: si-spec.
  - Admission per `docs/optimization-rules.md`: the MODEL saving of 140–200
    µs/step is near the 170 µs CONTINUE bar, so measure first.
- **Measurement:** first measure, in one run, the 0.6 vs 1.0 pair on the pinned
  load with `--extra-inputs temperature:0.6`. Record tok/s p50, AL, and the
  `logits_processing` fallback counter. Without the AL term, the sign of the net
  effect is unknown.
- **Probes:** probe and NCU warmups must use temperature 1.0 (now done in
  si-spec `shared-load.sh` for v4), or the graph never captures.
