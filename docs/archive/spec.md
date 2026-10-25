# SPEC — speculative decoding, wired and measurable

Brief: `docs/brief-spec.md`. Branch `spec`, cut from `babe83d`. No `deepinfer/` file was edited (D-2).

## 1. The knob and the field, as implemented

**Request (one knob).** `"speculation": {"draft_tokens": k}`, `0 <= k <= 16`, `0` = off, omitted = the
engine's own policy. It is accepted by the native `/generate` body and, as an `x-superinfer-ext` extension,
by `/v1/chat/completions` and `/v1/completions` (`superinfer/server/protocol.py` `SpeculationParams`).
It becomes `EngineRequest.speculation = SpeculationSpec(draft_tokens=k)` (`superinfer/engine/types.py`).
Strict body: a bad value or an unknown key inside it is a 400 (D-10).

An engine that cannot honour `k` raises `ValueError` from `generate` before the first delta, so the client
gets a 400 before any SSE header, never a silently ignored flag:

| Engine | Honours | Where |
|---|---|---|
| stub | any `k` (simulated draft-and-verify) | `superinfer/engine/stub.py` |
| deepinfer | only `k == DEEPINFER_USE_NEXTN_DECODE` of the running server (default 5) | `superinfer/engine/deepinfer_adapter.py` `DeepInferEngine.generate` |
| mpk | only `k == 0` (no draft model) | `superinfer/engine/mpk.py` `MPKEngine.generate` |
| router | forwards `speculation` to the backend, which decides | `superinfer/router/client.py` |

**Response (one field).** `"speculation": {"accepted_tokens", "drafted_tokens", "acceptance_rate"}` on the
chunk carrying `finish_reason` and on the JSON response, all three routes (`SpeculationStats`). Non-terminal
chunks have no such key: they serialize with `exclude_unset`, so streamed deltas keep their shape
(`test_terminal_chunk_reports_draft_counts_and_deltas_keep_shape` compares the key set to a `k=0` run).
`acceptance_rate` is `accepted / drafted`, `null` when nothing was drafted. Counts are verifier counts: a
draft that was accepted but then cut by a stop condition still counts as accepted.

DeepInfer source of the counts: the native `RequestOutput` already carries `draft_tok` / `accept_tok` on
the last output of each step, both including the bonus token (`csrc/engine/outputs.hpp:215`, `:289`;
bound in `csrc/engine/pybind_output.cpp:32-33`). `to_token_delta` subtracts the bonus token and puts the
result in the new `TokenDelta` counters. The server sums them per request.

**Budget cut (new server behaviour).** `/generate` (`_native_chunks`) and the OpenAI pipeline
(`TokenizerManager._stream`) now cut any bundle that would take a request past `max_new_tokens` and
finish it `length`. Before this change the server trusted the engine's bundle size.

End-to-end against `--engine stub` (`python -m superinfer.server --engine stub --port 18731`):

```console
$ curl -sN localhost:18731/generate -d '{"input_ids":[7,8,9],"sampling":{"max_new_tokens":8},"stream":true,"speculation":{"draft_tokens":3}}'
data: {"request_id":"4230a91d3ca44bac9c93f7a1c140a4b6","token_ids":[7],"logprobs":null,"top_logprobs":null,"finish_reason":null,"usage":null}

data: {"request_id":"4230a91d3ca44bac9c93f7a1c140a4b6","token_ids":[8,9,7],"logprobs":null,"top_logprobs":null,"finish_reason":null,"usage":null}

data: {"request_id":"4230a91d3ca44bac9c93f7a1c140a4b6","token_ids":[8,9,7,8],"logprobs":null,"top_logprobs":null,"finish_reason":"length","usage":{"prompt_tokens":3,"completion_tokens":8,"cached_tokens":0},"speculation":{"accepted_tokens":5,"drafted_tokens":6,"acceptance_rate":0.8333333333333334}}

data: [DONE]

$ curl -sN localhost:18732/v1/chat/completions -d '{"model":"stub","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":6,"stream":true,"speculation":{"draft_tokens":5}}'
data: {...,"choices":[{"index":0,"delta":{"role":"assistant"}}]}
data: {...,"choices":[{"index":0,"delta":{"reasoning_content":"<｜b"},"finish_reason":null}]}
data: {...,"choices":[{"index":0,"delta":{"reasoning_content":"e"},"finish_reason":null}]}
data: {...,"choices":[{"index":0,"delta":{},"finish_reason":"length"}],"speculation":{"accepted_tokens":3,"drafted_tokens":5,"acceptance_rate":0.6}}
data: [DONE]

$ curl -s localhost:18731/generate -d '{"input_ids":[1],"sampling":{"max_new_tokens":2},"speculation":{"draft_tokens":17}}'
{"error":{"message":"body.speculation.draft_tokens: Input should be less than or equal to 16","type":"invalid_request_error","code":null}}
```

(The chat chunk ids are elided with `...` here. The reasoning text is the byte stub replaying the
chat-template prompt.)

## 2. Change-request entries (committed before the code)

`docs/CHANGE-REQUESTS.md`, "SPEC". Three defaulted fields, so every existing constructor call and every
pickle over the ZMQ seam still works:

- **CR-SPEC-1** `EngineRequest.speculation: SpeculationSpec | None = None`. Why the existing fields cannot
  carry it: `SamplingSpec` describes the output distribution, and draft-and-verify is lossless, so a draft
  length is an execution policy and not a sampling parameter. `DisaggSpec` is PD-only, and `arrival_time`
  is a timestamp.
- **CR-SPEC-2** `TokenDelta.drafted_tokens` / `accepted_tokens: int = 0`. Why: `token_ids` holds only the
  *emitted* ids (accepted drafts plus the bonus token, cut at a stop or the budget). A rejected draft leaves
  no trace in it, so the drafted count cannot be recovered. `prompt_tokens` / `cached_tokens` are
  first-delta prompt facts.
- **CR-SPEC-3** `UsageCounts` gains the same two counters (manager seam). `GenerationEvent.usage` is the
  only terminal channel the OpenAI routes have.

`docs/internal-api.md`, `docs/api.md` (new "Speculation" section) and `docs/openapi.yaml`
(`SpeculationParams`, `SpeculationStats`, and the new properties) are updated. The contract tests check
both new schemas against the models.

## 3. The four correctness tests

All four are in `tests/server/http/test_speculation.py`, parametrized over draft lengths (k = 0, 1, 3, 5
where it matters):

| Case | Test | What it pins |
|---|---|---|
| stop string | `test_stop_string_inside_a_speculative_bundle` | stop `"cd"` falls inside the first decode bundle `b,c,d`: text is `"ab"`, finish `stop`, same for every k, JSON and SSE |
| `stop_token_ids` | `test_stop_token_id_inside_a_speculative_bundle`, `test_server_cuts_a_bundle_at_a_stop_token_the_engine_did_not_honour` | output ends at the stop id inside a bundle; an engine that ignores the stop gets cut by the server, and its draft counts are kept |
| abort mid-stream | `test_abort_mid_stream_with_speculation` | `/requests/{id}/abort` during a speculative stream: terminal `abort` chunk with `speculation` and `usage` equal to the streamed token count; streamed tokens are a prefix of the k=0 sequence |
| exact `max_new_tokens` | `test_exact_max_new_tokens_never_overshoots` (budget 1..10 × k), `test_stub_engine_itself_drafts_within_the_budget`, `test_server_cuts_an_overshooting_bundle_to_max_new_tokens` | exactly `budget` tokens, finish `length`, identical to k=0, on `/generate` and `/v1/completions`; the stub drafts `min(k, remaining-1)` so the bonus token takes the last slot; an engine that emits one token too many, with or without a terminal flag, gets cut to `budget` |

I checked the tests catch the bugs by breaking the code on purpose. With the server cut disabled, the
overshoot test fails, and the non-terminal variant hangs on the engine's never-arriving terminal delta.
With the stub's draft clamp disabled, the engine-level test fails 18 of its 30 cases. The HTTP-level test
alone did not catch that second break, because the server cut hid it; that is why the engine-level test
exists.

DeepInfer itself already guards this off-by-one natively: `appended_tokens > pushed_tokens` stops
emitting accepted drafts past the sequence's pushed count (`csrc/engine/outputs.hpp:233`). The server cut
is a second line, not a fix for a known DeepInfer bug.

## 4. Batch invariance

**Proven on this machine (server layer):** `test_same_seed_and_prompt_are_invariant_to_a_batch_neighbour`.
The same seed and prompt with k=3, alone and then concurrently with a k=5 neighbour (step delay so they
interleave), give identical tokens, identical `speculation` and identical `usage`. This proves the server
does not mix per-request state between concurrent requests. It does not prove kernel invariance: the stub
has no numerics.

**Engine layer: not proven, GPU test written.** `tests/server/adapter/test_speculation_gpu.py` (marked
`gpu`, opt-in through `SUPERINFER_RUN_GPU=1`) runs the real adapter free-running at temperature 0 and 0.8,
alone and then next to 15 neighbours. It asserts `drafted > 0` and identical tokens. It has not run: there
is no GPU here.

The exact conditions under which tokens can differ, from source:

1. **`DEEPINFER_ENABLE_MTP_VARLEN=1` breaks it by design.** The per-request `seqlen_q` (that is, how many
   drafts get verified) is chosen from the acceptance rates of the whole batch and from measured
   forward-time curves (`csrc/engine/mtp_varlen.hpp:140`, `:150`). The draft counts depend on the
   neighbours and on timing. At temperature > 0, the sampled tokens can then depend on them too, because a
   different verify schedule consumes the random stream differently. The GPU test refuses to run with
   varlen on, and `m-spec.yaml` pins it off.
2. **SM90 attention does not receive `batch_invariant`.** `attn.py:685` / `:1021` pass
   `batch_invariant=envs.DEEPINFER_BATCH_INVARIANT`. Only the FlashMLA branch forwards it
   (`enable_batch_invariant=batch_invariant`, `attention_backend.py:264`). The SM90
   `torch_sparse_attention` branch (`attention_backend.py:215`) drops it, and `torch_sparse_decode` groups
   query rows in chunks of 16 (`attention_backend.py:92`). The einsums run batched over whatever rows share
   a chunk, and a neighbour changes which rows those are. Whether the per-row result is bitwise stable
   under that regrouping depends on the cuBLAS batched-GEMM path. It is not guaranteed and not tested.
3. **DeepInfer's own batch-invariance test does not test free-running speculation.**
   `tests/models/test_batch_invariant.py:101` re-runs the single request with `golden_token_ids` set to the
   batched output (teacher forcing). It compares logprobs along a forced path, so it cannot see a token
   divergence caused by a different draft or accept history.

So with speculation on SM90, batch invariance is unproven at the engine layer. The cheapest proof is the
GPU test above, with varlen off and batch-invariant mode on.

## 5. `lab/configs/m-spec.yaml` and its decision rule

Written in the schema of the harness branch's `lab/configs/s3_serve.yaml`. The setup is batch 1,
2048 in / 256 out, greedy, `ignore_eos`, draft lengths `{0,1,3,5}`, with 0 as the baseline. Each k is its
own server launch with `DEEPINFER_USE_NEXTN_DECODE=k`, and every request also sends
`speculation.draft_tokens=k`, so a server launched with the wrong value answers 400 instead of measuring
the wrong thing. `DEEPINFER_ENABLE_MTP_VARLEN=0` and `DEEPINFER_BATCH_INVARIANT=1` are fixed.

Decision rule: speculation ships on by default, at the smallest k that passes, only if all three hold:

- `itl_p50_vs_k0`: median `itl_p50_ms` better than k=0 by ≥ 15% (`min_effect: 0.15`, consistency 0.8)
- `acceptance`: median terminal-chunk `acceptance_rate` ≥ 0.6
- `tokens_identical`: min over paired requests = 1.0 (output ids equal to the k=0 request with the same
  prompt and seed)

Otherwise the default stays `DEEPINFER_USE_NEXTN_DECODE=0`.

**Deviation from the brief: 8 GPUs, not 1.** DeepSeek-V4.1 does not fit on one H200. The dry-run estimate
is 81.96 GB/GPU of weights *at EP8* (`docs/readiness-to-boot.md:142`), so the config says `gpus: 8`.

**Harness gaps.** I ran the harness branch's `lab.config.load` on the file. It rejects
`sweep.draft_lengths` as an unknown key; with that key, `launch` and `request` removed, the file loads with
its three rules. The harness needs:

- a `draft_lengths` axis;
- one server launch per value (`launch.per_draft_env`);
- the per-request `speculation` body (`request`);
- two new serve metrics: `acceptance_rate`, read from the terminal chunk, and `tokens_identical`, compared
  against the k=0 pair.

`lab/` itself is not on this branch.

## 6. Honest status of speculation on SM90

**The knob works, and nothing is silently ignored.** Speculation can be requested and reported end to end.
DeepInfer gets an honest 400 for any draft length other than the running server's.

**No missing kernel found, but not proven on SM90.** Item 5 of the brief asks for a negative result if
speculation needs a kernel that does not exist. I found no such kernel in source:

- The draft model (`DFlash`, built when `load_nextn` is set, `deepinfer/model_executor/models/deepseek.py:276`,
  `:300`) runs `DFlashDecoderLayer`s through the same attention, MoE and index roles as the main model.
- Draft rows are just extra query rows: `seqlen_q = 1 + drafts`, and compression is sized
  `max_seqlen_q = nextn + 1` (`deepinfer/model_executor/models/v4_modules/compress.py:117`).
- The SM90 portable attention handles any number of query rows, because each row carries its own indices
  (`attention_backend.py:79-109`).

So speculation on SM90 is exactly as ready as the SM90 main-model path. That path is NO-GO until kernel
gate rows K1–K6 close (`docs/boot-gate-kernel.md:11-16`).

Two speculation-specific risks:

- **The confidence head is not probed.** It is a TileLang JIT kernel
  (`deepinfer/model_executor/models/mtp/dflash.py:15`, `:73`). It has no role or probe row in
  `deepinfer/kernels.toml` (grep for `confidence`/`dflash` finds nothing), so K7's probe will not say
  whether it builds on SM90. It should get a probe row, or a K3 numerics test, before M-SPEC runs.
- **The draft length is process-wide.** `DEEPINFER_USE_NEXTN_DECODE` (`deepinfer/environ.py:129`) sizes
  the sampler (`deepinfer/model_executor/layers/sampler.py:105`), with "dynamic selection" left as a TODO
  in the source. It also sizes the KV and decoding-token budgets. A per-request draft length smaller than
  the server's is therefore not possible without a `deepinfer/` change, which is why the adapter rejects
  it instead of approximating it.

## 7. Files, tests, acceptance

Tests in `tests/server`: before **834 passed, 90 skipped**; after **931 passed, 92 skipped**. The 97 new
passing tests are 92 in `tests/server/http/test_speculation.py`, 3 adapter tests and 2 contract rows. The
2 new skipped tests are the GPU batch-invariance cases.

Files changed (lines touched, from `git diff --stat babe83d`; 249 insertions / 37 deletions under `superinfer/` and `docs/`):

- `superinfer/engine/types.py` (+10)
- `superinfer/engine/stub.py` (43 lines touched)
- `superinfer/engine/deepinfer_adapter.py` (+15)
- `superinfer/engine/mpk.py` (+2)
- `superinfer/router/client.py` (+5)
- `superinfer/server/protocol.py` (35)
- `superinfer/server/app.py` (43)
- `superinfer/managers/tokenizer_manager.py` (30)
- `docs/openapi.yaml` (41)
- `docs/api.md` (32)
- `docs/internal-api.md` (13)
- `docs/CHANGE-REQUESTS.md` (17)
- `lab/configs/m-spec.yaml` (new, 80)
- `tests/server/http/test_speculation.py` (new, 275)
- `tests/server/adapter/test_speculation_gpu.py` (new, 54)
- small edits to `tests/server/adapter/test_conversions.py`, `test_engine_fake_worker.py`,
  `tests/server/test_contract.py`, `tests/server/http/test_protocol.py`, and
  `tests/server/text/test_tokenizer_manager.py`

One existing test needed `max_tokens=len(text)`: its script engine emitted 46 tokens against the default
budget of 16, which the new budget cut now truncates.

Acceptance:

```console
$ scripts/gate.sh; echo $?
== import check
imported 50 modules
== route table
... 8 routes
== pytest
931 passed, 92 skipped, 1 warning in 35.08s
0
$ .venv/bin/pytest -q tests/server/http tests/server/text; echo $?
303 passed, 1 warning in 10.91s
0
```

Waiting on: an H200 for the GPU batch-invariance test and for M-SPEC itself; the harness branch for the
extensions listed in §5; kernel gate K1–K6 (`docs/boot-gate-kernel.md`) for any SM90 model run.
