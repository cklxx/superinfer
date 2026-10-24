# superinfer todo

This is the ordered task list. Do tasks in this order unless a task's "after" list is already
satisfied. Owned paths and the rules every task inherits are in `docs/parallel-plan.md`. Every
acceptance command assumes the repo root and the `.venv` from round 1. `scripts/gate.sh` must
also stay green; that is implied and not repeated per task.

A task is **done** when four things hold:
- its acceptance command exits 0 on the stated hardware
- its done-definition holds
- the matching `NotImplementedError("group X")` lines are gone
- it is one or more commits on `main` that touch only the owner's paths

Decision IDs (D-n) refer to `docs/round1-report.md`, "Decisions not made". A task blocked by an
open decision does not start until the owner records the answer in that report.

## Phase 1: CPU only (laptop / CI, no GPU)

Phase 1 tasks are listed in dependency order. Tasks with no "after" can run in parallel from day 1.

### T-A1: Engine conformance suite (A)
- **After:** none.
- **Acceptance:** `.venv/bin/pytest -q tests/server/http -k conformance`
- **Done when:**
  - `tests/server/engine_contract.py` exposes `check_engine(make_engine)`, which asserts all six
    contract items of `docs/internal-api.md` §2.
  - `tests/server/http/test_conformance.py` runs it against `StubEngine`.
  - `StubEngine` passes. That requires the stub to honour items 2 (close aborts) and 6 (disagg
    only on PREFILL/DECODE).

### T-A2: Protocol conversions (A)
- **After:** none.
- **Acceptance:** `.venv/bin/pytest -q tests/server/http/test_protocol.py`
- **Done when:**
  - `native_to_engine_request`, `native_sampling_to_spec`, `api_finish_reason` and
    `delta_to_generate_chunk` are filled.
  - `api_finish_reason` is tested over every `FinishReason` member against the table in
    `docs/api.md`.

### T-A3: Native routes `/generate`, `/requests/{id}/abort`, `/cache/flush` (A)
- **After:** T-A2.
- **Acceptance:** `.venv/bin/pytest -q tests/server/http/test_native_routes.py tests/server/test_contract.py`
- **Done when:**
  - The three handlers serve the stub, both streaming (SSE `GenerateChunk`, ending `data: [DONE]`)
    and non-streaming.
  - A client disconnect mid-stream aborts the engine request, so a later `abort` on it returns 404.
  - Abort of an unknown id returns 404 `not_found_error`.
  - `tests/server/test_skeleton_routes.py` no longer lists these routes as 501.

### T-A4: Engine-seam import guard (A), done in round 1
- **After:** none.
- **Acceptance:** `.venv/bin/pytest -q tests/server/test_engine_seam.py`
- **Done when:** it is green on every commit.
  - Only `superinfer/engine/deepinfer_adapter.py` imports `deepinfer`.
  - Nothing imports `deepinfer`, `torch` or `mirage` at module level.
  - The allowlist changes only through "Changing a seam".

### T-B1: Incremental detokenizer and stop-string matcher (B)
- **After:** none.
- **Acceptance:** `.venv/bin/pytest -q tests/server/text/test_detokenizer.py`
- **Done when:**
  - Multi-byte UTF-8 split across tokens never yields U+FFFD mid-stream.
  - A stop string split across any delta boundary is never partially emitted.
  - Both properties are tested over every split point of a fixed corpus.

### T-B2: Tokenizers and the DeepSeek-V4.1 chat encoder (B)
- **After:** decision D-16 (depend on deepseek-recipe vs. port it).
- **Acceptance:** `.venv/bin/pytest -q tests/server/text/test_chat_deepseek.py`
- **Done when:**
  - `load_hf_tokenizer` is filled.
  - `DeepSeekV41ChatEncoder` matches deepseek-recipe token ids on a checked-in fixture set:
    multi-turn, tools, thinking on and off, and text that contains special-token strings, which
    must not be injected.

### T-B3: GLM-5.3 and Kimi-K3 chat encoders (B)
- **After:** T-B2 (for `load_hf_tokenizer`).
- **Acceptance:** `.venv/bin/pytest -q tests/server/text/test_chat_glm_kimi.py`
- **Done when:**
  - Both encoders match `tokenizer.apply_chat_template` from each model's HF repo, on fixtures of
    tokenizer files plus expected ids.
  - `reasoning_effort` follows decision D-9.
  - Images on Kimi-K3 produce `EncodedPrompt.images`.

### T-B4: Reasoning and tool-call parsers, three families (B)
- **After:** none.
- **Acceptance:** `.venv/bin/pytest -q tests/server/text/test_parsers.py`
- **Done when:**
  - Each parser gives identical results whether fed the whole text at once or one character at a
    time.
  - Each family's tool-call format follows the corresponding SGLang detector:
    - `function_call/deepseekv41_detector.py`
    - `glm47_moe_detector.py`
    - `kimik3_detector.py`
  - The fixtures cite the detector file they mirror.

### T-B5: `TokenizerManager` (B)
- **After:** T-B1, T-B2, T-B4.
- **Acceptance:** `.venv/bin/pytest -q tests/server/text/test_tokenizer_manager.py`
- **Done when:**
  - `prepare_chat` and `prepare_completion` raise `ValueError` for exactly the four cases in
    `docs/internal-api.md` §5.
  - Server-side `stop_token_ids` (decision D-8) end the stream with `STOP`.
  - Usage counts are correct against the stub engine.

### T-A5: OpenAI routes `/v1/chat/completions`, `/v1/completions` (A)
- **After:** T-A3, T-B5.
- **Acceptance:** `.venv/bin/pytest -q tests/server/http/test_openai_routes.py`
- **Done when:**
  - Every example in `docs/api.md` returns the documented shape against the stub, both streaming
    and non-streaming.
  - The tests use raw HTTP (`TestClient`), so they need no `openai` package.
  - `grep -rn 'NotImplementedError("group A")' superinfer/` is empty.

### T-D1: Balancing policies (D)
- **After:** none.
- **Acceptance:** `.venv/bin/pytest -q tests/server/balance`
- **Done when:**
  - All four policies are filled and deterministic for a given input.
  - `DecodeBalanceRankPolicy` sends short requests to ranks with few requests and long requests to
    ranks with short total KV, as `doc/inference_deployment_qa.md` describes. This is checked
    with table tests.

### T-D2: `chain_hashes` and `PrefixIndex` (D)
- **After:** none. Decision D-3 sets the checkpoint cadence that the RECURRENT tests assume.
- **Acceptance:** `.venv/bin/pytest -q tests/server/cache`
- **Done when:** the hit policy in the `prefix_index.py` docstring is tested for both
  `StateKind`s, including these cases:
  - tail margin 134 (DeepSeek-V4.1)
  - a miss when the checkpoint sits one block early
  - pinned blocks are never evicted
  - `clear()` returns every unpinned block

### T-F1: Loopback KV transfer (F)
- **After:** none.
- **Acceptance:** `.venv/bin/pytest -q tests/server/disagg/test_loopback.py`
- **Done when:**
  - `LoopbackTransfer` moves host-buffer blocks and a state slot from a registered layout to
    another one.
  - `poll` goes PENDING → DONE.
  - `release` frees the room.
  - `make_kv_transfer(LOOPBACK, ...)` returns it. The other kinds raise `ValueError` until T-F3.

### T-D3: Router over a unified pool (D)
- **After:** T-A3, T-D1.
- **Acceptance:** `.venv/bin/pytest -q tests/server/router`
- **Done when:**
  - `InstanceClient`, `BackendPools.validate`, `RouterEngine` (unified pool) and `_build_router`
    are filled.
  - The router tests start 2 stub instances plus 1 router as subprocesses, and pass the T-A3
    native-route tests through the router unchanged.
  - Killing one backend leaves `/health` at 200.

### T-F2: PD orchestration over stub instances (F)
- **After:** T-D3, T-F1.
- **Acceptance:** `.venv/bin/pytest -q tests/server/disagg/test_orchestrate.py`
- **Done when:**
  - `mint_room` and `run_pd` are filled.
  - With a stub PREFILL and a stub DECODE instance, the output equals a unified stub's output for
    the same request.
  - A failure on either side before the first decode delta aborts both sides and raises
    `RuntimeError`.

### T-D4: Router over PD pools (D)
- **After:** T-F2.
- **Acceptance:** `.venv/bin/pytest -q tests/server/router -k pd`
- **Done when:**
  - `RouterEngine` with prefill and decode pools serves the T-A3 tests through `run_pd`.
  - `grep -rn 'NotImplementedError("group D")' superinfer/` is empty.

### T-G1: Kernel probe and the matrix parity check (G)
- **After:** none.
- **Acceptance:** `.venv/bin/python -m superinfer.kernels.probe && .venv/bin/pytest -q tests/server/kernels`
- **Done when:**
  - With no GPU, every row prints JSON with `status: "no_device"`.
  - A test asserts that the set of `(model_family, kernel)` pairs from `probe()` equals the
    `Model` × `Probe key` columns of `docs/kernels.md`.

### T-E1: Family resolution and registry facts (E)
- **After:** decision D-4 (Kimi-K3 `architectures` string).
- **Acceptance:** `.venv/bin/pytest -q tests/server/models`
- **Done when:**
  - `resolve_family` maps checked-in `config.json` fixtures of all three families, and rejects an
    unknown architecture with a `ValueError` that lists the supported ones.
  - No `TODO(research)` is left in `registry.py` without a cited source, or else a written reason.

### T-C1: Adapter conversions (C)
- **After:** none.
- **Acceptance:** `.venv/bin/pytest -q tests/server/adapter/test_conversions.py`
- **Done when:**
  - `to_finish_reason` matches the table in `docs/internal-api.md` §4 and raises on unknown
    strings.
  - `to_sampling_params` and `to_token_delta` are tested where `deepinfer.sampling_params`
    imports. It imports torch, which the round-1 venv lacks, so those tests use
    `pytest.importorskip("torch")` and run on any machine that has torch, even CPU-only.

### T-C2: IPC transport and `DeepInferEngine` against a fake worker (C)
- **After:** T-A1, T-D1.
- **Acceptance:** `.venv/bin/pytest -q tests/server/adapter/test_engine_fake_worker.py`
- **Done when:**
  - `DeepInferEngine` passes `check_engine` with `run_engine_worker` replaced by a fake that
    speaks `engine/ipc.py` messages and emits stub deltas. ZMQ runs over `ipc://` in a temp dir.
  - It is tested with 2 fake DP ranks, so rank choice goes through `DPRankPolicy`.

## Phase 2: one H200 node (8 × SM90)

### T-G2: Probe on H200; settle the matrix (G)
- **After:** T-G1.
- **Acceptance:** `.venv/bin/python -m superinfer.kernels.probe | jq -r '"\(.model_family) \(.kernel) \(.status)"'`
- **Done when:**
  - No DeepSeek-V4.1 row is `not_built`.
  - Every `TODO(research)` cell in `docs/kernels.md` that an H200 can answer has an answer and the
    command that produced it.
  - The FlashMLA pin follows decision D-14.

### T-C3: DeepSeek-V4.1-Flash unified serving (C)
- **After:** T-C2, T-G2.
- **Acceptance:** `.venv/bin/pytest -q -m gpu tests/server/adapter/test_deepseek_unified.py`
- **Done when:**
  - `python -m superinfer.server --engine deepinfer --model <DeepSeek-V4.1-Flash> --dp 8 --ep 8`
    serves all 8 routes.
  - `check_engine` passes on `DeepInferEngine`.
  - Greedy outputs on the `examples/_prompts.py` prompts match `examples/offline_inference.py`
    token for token.

### T-C4: Prefix reuse wired into the worker (C, with D)
- **After:** T-C3, T-D2, decision D-11.
- **Acceptance:** `.venv/bin/pytest -q -m gpu tests/server/adapter/test_prefix_reuse.py`
- **Done when:**
  - A second identical long prompt reports `cached_tokens` ≥ prompt length − margin − block size.
  - Its output is identical to the first.
  - `POST /cache/flush` returns the freed block count, and a following request reports
    `cached_tokens == 0`.

### T-E2: GLM-5.3-Flash port (E)
- **After:** T-E1, T-C3, decision D-2, decision D-15 (KV dtype).
- **Acceptance:** `.venv/bin/pytest -q -m gpu tests/server/models/test_glm53.py`
- **Done when:**
  - A 2-layer truncated checkpoint (1 KDA + 1 sparse-MLA layer) matches HF logits within the
    tolerance in the test.
  - Full-model greedy smoke through `/v1/chat/completions` works on 1 node.
  - `registry.py` names `engine_architecture` for GLM-5.3.

### T-G3: Preliminary MPK engine (G)
- **After:** T-A1, decision D-13 (target model).
- **Acceptance:** `.venv/bin/pytest -q -m gpu tests/server/kernels/test_mpk.py`
- **Done when:**
  - `--engine mpk` serves `/generate` on 1 GPU for the D-13 model.
  - `check_engine` passes.
  - Per-token decode latency is recorded beside DeepInfer's for the same model and GPU.

## Phase 3: two H200 nodes

### T-C5: PD role hooks (C)
- **After:** T-C3, T-F1.
- **Acceptance:** `.venv/bin/pytest -q -m gpu tests/server/adapter/test_pd_roles.py`
- **Done when:**
  - `engine_class_for_role(PREFILL | DECODE, backend)` overrides DeepInfer's PD hooks, converting
    `Sequence` objects into `KVExport` / `KVImport`. No file under `deepinfer/` changes.
  - On one node with the loopback backend, PD output equals unified output.

### T-F3: RDMA KV transfer backend (F)
- **After:** T-F1, decision D-1 (Mooncake vs. NIXL).
- **Acceptance:** `.venv/bin/pytest -q -m gpu tests/server/disagg/test_rdma.py`
- **Done when:** the chosen backend passes the T-F1 tests with device buffers, across two nodes.

### T-F4: Two-node PD for DeepSeek-V4.1 (F, with C and D)
- **After:** T-C5, T-F3, T-D4, decision D-6.
- **Acceptance:** `.venv/bin/pytest -q -m gpu tests/server/disagg/test_pd_two_node.py`
- **Done when:**
  - A router with 1 prefill node and 1 decode node matches unified output token for token.
  - Killing the prefill instance mid-request yields `finish_reason: "error"` on the stream, not a
    hang.
  - `grep -rn 'NotImplementedError("group F")' superinfer/` and the same for group C are both
    empty.

### T-E3: Kimi-K3 port (E)
- **After:** T-E2, T-F4 (multi-node launch path), decision D-12.
- **Acceptance:** `.venv/bin/pytest -q -m gpu tests/server/models/test_kimi_k3.py`
- **Done when:**
  - The 2-layer truncated checkpoint (1 KDA + 1 gated MLA, AttnRes on) matches HF logits.
  - Full-model greedy smoke works on 16 × H200, with MXFP4 experts through the Marlin W4A16 row
    of `docs/kernels.md`.
  - `grep -rn 'NotImplementedError' superinfer/` is empty.
