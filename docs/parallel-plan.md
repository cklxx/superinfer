# superinfer parallel plan (round 2 onward)

There are seven worker groups, A to G. Each group owns a disjoint set of paths and fills the
`NotImplementedError("group X")` bodies in them. Signatures are fixed by round 1 (see
`docs/internal-api.md`). The ordered task list is `docs/todo.md`.

## Shared rules

- **A group writes only inside its owned paths.** Where a file is shared, ownership is per
  function and named explicitly below. A group may read anything.
- **Never touched by any group:** `csrc/`, `vendor/`, `examples/`, `setup.py`, `pyproject.toml`,
  `requirements*.txt`, `doc/`, `docs-brief-round1.md`, and everything under `deepinfer/`. The one
  exception is group E's new model files, and only if decision D-2 allows them.
- **No new `NotImplementedError`.** `tests/server/test_group_tags.py` fails on an untagged one,
  and the round report records the full `grep` list. A group's done-state is zero matches for its
  own tag.
- **Tests live in the group's own directory under `tests/server/`**, so `scripts/gate.sh` runs all
  of them. Tests that need a GPU are marked `@pytest.mark.gpu` (the marker already exists in
  `pyproject.toml`) and skip themselves when `torch.cuda.is_available()` is false or the device is
  not SM90. Group directories must not create a `conftest.py` that shadows `tests/server/conftest.py`
  fixtures.
- **Every acceptance command starts with `scripts/gate.sh`.** A group is not done while the gate
  is red, even if the red test belongs to another group. In that case, report it to its owner.

### Changing a seam

The seam is every signature in `docs/internal-api.md`, plus `docs/openapi.yaml`. A change to it
needs three things:

1. A one-paragraph proposal naming the signature, the reason and the affected groups.
2. Sign-off from the owner of the file and every consuming group.
3. One commit that changes the code, `docs/internal-api.md` and any affected tests together.

`tests/server/test_contract.py` and `test_engine_seam.py` must stay green throughout.

## Group overview

| Group | Scope | Stubs (round 1) | Needs GPU for acceptance |
|---|---|---|---|
| A | HTTP routes, protocol conversions, args, engine conformance suite | 9 | no |
| B | tokenizers, chat encoders, output parsers, detokenizer, tokenizer manager | 35 | no |
| C | DeepInfer adapter, worker process loop, IPC transport, PD role hooks | 16 | yes (H200) for the final check |
| D | DP-rank/instance balancing, prefix index, router engine and client | 36 | no |
| E | model registry resolution, GLM-5.3 and Kimi-K3 ports in DeepInfer's model executor | 1 (+ new model files) | yes (H200) |
| F | KV transfer backends, PD orchestration | 10 | loopback no; Mooncake/NIXL yes |
| G | kernel probe + H200 kernel matrix, MPK engine | 12 | probe no; MPK yes |

The counts come from `grep -rho 'NotImplementedError("group [A-G]")' superinfer/ | sort | uniq -c`
at the end of round 1. The total is 119 (the report lists every line).

## A: HTTP layer and protocol

- **Owned paths:**
  - `superinfer/server/app.py`, `protocol.py`, `args.py`, `__main__.py`
  - `superinfer/server/launch.py`: `Runtime`, `build_runtime` and `_build_stub` only
  - `superinfer/engine/base.py`, `types.py`, `stub.py`
  - `docs/openapi.yaml`, `docs/api.md`, `scripts/gate.sh`
  - `tests/server/*.py` (top level), `tests/server/http/`, `tests/server/engine_contract.py`
- **Public items to fill:**
  - `app.py`: `chat_completions`, `completions`, `generate`, `abort_request`, `flush_cache`
  - `protocol.py`: `native_to_engine_request`, `native_sampling_to_spec`, `api_finish_reason`,
    `delta_to_generate_chunk`
  - The engine conformance suite (T-A1), plus stub support for contract items 2 and 6.
- **Must not touch:** `managers/`, `models/`, `engine/deepinfer_adapter.py`, `engine/ipc.py`,
  `engine/mpk.py`, `balance/`, `cache/`, `router/`, `disagg/`, `kernels/`, and the `_build_deepinfer`,
  `_build_mpk` and `_build_router` bodies.
- **Acceptance (CPU):**
  ```sh
  scripts/gate.sh && .venv/bin/pytest -q tests/server/http \
    && ! grep -rn 'NotImplementedError("group A")' superinfer/
  ```
- **Depends on:** B's `TokenizerManager` for the two OpenAI routes. `/generate`, abort and flush
  depend only on the `Engine` seam, so A does them first, against `StubEngine`.

## B: text pipeline

- **Owned paths:** `superinfer/managers/**`, `superinfer/models/chat.py`, `parsers.py`,
  `tokenizer.py`, `tests/server/text/`, and test fixtures under `tests/server/text/fixtures/`
  (reference token ids and transcripts).
- **Public items to fill:**
  - `load_hf_tokenizer`
  - the three `*ChatEncoder`s, the three `*ReasoningParser`s and the three `*ToolCallParser`s
  - `IncrementalDetokenizer`, `StopStringMatcher`
  - `TokenizerManager` (`__init__`, `prepare_chat`, `prepare_completion`, `stream`)
- **Must not touch:** `server/`, `engine/`, `models/registry.py` (read the names it stores; do
  not change them), and `deepinfer/`. DeepSeek-V4.1 chat encoding must match the release's
  deepseek-recipe tokens. It is ported into `models/chat.py`, not imported, because only the
  adapter may import `deepinfer`.
- **Acceptance (CPU):**
  ```sh
  scripts/gate.sh && .venv/bin/pytest -q tests/server/text \
    && ! grep -rn 'NotImplementedError("group B")' superinfer/
  ```
  The suite must include golden tests for the following:
  - token ids for each family's chat template. DeepSeek is checked against deepseek-recipe output
    checked into fixtures; GLM-5.3 and Kimi-K3 are checked against their HF `chat_template`
    rendered by `transformers` (no GPU).
  - reasoning and tool-call splits fed one character at a time
  - UTF-8 split across tokens
  - stop strings split across deltas
- **Depends on:** nothing. B can start on day 1.

## C: DeepInfer adapter

- **Owned paths:**
  - `superinfer/engine/deepinfer_adapter.py`
  - `superinfer/engine/ipc.py` (transport helpers; the message dataclasses are seam)
  - `superinfer/server/launch.py::_build_deepinfer`
  - `tests/server/adapter/`
- **Public items to fill:**
  - `DeepInferEngine` (all `Engine` methods)
  - `load_tokenizer`, `run_engine_worker`, `engine_class_for_role`
  - `to_sampling_params`, `to_token_delta`, `to_finish_reason`
  - `_build_deepinfer`
  - Wiring `PrefixIndex` (from D) into the worker loop. The KV blocks are retained through
    DeepInfer's existing `fork_seq`/`pin_blocks` API; see decision D-11.
- **Must not touch:** `deepinfer/`, `csrc/`, `examples/`, and every other `superinfer/` path. Any
  need for a DeepInfer change becomes a written request in the round report, not an edit.
- **Acceptance:**
  - CPU:
    ```sh
    scripts/gate.sh && .venv/bin/pytest -q tests/server/adapter
    ```
    This covers the conversions and the IPC round trip with a fake worker. `deepinfer` is
    imported only in tests marked `gpu`.
  - H200 (1 node, 8 GPUs):
    ```sh
    .venv/bin/pytest -q -m gpu tests/server/adapter && ! grep -rn 'NotImplementedError("group C")' superinfer/
    ```
    This includes the conformance suite (T-A1) run against `DeepInferEngine` with
    DeepSeek-V4.1-Flash, and a greedy token-for-token match against `examples/offline_inference.py`
    on the same prompts.
- **Depends on:**
  - D's `DPRankPolicy` (it may use `RoundRobinRankPolicy` until D lands)
  - F's backend for the PD roles
  - E for families other than DeepSeek-V4.1

## D: balancing, prefix index, router

- **Owned paths:**
  - `superinfer/balance/**`, `superinfer/cache/**`, `superinfer/router/**`
  - `superinfer/server/launch.py::_build_router`
  - `tests/server/balance/`, `tests/server/cache/`, `tests/server/router/`
- **Public items to fill:**
  - the four policies
  - `chain_hashes`, `PrefixIndex`
  - `BackendPools.validate`, `RouterEngine`, `InstanceClient`
  - `_build_router`
- **Must not touch:** `server/` (apart from `_build_router`), `engine/`, `disagg/`, and
  `deepinfer/`. `PrefixIndex` owns no device memory and must not import torch.
- **Acceptance (CPU):**
  ```sh
  scripts/gate.sh && .venv/bin/pytest -q tests/server/balance tests/server/cache tests/server/router \
    && ! grep -rn 'NotImplementedError("group D")' superinfer/
  ```
  The router tests start two or three real `python -m superinfer.server --engine stub` processes
  on free ports and run the A-group route tests through a `--engine router` instance. They must
  pass unchanged.
- **Depends on:** A's `/generate`, abort and flush handlers (the client speaks them). The policies
  and the prefix index depend on nothing.

## E: model families

- **Owned paths:**
  - `superinfer/models/registry.py`
  - `tests/server/models/`
  - new files only, under `deepinfer/model_executor/models/` (`glm5*.py`, `kimi_k3*.py` and new
    sub-packages), if decision D-2 allows. If D-2 says no, the ports live in
    `superinfer/models/ports/`, are imported only by the worker process, and that directory is
    added to the deepinfer-import allowlist in `tests/server/test_engine_seam.py`. That
    allowlist change is a seam change (see "Changing a seam").
- **Public items to fill:**
  - `resolve_family`
  - `ModelSpec` facts still marked `TODO(research)` (Kimi `hf_architectures`, the GLM/Kimi
    `prefix_tail_margin`), from a primary source cited in a comment
  - `engine_architecture` for GLM-5.3 and Kimi-K3 once their ports run
- **Must not touch:** every existing file in `deepinfer/`, plus `csrc/` and `vendor/`. That includes
  `deepinfer/model_executor/models/__init__.py`; registering the class is C's adapter call, not an
  edit. Kernel choice stays in `docs/kernels.md` (G). E uses the row's listed source and falls back
  as the table says.
- **Acceptance:**
  - CPU:
    ```sh
    scripts/gate.sh && .venv/bin/pytest -q tests/server/models
    ```
    This covers `resolve_family` over checked-in `config.json` fixtures for all three families,
    plus layer-plan tests: 45 = 34 KDA + 11 MLA for GLM-5.3, and 93 = 69 KDA + 24 MLA for Kimi-K3.
  - H200:
    ```sh
    .venv/bin/pytest -q -m gpu tests/server/models
    ```
    This checks logits against the HF reference on a 2-layer truncated checkpoint, then a
    full-model greedy smoke test on GLM-5.3-Flash (1 node) and Kimi-K3 (2 nodes, decision D-12).
- **Depends on:** G's kernel rows for the KDA, sparse MLA and MXFP4 MoE paths, and C's adapter to
  run them.

## F: PD disaggregation

- **Owned paths:** `superinfer/disagg/**`, `tests/server/disagg/`.
- **Public items to fill:** `LoopbackTransfer`, `make_kv_transfer`, a Mooncake or NIXL backend
  (decision D-1), `mint_room`, `run_pd`.
- **Must not touch:** `engine/` (the PD role subclass belongs to C), `router/` (the client belongs
  to D), `server/`, and `deepinfer/`.
- **Acceptance:**
  - CPU:
    ```sh
    scripts/gate.sh && .venv/bin/pytest -q tests/server/disagg
    ```
    This covers the loopback backend with host buffers, and `run_pd` against two stub-engine
    instances whose PREFILL/DECODE roles are emulated by the stub.
  - H200 (2 nodes):
    ```sh
    .venv/bin/pytest -q -m gpu tests/server/disagg && ! grep -rn 'NotImplementedError("group F")' superinfer/
    ```
    This sends DeepSeek-V4.1 prompts through a router with 1 prefill and 1 decode instance, and
    the output must match unified serving token for token.
- **Depends on:** D's `InstanceClient`, and C's PD role subclass for the GPU check.

## G: kernels and MPK

- **Owned paths:**
  - `superinfer/kernels/**`, `superinfer/engine/mpk.py`
  - `superinfer/server/launch.py::_build_mpk`
  - `docs/kernels.md`, `tests/server/kernels/`
- **Public items to fill:**
  - `probe`, `main`
  - `MPKEngine` (all `Engine` methods), `_build_mpk`
  - every `TODO(research)` cell in `docs/kernels.md` that can be settled on an H200
- **Must not touch:** `vendor/` (submodule pins are a recorded decision, D-14), `csrc/`,
  `deepinfer/`, and every other `superinfer/` path.
- **Acceptance:**
  - CPU:
    ```sh
    scripts/gate.sh && .venv/bin/python -m superinfer.kernels.probe && .venv/bin/pytest -q tests/server/kernels
    ```
    With no GPU, every row prints `no_device`. The test checks that probe rows equal the
    `Probe key` column of `docs/kernels.md`.
  - H200:
    ```sh
    .venv/bin/python -m superinfer.kernels.probe | jq -r .status | sort | uniq -c
    ```
    No row may be `not_built` for DeepSeek-V4.1. Then:
    ```sh
    .venv/bin/pytest -q -m gpu tests/server/kernels && ! grep -rn 'NotImplementedError("group G")' superinfer/
    ```
    `MPKEngine` must pass the T-A1 conformance suite on the model chosen in decision D-13.
- **Depends on:** nothing for the probe. MPK depends on the D-13 model choice.

## Start order

Day 1, in parallel: A (native routes), B, D (policies and prefix index), F (loopback), G (probe).
Then A (OpenAI routes, after B) and D (router, after A's native routes). On H200: C (DeepSeek-V4.1
unified), then F's GPU check and E's ports, then G's MPK.
