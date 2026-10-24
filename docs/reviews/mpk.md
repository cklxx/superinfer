# MPK implementation audit

Audit date: 2026-10-24. Baseline: `2cd5b51`; audited checkout: `b8be4a1f632056e9cc4cf79046ed221e69e9116b`, branch `audit-mpk`. `git diff --name-only 2cd5b51..HEAD` contained only `docs/brief-audit-mpk.md`, `docs/brief-audit-pdlog.md`, and `docs/reviews/.keep`: the implementation is the requested baseline. Only this report is added by the audit.

**Verdict: six of the seven Engine methods contain real host-side logic; four of those methods need a real device backend to perform their promised inference lifecycle. There are zero Mirage inference calls, zero production providers of the five-operation device backend, and zero working production MPK startup paths.** The eighth Engine member is the implemented `info` property; `flush_cache` is the one constant no-op. This is a tested server adapter boundary, not an implemented Mirage engine. Sources: `superinfer/engine/base.py:19–54`, `superinfer/engine/mpk.py:39–61`, `superinfer/engine/mpk.py:91–250`.

## 1. What executes today

Count methods separately from properties: the protocol has **7 methods + 1 property**. “Real” below means actual Python control/state logic, not GPU computation. The four delegating methods also contain substantial host logic; the categories overlap (`superinfer/engine/base.py:19–54`).

| Engine member | Implemented host behavior | Device dependence and limitation | Evidence |
|---|---|---|---|
| `info` (property) | Returns immutable model/engine facts, available before startup. | No device call. `block_size=1` is declared metadata, not a real allocator. | `superinfer/engine/mpk.py:76–93` |
| `start` | Serializes lifecycle; READY is idempotent; refuses restart after failure/stop; marks FAILED on startup exceptions and shuts down a partially created backend. | Calls `_create_backend(config)`, then `backend.start()`. Default factory always raises, so normal startup never reaches READY. | `superinfer/engine/mpk.py:95–112` |
| `shutdown` | Marks DRAINING, aborts active states, gathers cleanup, shuts down the backend, records stopped state; idempotent. | Calls `backend.release()` through `_release`, then `backend.shutdown()`. Actual GPU termination/freeing is absent. | `superinfer/engine/mpk.py:114–155` |
| `generate` | Validates requests/readiness/IDs; clips context budget; enforces admission capacity; emits ordered token deltas and terminal reasons; handles EOS/explicit stops, first-delta usage, exceptions, iterator cleanup. | Sends the complete request to `backend.submit()`, gets each token from `backend.step()`, then calls release. No weights, prefill, attention, MoE, logits, sampling math, or GPU scheduling occur here. Sampling/logprob values must come from the backend. | `superinfer/engine/mpk.py:157–230` |
| `abort` | Returns false for unknown/already aborted IDs; marks a live request aborted and awaits shared cleanup. | Cancels the pending Python task and calls `backend.release()`. Real kernel cancellation/resource release must be supplied below this seam. | `superinfer/engine/mpk.py:132–155`, `superinfer/engine/mpk.py:232–238` |
| `flush_cache` | **Constant no-op:** returns `0`. | There is no prefix retention or cache-flush method in the backend protocol; zero is consistent with that limited boundary. | `superinfer/engine/mpk.py:39–51`, `superinfer/engine/mpk.py:240–241` |
| `health` | Returns the cached STARTING/READY/FAILED/DRAINING state. | No device query or independent kernel watchdog. | `superinfer/engine/mpk.py:85`, `superinfer/engine/mpk.py:104–118`, `superinfer/engine/mpk.py:223–244` |
| `load` | Counts active, non-aborted Python request states. | Waiting requests and both KV block counters are always `0`; this is not measured memory utilization. | `superinfer/engine/mpk.py:246–250` |

Thus **6/7 methods have host logic, 1/7 is a constant no-op, 4/7 delegate device work, 0/7 execute Mirage**. Including `info`, **7/8 protocol members have host logic**. `_call` and `_release` are two private orchestration helpers, not extra Engine methods; they implement task cancellation, shared cleanup, and shielding (`superinfer/engine/mpk.py:132–155`).

### Factory: every path

`_create_backend` has **zero conditionals and one outcome**: it ignores its configuration and raises `RuntimeError("MPK device backend is not configured: a verified Mirage MPK model adapter ...")`. There is no branch for installed Mirage, CUDA availability, SM90, model family, disk cache, replay, or a fallback engine. Installing Mirage alone would not change this (`superinfer/engine/mpk.py:54–61`).

The only alternate behavior found is the **test monkeypatch**, which replaces the factory with `lambda config: backend`; it is not a production branch (`tests/server/kernels/test_mpk.py:87–95`). The private protocol declares five async operations—`start`, `shutdown`, `submit`, `step`, `release`—but the repository's concrete provider is `FakeDevice` in that test (`superinfer/engine/mpk.py:39–51`, `tests/server/kernels/test_mpk.py:21–69`).

`_build_mpk` does implement configuration/tokenizer wiring. It checks model presence, UNIFIED/no KV transfer, a single device/node, family resolution, and a context limit; it constructs an engine with **batch limit 1**, then loads the tokenizer. It neither starts the engine nor loads model weights. The family string therefore indicates server metadata, not Mirage support. `device` and `kernel_cache_dir` exist in the engine config but are not consumed by a working backend (`superinfer/server/launch.py:109–146`, `superinfer/engine/mpk.py:20–28`, `superinfer/engine/mpk.py:54–61`).

## 2. Repository and environment search census

Counts below are **case-insensitive substring occurrences / matching lines / matching files**, not word counts. They were captured before creating this report. The search covered all versioned content, then all worktree text with hidden/ignored files included, and the main checkout's external venv. Git administration was excluded; ordinary `rg` binary detection was retained, and directory symlinks were not followed. Shared objects/bytecode were not disassembled. There is no `.venv` in this worktree; the actual environment used was `/home/ckl/projects/superinfer/.venv` (its `pyvenv.cfg:1–6` identifies Python 3.12).

| Search scope | `mirage` | `mpk` | `persistent` | `mega_kernel` |
|---|---:|---:|---:|---:|
| Baseline `2cd5b51`, all versioned text | 36 / 30 / 17 | 148 / 122 / 26 | 94 / 81 / 44 | 0 / 0 / 0 |
| Audited checkout, all versioned text | 45 / 36 / 18 | 158 / 131 / 27 | 96 / 83 / 45 | 1 / 1 / 1 |
| Whole worktree text, excluding only `.git`, `.venv`, and `logs/**` | 45 / 36 / 18 | 158 / 131 / 27 | 96 / 83 / 45 | 1 / 1 / 1 |
| Ignored `logs/MPK.log`, separately frozen snapshot | 1,674 / 967 / 1 | 2,018 / 1,264 / 1 | 432 / 394 / 1 | 22 / 22 / 1 |
| Whole worktree including that log snapshot | 1,719 / 1,003 / 19 | 2,176 / 1,395 / 28 | 528 / 477 / 46 | 23 / 23 / 2 |
| `/home/ckl/projects/superinfer/.venv`, all text | **0 / 0 / 0** | 86 / 75 / 13 | 445 / 425 / 245 | **0 / 0 / 0** |

The ignored log is this audit session's growing transcript, not additional implementation. Its bytes were copied once to `/tmp/superinfer-mpk-audit-agent-log.snapshot`; later live-log counts will differ. The sole versioned `mega_kernel` match is the search term in `docs/brief-audit-mpk.md:18`. The baseline/check-out difference is the added audit brief, not new backend code. Evidence for the counts is the following reproducible census; rerun against the pre-report commit to avoid counting this report itself:

```python
# Run with Python from the audited checkout before adding the report.
import json, re, subprocess
terms = ("mirage", "mpk", "persistent", "mega_kernel")
tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")[:-1]
for term in terms:
    out = subprocess.run(
        ["git", "grep", "-I", "-i", "-n", term, "2cd5b51", "--", "."],
        capture_output=True, text=True, check=False,
    )
    assert out.returncode in (0, 1), out.stderr
    rows = [s.split(":", 3) for s in out.stdout.splitlines()]
    print("baseline", term,
          sum(len(re.findall(term, r[3], re.I)) for r in rows),
          len(rows), len({r[1] for r in rows}))
    for scope, paths, extra in (
        ("tracked", tracked, []),
        ("whole without logs", ["."], ["-g", "!logs/**"]),
        ("log snapshot", ["/tmp/superinfer-mpk-audit-agent-log.snapshot"], []),
        ("venv", ["/home/ckl/projects/superinfer/.venv"], []),
    ):
        out = subprocess.run(
            ["rg", "--json", "-i", "--hidden", "--no-ignore",
             "-g", "!.git", "-g", "!.venv", *extra, term, *paths],
            capture_output=True, text=True, check=False,
        )
        assert out.returncode in (0, 1), out.stderr
        hits = [x["data"] for s in out.stdout.splitlines()
                if (x := json.loads(s))["type"] == "match"]
        print(scope, term, sum(len(h["submatches"]) for h in hits),
              len(hits), len({h["path"]["text"] for h in hits}))
```

**Does anything call Mirage?** No inference call was found. An AST scan of **all 362 tracked Python files**, with **0 parse failures**, found **0 `import mirage` / `from mirage...` statements**. Searching `deepinfer/`, `csrc/`, `examples/`, and `scripts/` for `mirage|mpk|mega_kernel` returned **0 matches** in each directory. The complete MPK execution body is the host wrapper and unconditional failing factory described above (`superinfer/engine/mpk.py:54–250`).

There is **one diagnostic import site** that can attempt Mirage: the probe's row stores module name `"mirage"`, symbol `""`, and architecture allowlist `()`, and the probe dynamically imports that module when a CUDA device is detected. It never calls an MPK API. With Mirage installed on SM90 it would currently report `unsupported_arch` with “architecture support unverified,” not demonstrate lack of upstream Hopper support (`superinfer/kernels/probe.py:100`, `superinfer/kernels/probe.py:114–139`).

Substring noise matters: venv `mpk` hits include `CmpKey` / `_cmpkey` in `packaging/version.py:73–77,574–576`; `persistent` includes PyTorch buffer persistence arguments in `transformers/models/llama/modeling_llama.py:90`. Repository matches also include tokenizer vocabulary files. Ascend's unrelated `T.Persistent` loops are real code but not Mirage calls (`deepinfer/model_executor/layers/tilelang_ops/asc/gather.py:52`). Neither the server requirements nor the six submodule declarations include Mirage (`requirements-server.txt:1–18`, `.gitmodules:1–18`).

Live venv checks using `importlib.util.find_spec` returned **`None` for both `mirage` and `torch`**; `importlib.metadata.distributions()` found **0 distributions with “mirage” in their name**. These are audit-time observations, not assumptions about another deployment. The actual probe reproduced the missing-torch detail in section 3.

## 3. What CPU acceptance proves

The original group-G acceptance explicitly authorized a deterministic fake backend, not GPU inference (`docs/brief-group-G.md:9–13`). All three files under `tests/server/kernels/` were read and executed: **24 MPK cases + 13 launch cases + 12 probe cases = 49** (parameterizations included). `FakeDevice` replays input IDs modulo prompt length, substitutes `(17,)` for empty input, and returns fabricated `-0.25` logprobs; it tracks dictionary entries, not GPU allocations (`tests/server/kernels/test_mpk.py:21–69`).

| What is pinned down | Assertions / evidence | Limit of the proof |
|---|---|---|
| Lifecycle and cleanup ordering | STARTING→READY, concurrent starts once; shutdown once after release; DRAINING after shutdown; no restart; partial-start cleanup; step exceptions mark FAILED. `tests/server/kernels/test_mpk.py:98–147,198–214,285–322` | Ordering of async Python callbacks and fake dictionary cleanup, not CUDA stream completion, kernel survival, or freed HBM. |
| Stream protocol and usage | Exactly one final terminal delta; no output after early close; prompt count only on first delta; terminal IDs can be reused before the old iterator closes. `tests/server/kernels/test_mpk.py:80–84,106–139,269–282` | No real token/logit correctness, device-to-host visibility, or throughput claim. |
| Interrupts and races | Abort/shutdown/cancel during either submit or step: six combinations, bounded waits, release exactly once; abort during terminal release wins over LENGTH. `tests/server/kernels/test_mpk.py:217–248,342–367` | Fake waits are cancellable `asyncio.Event` waits. Cancelling a Python task does not establish interruption of a persistent GPU kernel. |
| Admission and isolation | Duplicate IDs rejected; batch-2 requests isolated; overflow produces OUT_OF_RESOURCES; context clipping, empty prompt, zero budget. `tests/server/kernels/test_mpk.py:127–139,185–195,251–266` | Admission counting is not batched device execution, allocator exhaustion, or cache sizing. |
| Stops and sampling forwarding | EOS/ignore-EOS/explicit stop behavior; request object identity forwarded; replayed token order and logprob shape. `tests/server/kernels/test_mpk.py:154–195` | No temperature/top-p/top-k/seed sampling computation or meaningful probability accuracy. |
| Unsupported requests and default failure | Disagg, images, structured output, negative budget rejected; no fake allocation; factory failure marks FAILED. `tests/server/kernels/test_mpk.py:140–142,299–307,325–339` | Does not establish any real architecture support. Missing-logprob error branches exist in code but have no dedicated case here (`superinfer/engine/mpk.py:196–199`). |
| CLI construction | Explicit family/context, local config/nested context and overrides; invalid model/role/parallel/context arguments fail before mocked tokenizer load. `tests/server/kernels/test_launch.py:12–72` | Tokenizer loading is patched; construction never starts a GPU engine or loads weights. |
| Probe bookkeeping | 56-row matrix parity; no-device behavior; mocked capability/import/symbol errors; JSON output. `tests/server/kernels/test_probe.py:16–103` | Import/allowlist checks only. No kernel launch, numerical comparison, or latency measurement. |

“Error codes” here are **Engine finish-reason strings and Python exceptions**, not CUDA or HTTP status codes: tests cover `length`, `stop`, `abort`, `prompt_too_long`, `out_of_resources`, `ValueError`, `RuntimeError`, and propagated `CancelledError` (`superinfer/engine/types.py:23–36`, test rows above). No kernel-area test pins an HTTP error mapping.

Executed checks, all read-only with respect to source (bytecode and pytest cache disabled):

```bash
PYTHONDONTWRITEBYTECODE=1 /home/ckl/projects/superinfer/.venv/bin/python \
  -m pytest -q -p no:cacheprovider tests/server/kernels/
# 49 passed, 1 warning in 0.14s

PYTHONDONTWRITEBYTECODE=1 PYTHON=/home/ckl/projects/superinfer/.venv/bin/python \
  PYTEST_ADDOPTS='-p no:cacheprovider' bash scripts/gate.sh
# imported 40 modules; 8 routes; 562 passed, 3 skipped, 1 warning in 21.67s

PYTHONDONTWRITEBYTECODE=1 /home/ckl/projects/superinfer/.venv/bin/python \
  -m superinfer.kernels.probe
# 56 JSON rows, all no_device.
# MPK detail: CUDA device unavailable: ModuleNotFoundError: No module named 'torch'
```

The gate's actual scope is imports, routes, and `tests/server` (`scripts/gate.sh:7–29`); the warning was Starlette's deprecated AnyIO `BlockingPortal` alias (`/home/ckl/projects/superinfer/.venv/lib/python3.12/site-packages/starlette/testclient.py:45`). `nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader` reported **RTX 4070 Ti SUPER, 8.9**. This host is not H200; no upstream CUDA build, model run, or H200 benchmark was attempted. `no_device` here reflects this Python environment, not physical absence of every GPU (`superinfer/kernels/probe.py:104–111`).

## 4. What the real upstream API provides

Upstream was actually cloned, rather than inferred from superinfer's design notes:

```bash
git clone --depth 1 --single-branch --branch mpk \
  https://github.com/mirage-project/mirage.git \
  /tmp/superinfer-mpk-mirage-audit-20261024
git -C /tmp/superinfer-mpk-mirage-audit-20261024 rev-parse HEAD
# 63af900000d8928a885f7af7889a3448621e18a9
```

All upstream URLs below are pinned to that commit. **There is now a concrete upstream API to integrate, but it is not the five async methods superinfer declares.** The exports are `MPK`, `MPKMetadata`, `PersistentKernel`, and `OnlinePinnedRuntime` ([exports][m-exports]); the existing upstream `ModelRunner` demonstrates construction and buffer allocation ([runner][m-runner]).

| Superinfer responsibility | Concrete upstream entry points and paths | Required adaptation |
|---|---|---|
| Backend `start`: build/load model | `mirage.mpk.MPKMetadata`, `MPK(meta)` in `python/mirage/mpk/mpk.py:15–88,132–151`; `MirageModelConfig` in `python/mirage/mpk/models/graph_builder.py:7–25`; `MPK.build()` at `mpk.py:471–480`. Higher-level option: `RunnerConfig` / `ModelRunner` in `python/mirage/engine/model_runner.py:19–113`. [Metadata][m-meta], [build][m-build], [runner][m-runner], [model config][m-model-config]. | Choose registered builder; allocate CUDA/pinned token, step, page-table and KV tensors; load/convert checkpoint. `MPK.build()` resolves a builder by name, not a generic HF architecture. |
| Compile and launch | `MPK.generate_task_graph()`, `.compile(output_dir=...)`, `.__call__()` in `python/mirage/mpk/mpk.py:482–504`; `PersistentKernel.compile()` at `persistent_kernel.py:3211–3245`; `.load_mpk_kernel()` at `3460`; `.__call__()` at `3578–3596`. [Build/launch][m-build], [compile][m-compile], [cached load][m-load], [launch/wait/finalize][m-finalize]. | Pin runtime/build dependencies, handle compilation failure, version artifacts against model/architecture. The compile method already generates a task graph; a separate `generate_task_graph()` call is optional. `load_mpk_kernel` is an existing cache-load entry, not a current superinfer feature. |
| Backend `submit` | `OnlinePinnedRuntime(mpk)`, `.reset()`, `.start()`, `.submit(rid, token_ids, initial_step=0)` in `python/mirage/mpk/online_pinned_runtime.py:39–127,334–367`. [Submission][m-submit], [runtime lifecycle][m-runtime-life]. Upstream launch sequence is in `python/mirage/engine/llm_engine.py:259–271` ([session][m-session]). | Map reusable string request IDs to unique, nonrepeating integer device IDs; stage int64 tokens; move blocking/synchronizing work off the event loop. A false return means **queued**, not rejection. Submit has no per-request sampling argument. |
| Backend `step` | `find_row_for_rid`, `get_current_step_at_row`, `read_tokens_range`, `get_completion`, `drain_completions` in `python/mirage/mpk/online_pinned_runtime.py:173–203,254–265,299–311`. [Completion/readback][m-read], [ownership/progress][m-release]. Upstream `_StreamingMonitor` demonstrates polling/readback in `python/mirage/engine/llm_engine.py:53–115` ([monitor][m-monitor]). | Poll progress and return **token IDs** as `_Step` values, preserving row ownership while reading. Readback synchronizes a CUDA stream. Upstream text streaming decodes tokens and polls every 2 ms; it is not directly the token-level async superinfer interface. |
| Backend `release` / abort | `release_request(rid)` acknowledges a **completed** row; `abandon_request(rid)` retains an abandonment marker until completion, then releases the row (`python/mirage/mpk/online_pinned_runtime.py:267–297`). [Release][m-release]. | Neither method is an immediate per-request GPU cancellation API. Superinfer's immediate-release contract needs device changes or an explicitly revised contract; simply calling `abandon_request` does not fulfill it. |
| Backend `shutdown` | `request_shutdown()` signals termination when idle; then wait/join the launch thread, `.stop()` the drainer, and `PersistentKernel.finalize()` for resources (`online_pinned_runtime.py:319–342`, `persistent_kernel.py:3614–3622`). Upstream `LLMEngine.close()` shows the join-before-stop sequence (`llm_engine.py:305–323`). [Runtime lifecycle][m-runtime-life], [finalize][m-finalize], [close][m-close]. | Implement explicit, idempotent teardown and partial-start cleanup. Do not rely on Python destructors or equate cancellation of an asyncio task with GPU completion. |

The tempting higher-level `mirage.engine.LLMEngine.submit(prompt, ..., stream=...)` takes **text** and optionally yields `(text, is_final)`, while superinfer already supplies token IDs and expects token IDs back. Using the lower-level runtime avoids retokenizing a formatted prompt. Neither that text submission signature nor `OnlinePinnedRuntime.submit` accepts a per-request `SamplingSpec` ([upstream submit][m-session], [runtime submit][m-submit], `superinfer/engine/types.py:54–66,81–87`). Also, merely setting `MPKMetadata.model_path` is insufficient evidence of local loading: the inspected `MPK.build()` passes only `model_name` to `build_from_model`, although individual builders have a `model_path` argument. The adapter must verify its chosen load path ([build][m-build], [Qwen loader][m-qwen]).

Two concrete blockers survive even for a supported model:

* Sampling parameters are **compiled into the graph, one configuration per process**, in `MPKMetadata:76–82` / `RunnerConfig:49–55`; superinfer supplies them per request. The runtime's public token/completion API supplies no logprobs. Backend support for varying temperature/top-p/top-k/seed and requested logprobs must be implemented or explicitly rejected before accepting a request ([metadata][m-meta], [runner config][m-runner-config], [readback][m-read], `superinfer/engine/mpk.py:187–199`).
* Upstream abandonment releases only **after completion**, whereas the fake proves release before the terminal ABORT and before shutdown returns. Per-request budget/stop handling also needs a way to stop device work rather than only suppress output on the host ([release][m-release], `tests/server/kernels/test_mpk.py:119–125,217–248`, `superinfer/engine/mpk.py:188–219`).

## 5. SM90 and target architecture coverage

**Mirage MPK supports SM90 in source.** The MPK compiler has an explicit `target_cc == 90` branch emitting `compute_90a/sm_90a`, `MPK_ENABLE_TMA`, and `MIRAGE_GRACE_HOPPER`; the persistent runtime selects the Hopper task header. This is stronger evidence than generic Mirage matmul support, but is not an H200 execution result ([compiler flags][m-sm90], [header selection][m-header]). Superinfer's empty probe allowlist is an unverified local inventory entry, not evidence that upstream lacks Hopper (`superinfer/kernels/probe.py:100,129–137`).

| Capability | What exists in the inspected MPK branch | SM90 / target conclusion |
|---|---|---|
| Hopper persistent execution | Explicit compiler branch and Hopper runtime task selection; `demo/qwen3/demo_30B_A3B_hopper.py:271,653–670,758` constructs, adds MoE layers, and compiles a persistent kernel. [Flags][m-sm90], [headers][m-header], [Hopper demo][m-hopper-demo]. | **Yes, implemented source paths.** H200 build, numerical results, and performance remain unverified in this audit. |
| MoE | `moe_w13_linear_layer` and `moe_w2_linear_layer` select SM90 tasks for cc90; actual Hopper task source and a CUDA-vs-torch test exist. FP8 grouped variants explicitly require SM100. [W13][m-moe90], [W2][m-moe-w2], [FP8 gate][m-fp8], [Hopper kernel][m-moe-kernel], [test][m-moe-test]. | **Some MoE primitives support SM90**, including BF16 W13/W2 paths. This does not establish target routing, quantization, expert parallelism, or whole-model parity. |
| MLA | DeepSeek-V3 builder contains absorbed MLA and MoE; the MLA Python layers register `mla_*_sm100` tasks. MLA headers are in the Blackwell task header, with no MLA entry in the inspected Hopper task header. [V3 builder][m-v3], [MLA registration][m-mla], [Blackwell headers][m-blackwell], [Hopper headers][m-hopper-header]. | **MLA exists upstream, but no SM90 MPK MLA path was found.** The inspected implementation is SM100-specific. An external/new SM90 integration is unknown until implemented/tested; ordinary Hopper paged attention is not proof of MLA support. |
| KDA (Kimi Delta Attention) | Searches for `kda` and `kimi.?delta\|delta.?net` over `python/`, `src/`, `include/`, `demo/` each found **0 matching lines**. The model builder inventory contains V3, GLM-4 MoE, Qwen3, GPT-OSS, Inkling and draft builders, not these hybrid target models. [Inventory][m-models], [builder registry][m-registry]. | **No implementation found**, on SM90 or otherwise, in the inspected runtime/model source. This is a scoped absence finding, not a claim about future branches. Upstream `.claude/agents/kda-kernel-agent.md:2–3` uses “KDA” for “Kernel Design Agents,” an unrelated acronym. |
| Kimi-K3 latent MoE | There is a real `demo/kimi_k3_moe/demo.py` building a 15-operation layer graph from TP8 checkpoint shards. Its static runtime uses `tcgen05` MMA/TMEM instructions. [Demo][m-kimi], [static instructions][m-static]. | **Partial target-specific layer work exists.** It is not a full Kimi-K3 decoder or KDA implementation, and its inspected Blackwell instruction path does not supply an SM90 implementation. No H200 correctness/performance evidence was obtained. |

Target identity must not be inferred from nearby model names:

| Target in superinfer | Required architecture evidence | Upstream result at the pinned commit |
|---|---|---|
| DeepSeek-V4.1 | Sparse MLA + SWA, target model implementation and MoE paths (`superinfer/models/registry.py:57–71`, `docs/kernels.md:41–67`). | **No V4.1 builder found.** V3 is registered under V3 names and its direct HF loader deliberately raises `NotImplementedError`; it requires converted weights through `build_from_config`. V3 is not a V4.1 implementation ([V3 registration/loading][m-v3], [registry][m-registry]). Full SM90 target support: **not established**. |
| GLM-5.3-Flash | KDA/sparse MLA plus mHC and target expert routing/activation (`superinfer/models/ports/glm53.py:18–48`). | **No GLM-5.3 builder or KDA implementation found.** The nearby registered GLM builder is **GLM-4.6**, not GLM-5.3 ([GLM registration][m-glm], [inventory][m-models]). Full SM90 target support: **not established**. |
| Kimi-K3 | KDA + gated MLA, AttnRes, SiTU and latent MoE (`superinfer/models/ports/kimi_k3.py:18–52`). | **No full K3 model builder found; one latent-MoE layer demo exists.** Its presence must be credited, but cannot establish KDA/MLA/AttnRes/full serving on H200 ([inventory][m-models], [K3 layer][m-kimi]). Full SM90 target support: **not established**. |

For reproducibility, the architecture absence search was `rg -ni 'kda|kimi.?delta|delta.?net|glm.?5|deepseek.?v4|kimi.?k3' python src include demo` in the pinned upstream checkout. It returned only `demo/kimi_k3_moe/demo.py:1`. Model registration was separately checked with `rg -n '^@register_model_builder' python/mirage/mpk/models`; the registry does an exact dictionary lookup and raises for unknown names, so a local model directory is not automatically a supported builder ([registry][m-registry]). These checks do not claim that all mathematically equivalent implementations must use these names.

## 6. Ordered gap list and size

These are **engineering estimates, not measured implementation work or promises**. Counts include proposed source/test files; LOC means approximate added/changed lines, excluding vendored trees and generated CUDA. Paths marked “new” are proposed. Several rows touch the same files, so file counts are not additive. Order follows integration dependencies; a small supported-Qwen smoke test can gate spending on the much larger target ports ([Qwen builder][m-qwen], `superinfer/engine/mpk.py:54–61`).

| Order | Gap and likely files to touch | Size estimate | What breaks without it; evidence |
|---|---|---|---|
| 1 | Pin the tested Mirage `mpk` commit and build dependencies; add a reproducible SM90 install/smoke path. `requirements-nvidia.txt` or a new optional MPK requirements file; new `scripts/check_mpk_sm90.sh`; `superinfer/kernels/probe.py`; GPU smoke test. | **4–5 files, 150–350 LOC** | No import/build/runtime validation; the current venv has no Mirage/torch, and the local probe cannot positively identify MPK SM90 support. Pin/build steps must use MPK code rather than assume the stable PyPI wheel is equivalent ([upstream requirements][m-requirements], [SM90 flags][m-sm90], `superinfer/kernels/probe.py:100`). |
| 2 | Implement `_DeviceBackend`, wire `_create_backend`, expose needed device/cache/capacity settings. `superinfer/engine/mpk.py`, new `superinfer/engine/mpk_backend.py`, `superinfer/server/launch.py`, new GPU backend test. | **4–5 files, 400–800 LOC** for a supported-model prototype | Production `start` always fails; no buffer allocation, build, compilation, launch, or readback exists. A supported-model prototype does not solve target support ([runner][m-runner], `superinfer/engine/mpk.py:39–61,95–112`). |
| 3 | Port one actual target's checkpoint loader, tensor layouts and complete MPK model graph; register its builder. New target converter/builder files under upstream `python/mirage/mpk/models/<target>/`, superinfer backend/family mapping, model fixture/numerical tests. Include mHC or AttnRes where required. | **6–12 files, 2,000–5,000 LOC per target**, before new primitive work below | Family selection reaches an unknown builder or executes the wrong architecture. Existing V3/GLM-4.6 names cannot serve the three target families; even V3 needs conversion ([registry][m-registry], [V3 loader][m-v3], `superinfer/models/ports/glm53.py:18–48`, `superinfer/models/ports/kimi_k3.py:18–52`). |
| 4 | Implement/bridge target attention and precision paths for Hopper: MLA prefill/decode/cache layouts, sparse indexer/SWA, KDA recurrence/convolution/state, and any required target MoE quantization. Upstream task headers/CUDA, `persistent_kernel.py`, `src/kernel/task_register.cc`, runtime metadata, target builders and numerical tests. | **10–25 files, 4,000–10,000 LOC** for the first hybrid target; high uncertainty | Current MLA registration selects SM100; no KDA implementation found; FP8 grouped MoE is SM100-gated. Target graph cannot compile or yields wrong attention/state/weights. External Hopper kernels still require compatible task boundaries and synchronization ([MLA][m-mla], [FP8 gate][m-fp8], [inventory][m-models]). |
| 5 | Reconcile per-request sampling, budgets, EOS/explicit stops and requested logprobs. Backend plus upstream metadata/sampler tasks and contract/numerical tests; possibly explicit capability validation in launch/generate. | **5–10 files, 700–1,800 LOC** | Graph-wide sampling silently ignores request parameters; host truncation may leave unwanted device work; `_Step` cannot satisfy requested logprobs. An explicitly limited prototype may reject unsupported settings, but is not full SamplingSpec support ([metadata][m-meta], [runtime submit][m-submit], `superinfer/engine/types.py:54–66`, `superinfer/engine/mpk.py:174–217`). |
| 6 | Implement request cancellation/ownership and asynchronous stream bridging: request-ID map, per-token queues, bounded polling, acknowledgement before reuse, event-loop-safe execution, orderly shutdown and partial failure cleanup. Backend + upstream `online_pinned_runtime.py`/device scheduler + tests. | **5–9 files, 700–1,600 LOC** | Cancellation of a Python future leaves GPU work alive; `abandon_request` defers release; reusing an ID/row can expose stale output or retain resources; shutdown may block waiting for work the host has abandoned ([release][m-release], [close][m-close], `tests/server/kernels/test_mpk.py:119–125,217–248,269–282`). |
| 7 | Provide target capacity and multi-GPU execution if the selected checkpoint does not fit one H200. `MPKEngineConfig`, launch validation, backend worker/IPC, upstream target sharding/conversion and integration test. | **6–12 files, 1,000–2,500 LOC**, excluding collectives/kernel redesign | Current launch rejects all multi-device layouts and fixes batch=1; current profiles specify 8 H200 for GLM and 16 for Kimi. Upstream TP support is not automatically superinfer's EP/DP execution model ([runner TP configuration][m-runner-config], `superinfer/server/launch.py:125–145`, `superinfer/models/ports/h200.py:43–46,63–64`, `superinfer/engine/types.py:114–121`). |
| 8 | Add real target numerical/serving validation and the H200 comparison below; replace invented KV counters with measured telemetry where exposed. New GPU acceptance test and benchmark driver; backend/load; this review or a results file. | **4–6 files, 400–900 LOC** plus actual GPU runs | A passing fake test still permits wrong tokens, hangs, leaks and slower decode. Current load reports zero KV counters and no real MPK-vs-DeepInfer result exists (`superinfer/engine/mpk.py:246–250`, `docs/kernels.md:149–153`). |

Prefix reuse, disaggregated serving, structured output and images are additional capability projects, not prerequisites to the explicitly limited UNIFIED text prototype. They are currently absent/rejected; they must not be advertised as working (`superinfer/engine/mpk.py:39–45,158–167,240–250`, `superinfer/server/launch.py:125–128`).

## 7. The H200 measurement that decides roadmap value

Measure **the ratio of warmed p95 inter-token latency, `MPK / DeepInfer`, for the same real target model on the same H200 allocation**. Proposed fixed workload: one active request, batch 1, 2,048 input tokens, 256 generated tokens, greedy decoding, prefix reuse and speculation disabled; match checkpoint, effective precision, context, GPU count and weight placement, verify numerical/token agreement first, then collect repeated runs. Time externally visible token delivery, with GPU synchronization/profiling to explain the result; exclude compilation, weight loading and prefill from the decode metric but record them separately. This tests the specific whole-model persistent-decode claim ([MPK matrix claim](../kernels.md#mpk-engine-superinferenginempk), `superinfer/engine/base.py:33–38`, [upstream progress/readback][m-read]).

A proposed decision threshold is **at least 20% lower p95 inter-token latency** (`ratio <= 0.80`) with correct output and no hidden target-op fallback outside the measured path. That threshold is a recommendation, not an existing owner requirement. A Qwen smoke run or a single Kimi MoE layer benchmark cannot establish the benefit for these target models; the incomplete target coverage and single-device launch must first be resolved (sections 5–6). Until a comparable target baseline also works, the measurement is **blocked by missing implementations, not a measured 0% speedup** (`superinfer/models/registry.py:77–78,97–98`, `superinfer/server/launch.py:125–145`).

**Implementation depth: 6 real host methods out of 7, plus `info`; 4 methods awaiting Mirage-backed device behavior; 5 device operations with no production provider; 0 Mirage inference calls; 0 verified full target-model paths. Keep MPK as a research candidate pending the matched H200 latency result, not as a delivered serving engine** (`superinfer/engine/base.py:19–54`, `superinfer/engine/mpk.py:39–61`, sections 3–5).

[m-exports]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/__init__.py#L1-L6
[m-meta]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/mpk.py#L15-L88
[m-build]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/mpk.py#L471-L516
[m-runner]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/engine/model_runner.py#L69-L127
[m-runner-config]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/engine/model_runner.py#L19-L55
[m-model-config]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/models/graph_builder.py#L7-L25
[m-compile]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/persistent_kernel.py#L3211-L3245
[m-load]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/persistent_kernel.py#L3460
[m-finalize]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/persistent_kernel.py#L3578-L3622
[m-submit]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/online_pinned_runtime.py#L39-L127
[m-read]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/online_pinned_runtime.py#L173-L265
[m-release]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/online_pinned_runtime.py#L267-L311
[m-runtime-life]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/online_pinned_runtime.py#L319-L367
[m-session]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/engine/llm_engine.py#L195-L271
[m-monitor]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/engine/llm_engine.py#L53-L115
[m-close]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/engine/llm_engine.py#L305-L323
[m-sm90]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/persistent_kernel.py#L365-L382
[m-header]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/include/mirage/persistent_kernel/persistent_kernel.cuh#L47-L53
[m-hopper-demo]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/demo/qwen3/demo_30B_A3B_hopper.py#L653-L670
[m-moe90]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/persistent_kernel.py#L2035-L2078
[m-moe-w2]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/persistent_kernel.py#L2286-L2327
[m-fp8]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/persistent_kernel.py#L2080-L2163
[m-moe-kernel]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/include/mirage/persistent_kernel/tasks/hopper/moe_linear_swapAB_hopper.cuh
[m-moe-test]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/tests/runtime_python/hopper-moe/test_moe_w13_linear_hopper.py#L7-L52
[m-v3]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/models/deepseek_v3/builder.py#L63-L106
[m-mla]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/persistent_kernel.py#L1573-L1751
[m-blackwell]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/include/mirage/persistent_kernel/tasks/blackwell/task_header.cuh#L40-L53
[m-hopper-header]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/include/mirage/persistent_kernel/tasks/hopper/task_header.cuh
[m-models]: https://github.com/mirage-project/mirage/tree/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/models
[m-registry]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/model_registry.py#L3-L29
[m-kimi]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/demo/kimi_k3_moe/demo.py#L1-L121
[m-static]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/include/mirage/static_megakernel/runtime.cuh#L82-L161
[m-glm]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/models/glm4_moe/builder.py#L66-L68
[m-qwen]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/python/mirage/mpk/models/qwen3/builder.py#L12-L69
[m-requirements]: https://github.com/mirage-project/mirage/blob/63af900000d8928a885f7af7889a3448621e18a9/requirements.txt
