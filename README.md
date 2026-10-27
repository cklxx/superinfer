# superinfer

superinfer develops DeepSeek-V4.1-Flash inference on NVIDIA Hopper (H200, `sm_90`). It contains:

- An MPK persistent-kernel decode path in [superinfer/mpk](superinfer/mpk/).
- An OpenAI-compatible HTTP server in [superinfer/server](superinfer/server/); see the [API contract](docs/api.md) for supported routes and limits.
- DSpark speculative-decoding code, including a CPU draft/strict-verify executor; see the [DSpark report](docs/reports/dspark-executor.md). This is not a claim of device speedup.

## Current status — 2026-10-27

The single-card **8-layer fixture ran on an H200 on 2026-10-26**, without hyper-connections or NVSHMEM. The subsequent **4×H200 release run hung after MPK INIT** on all four ranks; no first request completed. See the [device run report](docs/reports/h200x4-run-2026-10-27.md).

The [hang investigation](docs/reports/h200x4-hang-investigation.md) identifies NVSHMEM team underallocation and records the fix and offline checks. Its role in the device hang, and the fix's effectiveness on four H200s, still require device confirmation. **No ITL, TTFT or tok/s result exists for the release model.** Fixture results and compile-only checks are not full-model acceptance.

## Verification and runbooks

From the repository root, with the project's Python environment and dependencies available:

```bash
export TMPDIR=/data/tmp
bash scripts/gate.sh
```

The gate runs device-free black-box checks and prints `GATE: PASS` or `GATE: FAIL` with the revision. It prefers `.venv/bin/python`; `PYTHON` can override the interpreter. Checks requiring external release headers or tokenizer files can report `GATE SKIP` when those files are absent; a skip is not a pass. The gate does not establish H200 correctness or performance.

- [Real-checkpoint runbook](docs/runbook-real-v41.md)
- [Boot execution and evidence requirements](docs/boot-execution.md)
- [Four-card runbook](docs/reports/four-runbook.md)
- [Documentation index](docs/README.md)

## Why `deepinfer/` is still here

[deepinfer/](deepinfer/) is DeepSeek's upstream [DeepInfer](https://github.com/deepseek-ai/DeepInfer) engine, vendored in this repository at `d585e65`, with local changes including `platform.py` and `kernels.toml`. Remaining users include the serving adapter (`superinfer/engine/deepinfer_adapter.py`), the H200 kernel-table/profile port (`superinfer/models/ports/h200.py`), the Engram host module's comparison against `CompressedVocabulary`, and benchmark/lab code. It also remains the baseline engine in the real-checkpoint runbook. Its removal is planned separately; it has not been removed or fully decoupled from superinfer.

## License and attribution

DeepInfer is released under the Apache License 2.0; see [LICENSE](LICENSE). Retained upstream copyright and license notices still apply. [NOTICE](NOTICE) records the vendored MPK runtime and other attribution; individual vendored components retain their own notices.

DeepInfer was originally built primarily on [vLLM](https://github.com/vllm-project/vllm), with additional inspiration from [SGLang](https://github.com/sgl-project/sglang) and [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM). We retain acknowledgment of their developers and the upstream citation:

```bibtex
@misc{deepinfer2026,
  title = {DeepInfer: High-performance, large-scale inference framework for DeepSeek models},
  author = {DeepSeek-AI},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/deepseek-ai/DeepInfer}},
}
```
