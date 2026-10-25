# KG-ATTN: FlashInfer sparse MLA decode under CUDA-graph capture

Worker id `KG-ATTN`, branch `kg-attn`. Gate row K2. On SM90 with FlashInfer, `attention` resolves to `flashinfer_mla_sparse_sm90`. But `deepinfer/model_executor/layers/attention_backend.py:329-332` sends captured decode to `torch_sparse_decode`, because `flashinfer_sparse_attention` (`:146-191`) calls `wrapper.plan()` from live lengths on the host every call, which a CUDA graph cannot replay. Decode is the hot path and is graph-captured (`deepinfer/worker/cuda_graph_runner.py`), so on H200 the torch fallback still runs in steady-state decode.

Read `docs/reports/attn-sm90.md` (it records the FlashInfer 0.7.2.post1 signatures and the vLLM `flashinfer_mla_sparse_sm90.py` approach: plan per step outside capture from host upper bounds, and clamp `kv_end` on device). Read `tests/server/sm90/test_flashinfer_attention.py` for the stub that carries those signatures.

Task:
- Make the decode path graph-capturable. Use `BatchMLAPagedAttentionWrapper(..., use_cuda_graph=True)` with persistent index buffers. Plan outside capture, sized by the graph batch and top-k upper bound. Inside capture, only device-side writes into the persistent buffers, then `run`. If the plan must be refreshed per replay step, do it in the runner's pre-replay hook. Name that hook (file:line) in your report's first section before editing it.
- Keep the eager path and the torch fallback when the capability is absent.
- Tests in a new file `tests/server/sm90/test_flashinfer_graph.py`, built on a stub with the recorded signatures (copy the stub pattern; do not edit the existing test file). They must cover: no host plan inside a captured region; buffers sized from upper bounds; masked or empty rows give zero output and -inf LSE, as the eager path does. These tests must run without FlashInfer and without CUDA.
- FlashInfer is not installed and this card is SM89, so no real FA3 run is possible. Say so plainly and list exactly what an H200 run must check.

Your paths: `deepinfer/model_executor/layers/attention_backend.py`, `deepinfer/worker/cuda_graph_runner.py` (only the pre-replay hook, if needed), `tests/server/sm90/test_flashinfer_graph.py`, `docs/reports/kg-attn.md`.

## Shared rules

Read `docs/brief-opt-tests-common.md` for the environment and test rules: the shared `.venv` (no torch); the CUDA venv at `/home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu` used read-only with `PYTHONPATH=$PWD`; one shared RTX 4070 Ti SUPER (SM89, 16 GB), so keep runs small; no network, no downloads, no venv, no `pip install`, no `vendor/` edits; numerics tests compare against a float32 torch reference with a tolerance and a one-line reason, and print the observed error. Its "Your rows" and map-status sections do not apply to you.

**You may create or edit only the files listed here. A test outside your paths is a defect you report, not a file you edit.**

Also: do not edit `docs/interface-surface.yaml`, `docs/interface-census.md`, `docs/kernel-test-map.md`, `bench/tox/model.py` (owner: TOX), `scripts/gate.sh` or `deepinfer/kernels.toml`. New helpers must be private (leading underscore): a new public symbol, or a changed public signature, makes `tests/server/test_interface_freeze.py` fail. If you truly need one, put the exact symbol and signature in your report and the lead declares it at merge. Test function names must be unique under `tests/`.

Done means: your tests pass, or skip with a reason, on both venvs. `scripts/gate.sh` is green, or the only failure is one the lead resolves at merge (interface declaration or map row), named in your report. Your report holds the commands you ran and their last lines, and what you could not verify and why. Commit on your branch; do not push or merge.
