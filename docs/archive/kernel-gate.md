# Kernel gate K1–K7: status and evidence

Rows are defined in `docs/boot-gate-kernel.md`. A row flips only on a pasted command result. Machine:
RTX 4070 Ti SUPER (SM89; `make_env` pins the SM90 profile). The shared `.venv` has no torch. The CUDA
commands use `P=/home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python` with `PYTHONPATH=$PWD`, read-only.
Tree: `main` at `a4857c4`.

| # | Status | Evidence (command → last line) |
|---|---|---|
| K1 | **green (criterion reworded, see `docs/boot-gate-kernel.md`)** | `pytest -q -s tests/server/kernels/test_k1_capabilities.py` → `K1: 83 role rows checked, 2 torch last resorts without their capability (sm90/deepseek_v4_1/attention{} sm90/deepseek_v4_1/candidate_index{}), 2 fact combinations rejected`, `1 passed`. Moving `torch_sparse_attention` ahead of `flashinfer_mla_sparse_sm90`, or deleting the FlashInfer option, fails it. The old wording (0 torch roles on SM90 via `probe --require-role-table`, exit 1 here on `attention`) moved to K7. |
| K2 | **green on its acceptance; real FA3 unverified** | `pytest -q tests/server/sm90/test_flashinfer_attention.py tests/server/kernels/test_candidate_resolution.py` → `6 passed, 12 skipped` (resolver names `flashinfer_mla_sparse_sm90` with the capability, torch without it). The captured decode path is now FlashInfer too (KG-ATTN, `a74d124`): `pytest -q tests/server/sm90/test_flashinfer_graph.py` → 13 passed on a stub carrying FlashInfer 0.7.2.post1's signatures. |
| K3 | **green** | `$P -m pytest -q -m numerics tests/server/kernels/numerics` → `30 passed, 69 skipped`, 0 failed. Every skip prints its reason; every check prints observed error and tolerance. Map: `scripts/check_test_uniqueness.py --final` → `72 option rows, 28 covered, 0 pending, 44 gap; 36 numerics test functions; 0 errors`. |
| K4 | **green** | `pytest -q tests/server/kernels/test_ranking.py` → 5 passed (one ranking row per role, counts match). |
| K5 | **green** | `pytest -q tests/server/kernels/test_selection.py` → 93 passed (KG-SEL, `e032866`): one case per `when:` row of every family, plus the fact-producer drift test. Each half was shown to fail under a table mutation (`docs/reports/kg-sel.md`). |
| K6 | **green** | `python -m lab.run --dry-run --allow-dirty lab/configs/s3_serve.yaml` → `COMPLETE`. Records carry `ttft_ms`, `itl_p50_ms`, `itl_p95_ms` and `accepted_tok_s`, and `summary.json` carries `kernels` (the resolved kernel per role). `pytest -q tests/server/lab` → 112 passed, 4 skipped. |
| K7 | **H200 only** | `python -m superinfer.kernels.probe --json` now parses `--json` explicitly (KG-PROBE, `f57e5b5`). To be run in the first two minutes on the node. |

## `attention`: the exact blocker

1. **The capability is absent on this machine.** `deepinfer/platform.py:239` adds `flashinfer_mla_sparse`
   only when `flashinfer.mla` imports with `BatchMLAPagedAttentionWrapper` and `MLAPlanMetadata`.
   FlashInfer is installed in no venv here, and installing it is a download, which the measured disk
   headroom rules out. So `deepinfer/kernels.toml:69-73` (`flashinfer_mla_sparse_sm90`,
   `requires = ["flashinfer_mla_sparse"]`) is dropped, and resolution falls to `torch_sparse_attention`
   (`kernels.toml:74-76`).
2. **Even with FlashInfer, this card cannot run it.** `attention_backend.py` constructs
   `BatchMLAPagedAttentionWrapper(..., backend="fa3")` (`attention_backend.py:126`), and FA3 is SM90-only. This is an SM89 device.
3. **The code gap that was in-tree is closed.** Captured decode used to drop to torch
   (`attention_backend.py:329-332` before `a74d124`). It now runs a graph-captured FlashInfer plan
   built from upper bounds.
   - It depends on FlashInfer's private 18-field `MLAPlanInfo` layout, as vLLM's adapter does; the
     code checks the layout before use.
   - What an H200 run must check is listed in `docs/reports/kg-attn.md` §H200.

K1 therefore closes on the first H200 build that installs `flashinfer-python==0.7.2.post1`
(`docs/reports/attn-sm90.md`). It cannot close on this machine.

## Known defect left open

`tests/server/sm90/test_flashinfer_attention.py` fails 6 of 12 on the CUDA venv, on the old adapter
as well as the new one. Its fixture instantiates `PlatformGPU()` on SM89, and one detection
assertion predates `triton_fused_small` (`docs/reports/kg-attn.md`). The gate does not see this,
because the shared venv skips those tests. The owner is the ATTN lane.
