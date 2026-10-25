# Verify brief — V5: local GPU simulation on the LAN box

Read `docs/verify-protocol.md` first; it carries the evidence bar and the report shape.
Repo `~/projects/superinfer`; worktree cut from `main`. You change no source file.

## Hardware you have

This machine has an NVIDIA GeForce RTX 4070 Ti SUPER: compute capability **8.9 (SM89)**, 16 GB,
driver 615.71.09, CUDA toolkit 13.4. It is NOT Hopper (SM90) and NOT Blackwell (SM100). The shared
repo venv has no torch — do not modify it.

Create your own environment:

```bash
uv venv .venv-gpu --python 3.12
uv pip install --python .venv-gpu/bin/python -r requirements-server.txt -r requirements-nvidia.txt
.venv-gpu/bin/python -c "import torch; print(torch.__version__, torch.cuda.get_device_capability())"
```

If the pinned `torch==2.13.0+cu132` wheel is unavailable for this driver, install the nearest CUDA
build that works and record exactly which one, with the command.

## What to actually simulate here

Grade these by real GPU runs with tensors, and paste the numbers:

1. **The SM90 attention fallback.** `superinfer`/`deepinfer` chooses `torch_sparse_attention` on SM90
   (`deepinfer/model_executor/layers/attention_backend.py`, `torch_sparse_prefill` and
   `torch_sparse_decode`). This path is plain torch and runs on SM89. Drive it with a small
   deterministic case — batch 1, 2 heads, head_dim 64, 128 tokens, causal — and compare against a
   dense reference you compute in the same script. Report max abs error and whether the selected
   token indices match. This is the closest local proof that the H200 fallback is numerically sound.
2. **The FP4 → FP8 precision conversion.** `deepinfer/hugging_face/weights.py` has
   `quantize_sm90_weight`, `dequantize_checkpoint_weight`, `decode_weight_scales`. Run them on
   synthetic tensors shaped like real weight blocks, then report relative error and the scale
   layout actually produced. Say whether the block granularity that comes out is `[128,128]`.
3. **Profile resolution against a faked capability set.** `deepinfer/platform.py` resolves
   `Precision`/`KernelSet`/`CacheFormat` from capabilities. Assert on this box with the real SM89
   device, plus with a faked `["cuda_runtime"]` set, that the chosen kernel names are the SM90 ones.
4. **The probe on a real device.** `python -m superinfer.kernels.probe`. Every row should stop being
   `no_device`. Record what statuses appear on SM89 and whether the allowlist refuses SM90-only
   kernels — that is the evidence that the gate is real, not decorative.
5. **Every SM90-only kernel's actual refusal.** For FlashMLA, DeepGEMM, DeepEP, TileKernels: attempt
   one import/build each and paste the exact error. Each message becomes the named requirement for
   that kernel row in `docs/okr.md`.

## What you must NOT claim

- Do not report any H200 performance number.
- Do not claim the SM90 kernels work because the torch fallback worked.
- Do not touch the shared `.venv`, `deepinfer/kernels.toml`, or any source file.

## Report

`docs/verify/V5.md`, same shape as the protocol, plus a section "What this proves and what it does
not" with two short lists. In the report, name for each unproven row the exact resource it needs:
one H200, 8×H200 one node, 2 nodes with NVLink/RDMA, or a specific checkpoint.
