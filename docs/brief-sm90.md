# Worker brief — SM90: the compatibility layer that makes V4.1-Flash runnable on H200

Repo `~/projects/superinfer`, branch `sm90`. Read `docs/brief-common.md` for rules, then read
`docs/reviews/sm90-gaps.md` — its §1 priorities 1, 2 and 3 are your spec, and
`docs/research/research-sm90-opts.md` is the inventory behind it.

## Owner decision D-19 (this supersedes D-2 for this task only)

`deepinfer/` may be edited by this group, but only inside this allowlist, and every behaviour change
must sit behind a platform/profile flag that defaults to the current SM100 behaviour:

- `deepinfer/platform.py`
- `deepinfer/hugging_face/config.py`, `deepinfer/hugging_face/loading.py`, `deepinfer/hugging_face/weights.py`
- `deepinfer/model_executor/layers/linear.py`
- `deepinfer/model_executor/models/v4_modules/mlp.py`, `index_attn.py`, `attn.py`

Any other file needs a line in `docs/CHANGE-REQUESTS.md` first. Every edit carries a CPU test that
proves the SM100 default is unchanged.

## Your job — three things, in this order

1. **Precision profile.** Today HF validation insists on FP4 experts and 32x32 UE8M0 weight scales
   (`deepinfer/hugging_face/config.py:253`), which SM90 cannot compute. Add an SM90 precision profile:
   load FP4 experts by dequantizing to FP8 (the default) or BF16 (a flag), and accept the checkpoint's
   scale granularity by converting where needed. Requirements: a single profile object resolved from
   platform + checkpoint, no scattered `is_sm90` checks, and a clear refusal with an actionable
   message when a checkpoint cannot be served.
2. **Architecture selectors.** Several kernel choices are gated on `is_gpu` rather than capability:
   the fused norm/RoPE/attention kernel (`v4_modules/attn.py:87`), mega-MoE and mega-gate
   (`mlp.py:228`), mega-mHC (`v4_modules/hc.py:99`). Route every one of them through the profile so an
   SM90 box never selects an SM100-only kernel. `docs/kernels.md` says which are SM100-only.
3. **DSA indexer path.** `v4_modules/index_attn.py:85,317` uses FP4 Q/K unconditionally. Add a
   supported FP8/non-MX path for SM90, keeping selected indices and sparse layout semantics identical.

## What you cannot do

- No GPU here. Prove with CPU tests: profile resolution, selector decisions (assert the chosen kernel
  name per platform/profile), JSON/shape fixtures for the dequant path, and the indexer's fp8 path on
  fixed fixture tensors via numpy only if torch is absent.
- No performance claims. Every number you report must be a test count, a file:line or a shape.
- `csrc/` and `vendor/` are untouched.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/sm90 && ! grep -rn "PLATFORM.is_gpu" deepinfer/model_executor/models/v4_modules/
```

The grep is the point: no architecture decision may hang on a bare `is_gpu` after this round.

## Report

`docs/reports/group-SM90.md`: the allowlisted edits with line counts, the profile resolution table
(platform x checkpoint -> dtype x kernels), the tests that pin SM100-unchanged behaviour, and what
still needs H200 (quote the M1/M2/M3 entries in `docs/reviews/sm90-gaps.md` §3).
