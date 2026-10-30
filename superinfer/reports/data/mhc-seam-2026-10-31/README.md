# mHC seam replay oracle, run 19 capture (2026-10-31)

`superinfer/bench/mhc_seam_replay.py /data/tmp/run19/pull/ppcap2`, in the pinned
vLLM v0.32.0 image on CPU. Commit: the one adding this directory.

- `replay.log`: PASS. Residual streams and layer input are bitwise on all 6
  complete seams (layers 9/10/11, step 0, both seams). Step 1 was not captured on
  every rank: the capture's validated minimum is all-rank step 0.
- `replay_bf16_accumulate.log`, `replay_fresh_pre.log`: the mutants FAIL.

The captured next mixes come from the eager capture's stock TF32 coefficient
path. Serving now computes them in FP32 inside the attention launch
(mHC-in-attention, #500). So a candidate is compared with FP64 against the
printed stock error, not bitwise with the captured mixes.
