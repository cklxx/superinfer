# Worker brief — CX-CAND: close the last indexer fallback

Repo `~/projects/superinfer`, worktree cut from `main`. Read `docs/brief-common.md`.

## State

`decode_index` no longer falls back to torch. `candidate_index` still does: the probe reports
`torch_candidate_mqa_logits` on SM90 even though branch `idx-cand` merged a Triton candidate kernel and
a DeepGEMM SM90 option exists (`deep_gemm/include/deep_gemm/impls/sm90_fp8_mqa_logits.cuh`). Something
in the ordering, the capability gate, or the resolver keeps picking torch.

## Your job

1. Find why: print the resolved option list for the role with the reasons the resolver recorded, and
   name the exact line that keeps torch in front. Report it before you change anything.
2. Fix it so SM90 resolves to the real kernel when its capability is satisfied, with torch only as
   the last resort. Keep the capability name consistent with the one the decode kernel already uses.
3. Prove it: a resolver test that fails on the current table and passes after, plus the probe output
   showing `candidate_index` off the torch path, plus the numerical test against the fp32 reference
   on the local SM89 box (numbers in the report).
4. Then run the whole set: `scripts/gate.sh` three times, green.

## Report

`docs/reports/cx-cand.md`: the resolver trace, the one-line cause, the diff, the new probe line, the
numerical error, and the three gate runs.
