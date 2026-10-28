# H200 R1/R6 target-margin recipe

Purpose: diagnose the **first** speculative/non-speculative token divergence on the ten-prompt set. This is a diagnostic run, not a throughput benchmark. Requires a provisioned four-H200 node, a matching TP4 rank cache, working MPI/NVSHMEM toolchain, and a native core built for the checkout's exact patch series. Do not run the desktop's compile-only environment on the node.

Use a commit containing the target-top2 trace (#411) and the desired draft-row fix; record that commit. Both launches below use exactly the same checkout, prompt IDs, environment and weights. R1 is non-speculative; k=5 gives R6 target verification. The target head is **unfused on both sides** because capture requires the bf16 logits. This does not prove behavior of the fused head.

## 1. Freeze inputs and environment

Run from the repository root, in **bash**, after the node setup/preflight. Set `REL` to the release snapshot and `CACHE` to the directory directly containing `rank-0` through `rank-3` (not its parent). `PY` must have both tokenizers and the project's device dependencies. The recipe refuses a prompt set that is not exactly the historical ten names; it never falls back to a seeded prompt.

```bash
set -euo pipefail
export TMPDIR=/workspace/tmp  # node disk; use /data/tmp instead only where that directory exists
mkdir -p "$TMPDIR"
source scripts/node-env.sh
export REL=/workspace/DeepSeek-V4.1-Flash-1017
export CACHE=/workspace/rank-cache/REPLACE_WITH_REVISION
for r in 0 1 2 3; do test -d "$CACHE/rank-$r"; done
test ! -d "$CACHE/rank-4"

# Preserve toolchain paths, discard inherited feature/diagnostic switches.
for flag in "${!MPK_@}" "${!W4A8_@}"; do
  case "$flag" in
    MPK_NVSHMEM_INC|MPK_NVSHMEM_LIB|MPK_MPI_INC|MPK_MPI_LIB) ;;
    *) unset "$flag" ;;
  esac
done
export MPK_ALLREDUCE=oneshot MPK_MOE_LAYOUT=tp MPK_MOE_SPLIT_ACTIVE=1
export MPK_PREFILL_SKIP=0 W4A8_DROP_ENGRAM=1
# MPK_MOE_SPLIT_WIDTH unset: current shape-specific default, not global grid.
# MPK_PREFILL_ROWS unset: target R6, not R8. MPK_PROFILE and confidence cap unset.
export RUN=$(mktemp -d "${TMPDIR}/dspark-target-margins.XXXXXX")
git rev-parse HEAD > "$RUN/commit.txt"
git status --porcelain > "$RUN/worktree.txt"
test ! -s "$RUN/worktree.txt"  # use a clean, identifiable checkout
printf 'REL=%s\nCACHE=%s\nPY=%s\n' "$REL" "$CACHE" "$PY" > "$RUN/paths.txt"
env | LC_ALL=C sort | grep -E '^(MPK_|W4A8_|CUDA_|NVSHMEM_|NCCL_|OMPI_|NVCC_|TMPDIR=)' > "$RUN/runtime-env.txt"

"$PY" scripts/node_reference.py prompts --set all --max-ids 4096 \
  --tokenizer "$REL/tokenizer.json" --to "$RUN/candidate-prompts.json"
# --set all can contain more than ten prompts: select the named historical set,
# and refuse if any required prompt was dropped by --max-ids.
"$PY" -I - "$RUN/candidate-prompts.json" "$RUN/prompts.json" <<'PY'
import json, sys
from pathlib import Path
p = json.loads(Path(sys.argv[1]).read_text())
expected = ['prose', 'code', 'math', 'json', 'chat-en', 'chat-zh',
            'agent-edit-hints', 'agent-edit-rename', 'agent-fnmatch', 'agent-shlex']
by_name = {x['name']: x for x in p}
assert len(by_name) == len(p), 'duplicate prompt names'
assert set(expected) <= set(by_name), 'required ten-prompt input missing or over max-ids'
selected = [by_name[name] for name in expected]
assert all(x['ids'][-2:] == [128804, 128821] for x in selected), 'missing Assistant/think generation prefix'
Path(sys.argv[2]).write_text(json.dumps(selected) + '\n')
PY
"$PY" scripts/node_reference.py thinkcheck --tokenizer "$REL/tokenizer.json" --prompts "$RUN/prompts.json"
# To reproduce an earlier run exactly, use its retained prompt IDs as
# candidate-prompts.json instead of regenerating, then select/check as above.
cp "$RUN/prompts.json" "$RUN/base-prompts.json"
cp "$RUN/prompts.json" "$RUN/verify-prompts.json"
sha256sum "$RUN/"*prompts.json > "$RUN/prompts.sha256"
```

`--out 256` is added to the **longest** prompt's length by the launcher; shorter prompts can decode more than 256 tokens. Both sides retain identical extents. The trace cap is 512 MiB per rank and fails before registration if exceeded. A max input length of 4096 plus this output extent fits that trace cap for the release's TP4 vocabulary, but normal weight/workspace HBM capacity must still pass preflight.

## 2. Run base then verify, serially

Invoke the Python launcher directly: `node-dspark.sh` does **not** forward `--target-top2`. Do not wrap this launcher in another mpirun; it starts its own four ranks. Capture both return codes. A speculative exit 1 may be the expected strict baseline mismatch, but may also be a real failure: inspect the launcher/rank logs and require a complete, valid result before analysis.

```bash
common=(--world 4 --k 5 --out 256 --rank-cache "$CACHE" --release "$REL" --target-top2)
set +e
timeout --signal=INT --kill-after=60 40m "$PY" -m superinfer.mpk.adapters.mirage.dspark_launch \
  "${common[@]}" --base --prompts "$RUN/base-prompts.json" --logs "$RUN/base" > "$RUN/base-launch.txt" 2>&1
base_rc=$?
set -e
printf '%s\n' "$base_rc" > "$RUN/base-exit.txt"
test "$base_rc" -eq 0
test -s "$RUN/base/result.json"
# Pull/archive the base result and logs NOW; do not wait for both runs.

set +e
timeout --signal=INT --kill-after=60 40m "$PY" -m superinfer.mpk.adapters.mirage.dspark_launch \
  "${common[@]}" --prompts "$RUN/verify-prompts.json" --logs "$RUN/verify" \
  --baseline "$RUN/base/result.json" > "$RUN/verify-launch.txt" 2>&1
verify_rc=$?
set -e
printf '%s\n' "$verify_rc" > "$RUN/verify-exit.txt"
test "$verify_rc" -eq 0 || test "$verify_rc" -eq 1
test -s "$RUN/verify/result.json"
# Inspect verify-launch.txt: baseline divergence is NOT a PASS and is never hidden.
# Pull/archive verify result, both launch logs, rank logs, prompts, hashes and provenance NOW.
```

Do not use the diagnostic ITL to compare speed: capture adds writes and host reduction, and disables target fusion. Do not silently drop a failed/missing prompt. Timeouts, CUDA/MPI errors, rank disagreement and malformed/missing captures are failed experiments, not near-tie evidence.

## 3. Analyze on the node or after pulling results

```bash
"$PY" -I scripts/dspark-top2-compare.py \
  --base "$RUN/base/result.json" --verify "$RUN/verify/result.json" \
  --base-prompts "$RUN/base-prompts.json" --verify-prompts "$RUN/verify-prompts.json" \
  > "$RUN/first-divergences.txt"
```

The single JSON line reports each prompt as `equal`, `length_mismatch`, or `diverged`. At a divergence it includes the zero-based `decoded_index`, absolute `position`, and each side's captured `ids`, `values`, `token`, and `margin = top1 - top2`. Every trace row is validated, including rows after the first divergence. Missing prompts/positions, inconsistent margins/winners, nonfinite values, or unequal supplied prompt IDs return nonzero. An equal prefix with different output lengths is **not** reported as equal.

Exit zero means **analysis completed**, not generation equality; inspect `all_equal` and per-prompt status. The original launch baseline verdict is retained separately. Supplied prompt files and hashes attest the recipe's inputs; result.json does not itself store the full prompt IDs, so the analyzer cannot prove those files were actually consumed by an unrelated run.

Only the first differing token has an identical committed token history on both sides. Later positions cannot diagnose a same-history numerical difference. Even at the first divergence, KV/compression state may already differ numerically. A small top-two margin supports further numerical investigation; it does not prove the cause. Top2 may omit the other side's winner, so it is not a complete cross-token logit comparison. No threshold automatically relaxes exact-ID checks. A large margin warrants component-level investigation; it is not, by itself, proof of a particular bug.

CPU regression check (no node, MPI or GPU):

```bash
.venv/bin/python -I scripts/dspark-top2-check.py
```
