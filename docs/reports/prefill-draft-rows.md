# DSpark draft-local live rows

The target's `qo_indptr` describes the current prompt/verify chunk. The draft block
must instead compute all `k` proposals, including when the final prompt chunk has
fewer than `k` rows. Generic bounded tasks used the target metadata for both parts,
leaving trailing draft intermediate/hidden rows from an earlier pass. Skipping
nonfinal draft passes changes that prior state.

Patch 0060 adds an optional task-local row pointer to the generated dispatcher.
DSpark wiring emits a bitset over **all** task positions, selecting exactly the
`p2_` draft outputs, and private device metadata `{0,k}`. Other tasks receive the
original target pointer. The scheduler, accept/commit, target/front, Markov part,
and all other `RuntimeConfig` fields retain their existing metadata. Shared HC
variants are not duplicated. This is unconditional for DSpark, independent of
`MPK_PREFILL_SKIP`; it is not a new environment switch. Existing kernel parameters
keep their meanings: only the source of the draft's live-row count changes.

Non-DSpark emission uses the original dispatcher signature and source text. The
DSpark graph JSON and variant identities remain unchanged. Task bodies differ
only in `runtime_config.qo_indptr_buffer` → `task_qo_indptr`. The private selector
reads a bitset rather than copying `RuntimeConfig` or modifying shared metadata.

## Black-box checks

After building the matching native series and emitting graphs with the public
`wire --register-only ... --compile-to DIR` CLI (or `scripts/model/graphs.sh`):

```sh
PY=.venv/bin/python
CHECK=superinfer.mpk.adapters.mirage.draft_rows_check
$PY -m "$CHECK" FIXED_R1 --baseline BASE_R1 --non-dspark
$PY -m "$CHECK" FIXED_R6 --baseline BASE_R6
$PY -m "$CHECK" SKIP_ON_R6 --baseline BASE_R6
$PY -m pytest -q -p no:cacheprovider tests/mpk/test_draft_rows_check.py
```

The non-DSpark check requires full source and JSON byte identity. The DSpark check
requires JSON byte identity and compares **every** dispatcher body after replacing
only the pointer spelling. It also checks the draft bitset's full size, membership,
and row count against the emitted draft embedding shape. The CLI test proves that
a non-pointer body mutation, a wrong bit, or a wrong row count fails. The gate runs
the metadata check on every DSpark compile row.

For a bounded device proof on the shared 4070:

```sh
export TMPDIR=/data/tmp
source /data/tmp/si-rank0/env.sh
flock /data/tmp/gpu4070.lock nice -n 10 .venv/bin/python -m \
  superinfer.mpk.adapters.mirage.draft_rows_check FIXED_R6 \
  --device --arch 89 --out /data/tmp/draft-rows-fixed
# Named mutant: retain the runtime target row pointer for the draft.
flock /data/tmp/gpu4070.lock nice -n 10 .venv/bin/python -m \
  superinfer.mpk.adapters.mirage.draft_rows_check FIXED_R6 \
  --device --arch 89 --mutant-runtime-rows --out /data/tmp/draft-rows-mutant
```

This compiles the **emitted** final draft HC body with the runtime's actual row
selector and graph bitset. Identical seeded current inputs, H5120/HC4, are replayed
with two different prior output values and two repeats per value, for target live
rows `1..k+1`, with both draft and non-draft selector paths. Draft outputs must be
independent of prior bytes; the target path must preserve its live-row bounds.
Every CUDA allocation/copy/launch/synchronization is checked. The harness saves
inputs and output BF16 bit patterns in `draft-hidden.npz`. No performance claim is
made, and this is not a full-step acceptance reproduction.

## Node validation still required

Keep the existing `scripts/prefill_skip_ab.py` exact ID/histogram criterion. Run
same-mode repeats and skip-off/on on the next H200 node, compare the first decode
acceptance and draft inputs, then run all prompts. This fix does not establish
full-step histogram equality on H200 or justify loosening that criterion. Target
path timing also needs H200 remeasurement because shared task bodies use the new
pointer operand. Wider-prefill rows are a separate experiment, not part of this
acceptance claim.
