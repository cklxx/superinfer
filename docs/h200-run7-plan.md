# Run 7 — coding-first H200 verification plan

**No rental is authorized by this plan.** `bash scripts/node-run3.sh --verify` prints JSON only: it does not download, convert, start MPI, use a GPU, or kill processes. Each row has its command, estimate, cap, prerequisites and pull point. `--step NAME ...` selects rows in priority order; unknown/duplicate names fail and dependencies are **not** silently added. `--budget 3h` prints the reduced plan. Do not pipe the commands into an unattended shell.

## Deliverables and open questions

The headline is **batch-1 coding**, with separate k=4/k=5 tables for:

1. **Agent:** `DSPARK_PROMPTS=agent`, current coding-agent sessions admitted by the existing 4096-ID filter, frozen once. Store their names, IDs, source hashes and count. This is agent-style input, not execution of the generated code or a full interactive tool loop.
2. **Code generation:** four explicit Python tasks (LRU cache, interval merging, JSONL reader, topological sort). Exact text is in `scripts/node-run7.py` and retained in `code.json`. This is a latency/acceptance workload, **not** a coding-quality benchmark.
3. **Mixed ten:** the historical six accept prompts plus agent-edit-hints, agent-edit-rename, agent-fnmatch and agent-shlex, selected by name rather than depending on how many `--set all` prompts fit.

Both k values use the same frozen IDs within each set; no pooled headline across the three sets. Report per-set and per-prompt τ, decode tok/s, token counts, and TTFT separately. `report --run RUN` computes τ as total decoded tokens / total decode passes and tok/s as `1000 * tokens / sum(decoded * ITL_ms)`, not an unweighted average of per-prompt rates. It rejects traced timing, wrong roles/k/world, rank disagreement, missing prompts or invalid timing. Keep launch exit codes and verdicts; this report is not a correctness PASS.

The three open questions from [run 6](reports/h200x4-run6-2026-10-29.md):

| Question | Experiment | What an answer requires |
|---|---|---|
| Q1: Why do speculative IDs differ from R1? | Unfused target-top2 R1 base then k5/R6 on the exact mixed ten; compare first divergence | Preserve exact-ID baseline failure. Margin evidence only; neither a near tie nor an intermediate projection difference proves causality. No timing headline from capture runs. |
| Q2: Why does Engram fail at step 0? | Filtered L2 tmpfs staging, sampled device probe immediately after setup, then later L2 reference check | Probe distinguishes basic mapped-table access from full model behavior. A sampled PASS is not actual-prompt hash parity/full-table proof. If probe fails, pull errors and skip ref-engram; do not repeatedly compile the full model. |
| Q3: Does draft-row fix 0060 remove skip histogram differences? | Fixed R6 width, `PREFILL_SKIP` off/on/on/off, then two same-mode and two cross-mode comparisons | All decoded IDs and full histograms equal within mode and across skip-only mode. A same-mode failure means nondeterminism remains; do not blame the switch or promote its default. |

No experiment promises to resolve a question: failed or inconclusive results must remain explicit.

## Planning model, ordering and budget

**PLANNING ESTIMATE / MODEL, not measured run-7 runtime.** Source of totals: `scripts/node-run7.py plan`, rate **$17/h for the entire 4×H200 node**. Run-6 context: setup first completed at T+49 after retries; acceptance/DSpark phases were multi-minute; see the report and `/data/tmp/si-briefs/eod-1029.md`. The new code workload and repeated launch durations are not measured. Kernel-table owner estimates 25–40 minutes for four modes; the plan allocates 30. Run-6 staging was reported as 57 s for 101,377,628,584 bytes; the stage/probe budget is deliberately larger and not a run-7 promise.

| Priority / phase | Estimate min | Cap min | Pull point |
|---|---:|---:|---|
| Topology, then fixed-deadline setup | 1 + 45 | 2 / 70 | each log, source/preflight evidence before conversion |
| 1. Filter/stage L2 Engram, then node probe (#410) | 3 + 2 | 8 / 3 | stage metadata and probe logs immediately, also on failure |
| Prerequisites: selftest, TP4 cache, frozen sets | 2 + 5 + 1 | 5 / 15 / 3 | each log, cache manifests, all prompt files |
| 2. Top2 R1, k5, analysis (#412) | 10 + 15 + 1 | 25 / 25 / 2 | base **before** k5; k5 before analysis |
| 3. Agent k4/k5, code k4/k5, mixed k4/k5 | 6 × 8 + 1 report | 20 each / 2 report | after **every** k/set; never wait for all six |
| 4. Skip off/on/on/off + comparisons | 4 × 8 + 1 | 20 each / 2 compare | each repeat, then comparison log |
| 5. L2 ref-engram, staged tables | 25 | 40 | all ranks, conversion stamp, MPK/reference/hash verdicts |
| 6. H200 kernel table: default, draft-R4-grid, whole, unsplit | 30 | 45 | after **each mode**, include binaries and graphs |
| Final collect | 3 | 10 | verify the desktop archive before destruction |
| Contingency / pull overhead | 15 | overall deadline | protect final archive time |

Full plan: **225 scheduled minutes + 15 reserve = 240 minutes, estimated $68.00**. These are not the sum of caps; slow steps consume reserve and lower priorities must be dropped. Establish an external hard stop relative to original `NODE_T0`; the print-only plan is not a timeout supervisor.

For approximately **3 h / $51**, `--budget 3h` drops kernel-table (30 min) and full ref-engram (25 min), leaving **170 scheduled + 10 reserve = 180 minutes**. Retain the cheap Engram probe, Q1 trace, all six coding/mixed throughput runs and all four skip repeats. Q2 then has **sampled probe evidence only, full correctness deferred**; per-kind H200 calibration is unmeasured. If setup approaches its 70-minute ceiling, drop skip A/B as a whole before starting it (33 min); never claim a two-run A/B replaced the missing same-mode controls. Pull and stop if the remaining high-priority work cannot fit. Within a separately approved extra table window, default + draft-R4-grid go before whole/unsplit; retain them as distinct alternatives.

## Launch readiness — do not repeat run 6

1. **Pinned source and toolchain before download.** Use a clean checkout of the final merged revision. For a git archive, write the exact archive commit to `SOURCE_REVISION`; a fabricated/current-main stamp is not valid. Export an explicit `CUDA_HOME` whose `bin/nvcc --version` reports CUDA 12.x (run 6 used `/usr/local/cuda`, 12.8); do not assume the desktop default `/usr/local/cuda-12.4` exists. Full topology, RAM/cgroup and disk preflight must pass. Native patch stamp must match the checkout including 0060.
2. **Fixed setup deadline.** Set `NODE_T0` once at boot and retain it across retries; `NODE_SETUP_MIN=70 NODE_SETUP_MAX_MIN=70`, `DOWNLOAD_MIN_MBS=150`. This avoids the run-6 optimistic first-sample deadline freeze, but is not a fix for the queued adaptive estimator. A setup failure stops setup-dependent steps; never launch conversion after a failed download.
3. **Complete source, never a legacy cache guess.** All expected 48 shards must match the pinned source index/revision and complete byte validation before conversion or reuse. Do not accept merely 48 arbitrary files or apparent sizes of preallocated downloads. Never reuse `ckpt-L40`/`ckpt-mtp`/Engram checkpoints made before 48/48 completion or a legacy success stamp. Prefer a fresh `REF_HOME` and valid source-aware conversion stamps; don't delete a live node's old cache to force success.
4. **Contain every step's descendants, including separate sessions.** The existing process-group-only timeout missed torchrun/rank sessions on run 6. Until si-engram's owned-step containment + idle-guard PR lands, this is a **launch blocker**, not an invitation to use `pkill`. The supervisor must stop each step's owned sessions/descendants on success, failure, timeout and cancellation, including background conversion, and confirm cleanup before proceeding. Never kill unrelated PIDs. Check that `nvidia-smi` succeeds with no compute applications and port 29500 is free before every GPU step. Query failure is not idle. Need tested containment across `setsid` and an external hard-stop strategy; no invented future `node-step.py` command is assumed here.
5. **Fail on nonzero or missing verdict.** Log both return code and verdict, and pull partial artifacts on all exits. The sole diagnostic exception is a completed top2 k5 launch with an explicit strict baseline-ID mismatch: retain its failure and analyze the complete validated trace, never relabel it PASS. An MPI/CUDA failure with a leftover result file is not that exception. No hidden reference conversion/acceptance background work beside timing.

Queued setup work belongs to si-engram (`/data/tmp/si-briefs/si-engram-run6-followups.md`): containment/idle, source-complete cache identity, early prerequisites, CUDA discovery and adaptive deadline. This PR does **not** implement those safeguards. It implements only the narrow table-directory routing portion of follow-up 6 plus conservative stage capacity checks; capability/resource preflight completeness remains open.

## Environment and inputs

After provisioning is separately authorized, from the clean repository root in bash:

```bash
set -euo pipefail
export TMPDIR=/workspace/tmp
mkdir -p "$TMPDIR"
export CUDA_HOME=/usr/local/cuda  # verify this node's actual nvcc 12.x first
"$CUDA_HOME/bin/nvcc" --version
source scripts/node-env.sh
export MODEL_DIR=/workspace
export REL=$MODEL_DIR/DeepSeek-V4.1-Flash-1017
export RANK_CACHE=$MODEL_DIR/rank-cache
export REF_HOME=$MODEL_DIR/ref-check-run7  # fresh; REL is never table-only SHM
export RUN=$(mktemp -d "$TMPDIR/run7.XXXXXX")
export SHM=/dev/shm/engram-L2-run7  # must not already exist
export NODE_T0=${NODE_T0:?original node boot epoch}
export NODE_SETUP_MIN=70 NODE_SETUP_MAX_MIN=70 DOWNLOAD_MIN_MBS=150
# Checkpoint/source validation and owned-step supervisor are prerequisites, not bypass switches.
for flag in "${!MPK_@}" "${!W4A8_@}"; do
  case "$flag" in
    MPK_NVSHMEM_INC|MPK_NVSHMEM_LIB|MPK_MPI_INC|MPK_MPI_LIB) ;;
    *) unset "$flag" ;;
  esac
done
export MPK_ALLREDUCE=oneshot MPK_MOE_LAYOUT=tp MPK_MOE_SPLIT_ACTIVE=1
export MPK_PREFILL_SKIP=0 W4A8_DROP_ENGRAM=1
# WIDTH unset: promoted shape-specific default, not global grid (draft-R4 differs).
# PREFILL_ROWS unset: fixed R6. PROFILE/CONF_CAP/AR experiments unset.
bash scripts/node-run3.sh --verify > "$RUN/plan.json"
```

After the cache phase, explicitly set `CACHE` to the exact revision directory containing `rank-0`..`rank-3`; verify no `rank-4`. Preserve `plan.json`, `SOURCE_REVISION`/git SHA, native stamp, config/index hashes, sanitized runtime flags, launch argv and prompt hashes. Each printed command runs separately under the approved supervisor with its own log/cap/pull; **the plan itself intentionally performs no execution**. `DSPARK_PROMPTS` labels the set in each throughput command; the direct launcher consumes the explicit frozen `--prompts` path, not the node wrapper's newest-run lookup.

`prompts` creates a fresh directory, retains `candidates.json` and manifest, writes agent/code/mixed JSON once. The agent set uses the existing 4096-ID filter and records actual membership; do not compare an old agent aggregate with a different surviving set. The mixed-ten selection refuses a missing required name. Both k values use `--out 256`, which allocates 256 beyond the **longest prompt in that set**; shorter prompts may decode more. Keep this extent identical within each k pair. Different sets have different context/output distributions, so report them separately. No seeded fallback. Every prompt ends in Assistant/think.

### Draft-row repeat and historical tau report

`skip-compare` keeps its 1-minute estimate / 2-minute cap: after the existing four exact-ID/full-histogram comparisons, it runs `scripts/run7-draft-rows.py` and retains `draft-rows-comparison.log`. No GPU phase is added and plan totals are unchanged. Set `RUN6_K5_RESULT` and `RUN6_PROMPTS` to the retained untraced run-6 world4/k5 result and its exact prompt file, either staged on the node or available after pulling all run-7 artifacts for CPU analysis. Missing inputs or unequal historical/current prompt IDs fail; do not silently regenerate or shrink the set. Check input compatibility before spending node time.

The CLI reports per-prompt and aggregate tau from integer decoded/pass counts; it does not pool identical repeats or treat the rounded run-6 3.276 as an exact constant. This is a historical comparison, **not an isolated causal effect of 0060**. Same-mode and skip-only equality is required even if tau does not improve. See [the check's provenance and limitations](reports/run7-draft-rows-check.md) and [the agent-edit horizon/history analysis](reports/run6-agent-edit-tau.md). No horizon-matched first-256 acceptance claim can be made from whole-run histograms or IDs alone.

### Optional matched-horizon acceptance diagnostic

The existing `top2-k5` mixed-ten launch also uses `--accept-window` to record exact first-256 decode pass boundaries; the R1 base and all six throughput headline launches do not. The existing `top2-compare` CPU step then runs `accept-window-compare.py`, requiring `RUN6_ACCEPT` (retained reference `accept.json`) and `RUN6_PROMPTS`. This reports hints/rename tau under the reference's **j+5<256** stop convention, plus first output mismatch/common-prefix length. Matching the horizon does not match generated histories or head precision, and the result is explicitly **unfused-target diagnostic tau**, not production-head throughput. See [capture contract and proof](reports/accept-window-capture.md).

No new phase or singleton load/compile run is added. Existing top2-k5 15-minute estimate / 25-minute cap and top2-compare 1/2 minutes remain unchanged; capture/analysis overhead is **unmeasured**, not assumed zero. Keep the diagnostic optional in deployment sequencing: if the capture PR is not merged before rental, use the earlier plan and report the unmatched-horizon caveat rather than blocking run7 or pretending whole histograms supply per-pass evidence. Missing/incomplete captured windows or historical inputs fail analysis; shorter/EOS-before256 outputs do not silently change the comparison horizon.

### Engram staging and reference routing

The printed `stage` action uses `stage_host_tables` with config filtered to layer 1 only, not the unfiltered `--stage` CLI that would stage both Engram layers. It requires a fresh verified tmpfs destination, checks free tmpfs bytes, `MemAvailable`, cgroup-v2 current/max and a conservative 320 GiB additional RAM reserve, then maps selected tables without CUDA registration and copies the tokenizer. It does not copy the source shard index. Missing/inaccessible resource readings fail closed. These are conservative local checks, not a reservation or complete machine-wide capability proof; recheck headroom before reference conversion.

The node probe runs on devices 0/1/2/3 after staging and has its own default 120-second budget. Pull its evidence even on failure. Keep `REL` pointing to the complete snapshot. `REF_ENGRAM_TABLE_DIR="$SHM"` affects **only MPK's host-table path** in `node-reference-check.sh`; source conversion and tokenization still use `REL`. An explicit invalid staging directory fails before setup/conversion, never falls back. CPU `--engram --paths-only` validates and prints those paths without running the model.

### Kernel table

Requires si-manifest's merged runner and its gate proof before deployment; this branch does not copy an unmerged runner. `node-run7-kernel-table.sh` generates only four selected world4/TP graph roots (R1/R5/R6 at real 2048 context), prepares/builds/runs/exports each on the node, one process on GPU 0, no torchrun/mpirun and no model weights. Standalone serial builds are not the compile-only dedup gate artifacts. Use the project's Python and CUDA12.8-capable toolchain. Prepared manifests contain absolute paths: do not relocate a desktop prepare directory and attempt to run it on the node.

Set `RUN7_PULL_COMMAND` to the operator's approved archive/pull command before starting; it receives `RUN7_PULL_PHASE` and `RUN7_PULL_GRAPHS` and must return success only once the complete mode artifacts are safely retained. The helper refuses a missing hook and stops after a failed pull. Its ERR trap **prints** an incomplete-output pull instruction; the owned-step supervisor/operator must perform that immediate failure pull (not automatic archival). Preserve manifests, graphs, binaries/build logs, raw TSV/stderr/environment files, samples/run JSON and exported tables; incomplete failure output is evidence, not a partial-table PASS. Alternative modes stay separate. The overlap scenario is synthetic routing, and active-W13 scalar pricing does not validate whole-model idle-work/path/queue predictions.

## CPU proof

```bash
.venv/bin/python -I scripts/node-run7-check.py
```

This checks the public plan/step parser, priority/budget arithmetic, shell syntax of emitted commands, synthetic per-set metrics, and explicit staged-reference routing/refusals. It does not prove H200 behavior, stage a real 101GB table, or authorize a live run.
