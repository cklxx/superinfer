# Core coding standards

These rules bind every change to the core. Each rule names how it is enforced: a `scripts/gate.sh` check (the merge
gate refuses the merge), the merge script (`pr-merge.sh` refuses the PR), or the coordinator's merge review. A rule
with no enforcement is not a rule; add the check or delete the rule.

**The core** is:
- `superinfer/mpk/**`: the builders, wire, the Mirage adapter and runtime, and the CPU adapter;
- `superinfer/mpk/adapters/mirage/runtime/tasks/**`: the device task headers;
- `superinfer/mpk/adapters/mirage/runtime/include/**`: the persistent kernel;
- `scripts/mirage-native-patches/*.patch`: the native task registrations;
- `scripts/gate.sh`, `scripts/build-mirage-native.sh`, `scripts/node-*.sh`.

Every rule below comes from a defect that reached main or a node. The incident is named so the reason stays attached.

## C1. One commit, one PR, one owner per file

- Every change is one commit and one PR on `cklxx/superinfer`, merged by the coordinator through `pr-merge.sh` after
  a gate PASS on the merge result.
- Each core file has one owner at a time. Changing another worker's file needs that owner's review, named in the PR
  body (`Reviewed-by: <worker>`).
- **Enforced:** merge review.

## C2. Every MPK_* switch is registered and proven

- Every environment switch the core reads (`MPK_*`, `W4A8_*` read under `superinfer/mpk/`) has one entry in
  `superinfer/mpk/flags.py`. The entry gives:
  - the name;
  - the default;
  - the owner;
  - what it changes;
  - its off-identity: either `bit-identical` with the name of the check that proves it, or `changes output` with the
    reason.
- A new switch defaults to off unless its PR proves it bit-identical on the gate's plans.
- (#356: 0051's cap was off by default, but its router row count still changed the narrow draft part with the cap
  off.)
- **Enforced:** gate `flags`. A switch read in `superinfer/mpk/` with no registry entry fails the gate.

## C3. Everything the code generator can emit compiles in the gate

- The gate compiles to sm_90a, 0 CALLs in `worker_kernel`, on the native core built for the tree's patch series:
  - the 1386-op plan;
  - the DSpark k=5 step graph at world 1;
  - the DSpark k=5 step graph at world 4, oneshot.
- A PR that adds a code-generation branch (a switch, a row count, a world size, a batch > 1 path) lists in its body
  the `--compile-to` runs that take that branch, on and off, with their PASS lines.
- A SKIP is not a pass.
- (#356: the hc_post batch > 1 line emitted `));` twice, and the cap exchange used NVSHMEM at world 1. Neither branch
  was compiled by the gate.)
- **Enforced:**
  - gate `compile-sm90`, `compile-dspark-w1`, `compile-dspark-w4`;
  - merge review of the PR body's compile list.

## C4. A task's parameters keep their meaning

- A parameter of an existing task (`num_rows`, a stride, a count, a pointer) keeps its meaning.
- To bound work by live rows, add a separate live-count argument; never re-point a shape or stride argument at a
  runtime count.
- Changing what an existing parameter means needs the task owner's review (C1) and a device check of every caller.
- (#356: router topk's row count, which is also the stride of the [experts, rows] map the MoE reads, was pointed at
  `qo_indptr`.)
- **Enforced:** merge review. The PR body must state "no existing parameter changes meaning" or list the ones that do.

## C5. Device code stays inside its buffers

- Per-request indexing (`tokens[row * MAX + step + j]`, KV pages, slots) is bounded by `max_seq_length` and the
  request's own row, at the point of the read or write.
- A loop over committed or fed tokens is bounded by both the row count and the remaining sequence.
- NVSHMEM calls appear only under `USE_NVSHMEM`.
- (#357: EOS checked only the last accepted token; the spec-decode feed read past the request's row near max.)
- **Enforced:**
  - the EOS-STEP canary check;
  - world-1 compile (C3);
  - merge review.

## C6. Black-box proof that a mutant fails

- Every behaviour change ships a black-box check (a `*_check` module, a device harness, or a script printing
  `<NAME>: PASS|FAIL`) on public boundaries only (docs/reports/test-reduction.md).
- The PR body names a mutant of the change that the check catches.
- A check that cannot run off-node is listed as **not verified** with the node step that will run it.
- A device-free check joins the gate.
- **Enforced:** merge review; the gate for device-free checks.

## C7. Native builds are hermetic

- A native core is built with `build-mirage-native.sh` for the tree's exact patch series, in a `BUILD_ROOT` whose
  CMake cache points at that root.
- Never copy another `BUILD_ROOT`.
- Patch numbers are assigned by the coordinator; one patch per number; a patch applies clean on the series.
- (2026-10-28: a copied `BUILD_ROOT` built gates 87–91 in another worker's tree.)
- **Enforced:**
  - `build-mirage-native.sh` refuses a foreign CMake cache;
  - gate `compile-sm90` refuses a core whose stamp is not the tree's series.

## C8. Python style, ratcheted

- New core Python files pass `ruff check` and `ruff format --check` (config in pyproject.toml).
- In a changed file, the changed lines carry no `ruff check` finding and no `ruff format --diff` hunk.
- The core's total `ruff check` count never rises above `scripts/ruff-core-baseline.txt`.
- Whole-file cleanups and reformats are their own PRs, one file each, with the file owner's review, and they lower the
  baseline.
- Feature PRs never carry a reformat: it hides the real diff and makes parallel PRs on wire.py conflict.
- Kernel headers follow the style of the file they are in.
- **Enforced:** gate `ruff-core` (`RUFF-CORE: PASS <n> findings <= baseline <b>`, or FAIL naming file:line).

## C9. Modelling uses real context

- Step-time models, hop counts and per-kind tables use graphs registered with `--seq-len 2048` (or the run's real
  context) and the H200 per-kind table measured on current kernels.
- A number taken from an older kernel or a toy-context graph is labelled as such.
- (T9: the "1 attend_split per layer, 31.8 µs" premise came from a toy-context graph and the pre-mma kernel.)
- **Enforced:** merge review of PR bodies and reports.

## PR body template

`pr-merge.sh` refuses a core PR whose body lacks these five headings:

```
What:        the change, one paragraph
Switch:      MPK_* name, default, off-identity (C2), or "none"
Proof:       the exact PASS lines, including compile-to runs on and off (C3)
Mutant:      the mutant the check catches (C6)
Not verified: what needs a node, and which node step runs it
```
