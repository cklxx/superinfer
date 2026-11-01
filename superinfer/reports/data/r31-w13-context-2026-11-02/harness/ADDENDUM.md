# Pre-H200 addendum — 2026-11-02

This addendum supersedes the resource assumption and part-A admission in the
unchanged frozen README / SHARED-SPEC v1. No H200 run31 data has been seen.
Both [7,11] µs predictions and the 18/20 denominator remain frozen.

## Part A deliberately cannot admit this family

The local SM89 plumbing run retained 80 replays, but 10 D1 shared traces report
W13 CUPTI start 8–22 µs before the preceding route-weight producer ends on the
same CUDA stream. The launch wrapper enables programmatic serialization only
on major>=9; PDL is not an established explanation. The source is unresolved.
The exported records are Chrome `cat=kernel, ph=X` activities, not CPU graph
launch rows; exact kernel names are calibrated. Full traces retain provenance.

Same-replay duration/span cross-check (local diagnostics, NOT H200 estimates):
D1 pair08 shared 167.945/141.664 µs; pair18 379.290/324.640;
pair07 82.534/80.416. These duration differences do not align the clock epochs
or establish the relative position of route producer and Humming. The W13/W2
banks have no producer/shared timestamps, so cannot prove that gate.

**R31-SHARED is INVALID by design**, even if a future H200 trace looks ordered.
The shared probe's raw diagnostic collection is retained for local validation,
but the production launcher **skips A** and emits `INVALID/BLOCKED` without
spending H200 time on it. `timestamp_source_verified`
defaults false and no runtime override is provided. No family admission or S7
falsification is allowed. Same-stream producer/ring overlap also rejects a sample.
The coordinator allowed shipping B alone rather than adding perturbing stamps.
A no-op wrapper would bracket Humming plus launch gaps, not prove Humming itself
live; no wrapper/kernel change is included. A future separate experiment is needed.
The launcher returns nonzero for this deliberate A INVALID; inspect B's independent
VERDICT/result rather than treating the aggregate code as a successful A result.

Part B retains all three arms and its frozen classifications. Its final route
producers must be unambiguous, same process as W13, and ordered before W13;
CUDA graph fork scheduling may assign the routed branch to a different physical
stream from the pre-fork producers, so equal physical stream IDs are not required.
Local run3 caught this overstrict identity check; it was removed without weakening
the timestamp-order check. Impossible ordering fails closed rather than filtering
away the offending row.
Part B's co-running classification remains a CUPTI diagnostic, not an independent
common-clock confirmation of the shared-overlap mechanism. The graph-tail and
matched-input-clamp caveats still apply.

## Instrumented resources, not unstamped resources

CPU-only compile of the exact bundled stream.cu, SI_STAMPS, stages8/7, minB2:
SM90a W13<int,8> and W13<long,8> both use **92 registers/thread**, stack0/local0.
This replaces the README's unstamped87/88 gate. It is NOT a performance result.
`resource-reference/` retains the binary, build command and cuobjdump output.
Reference .so SHA256:
`5ab98935e927b9d061820abce672910efb36fdb2bd5da0a3e268c0c4d301105a`.
The node separately retains its actual binary, object, build commands, hash and
cuobjdump resources before any measurement; path-sensitive binary hashes need
not equal across build directories.

For SM90 occupancy, 92 registers/thread rounds by 256-register warp allocation
to96/thread: 24576 registers per256-thread CTA. Shared Humming's96*640=61440
registers leaves4096 of65536, less than24576. Its intended152576 shared bytes
plus ring102960 exceeds233472 bytes/SM. Thus those two specific CTAs cannot
co-reside on one SM under either resource limit. A132-CTA grid alone still does
not prove simultaneous residency on every SM. Stamps can change occupancy and
scheduling: a stamped result is not an unstamped serving confirmation.

Ring expected CUPTI total shared memory is102960 (21040 user static +81920
dynamic). cuobjdump SM90 reports22064 static including1024 architecture-reserved
bytes; this is not substituted into the Chrome user-allocation total. Unexpected
trace attributes fail the resource check; no observed resource is filled in from
these intentions. Shared expected grid132/block640/registers96/total152576 remains
from frozen spec v1. Local SM89 stages5/5 resources are not H200 acceptance.

## Validation scope

CPU dry run covers parser/grades/deadlines/raw manifests; final local4070 run
checks execution/retention only. Desktop contention is permitted locally and
recorded, never used to estimate H200 timings or budgets. No rental, instance
action, serving change, model evaluation, or e2e speed measurement is included.
