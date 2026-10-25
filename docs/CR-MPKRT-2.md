# CR-MPKRT-2 — Mirage stays inside a wall we own

Supersedes CR-MPKRT-1. The owner's reasoning: a pinned *dependency* still makes us hostage to upstream's wishes — when they
change or when the project moves on, we break, and MPK itself may be a short-lived bet. So the code comes into our tree, but
behind a wall we can lift out in one commit.

## The wall: one port, one adapter, nothing else

```
superinfer/mpk/port.py            Protocol + dataclasses. The only names our code may use:
                                  Plan, Runtime, PlanBuilder, RuntimeBinder, Metrics. No Mirage types leak here.
superinfer/mpk/adapters/mirage/   Everything from upstream, pinned. Imports mirage freely, exports only the port.
superinfer/mpk/adapters/cpu/       Same port, real torch maths on the CPU. No mocks anywhere: a mock hides exactly the
                                  bugs we are hunting, and the owner asked for it to be deleted outright.
superinfer/mpk/builders/          Our V4.1 graph builder. Knows the port, not Mirage.
```

Rules enforced by tests, not by intent:

1. `grep -rn "mirage" superinfer/ --include=*.py` outside `superinfer/mpk/adapters/` returns zero hits.
   One test, one assertion.
2. `port.py` contains no import of anything under `adapters/`.
3. Both adapters satisfy `port.Runtime`. There is no fake implementation: a stub that returns invented tokens proves
   nothing and is deleted on sight.
4. Deleting `superinfer/mpk/adapters/mirage/` must leave the tree importable and the fake path green. That is the "MPK was a
   short-term bet" exit, and it is a test, not a promise.

## Getting it in, reproducibly

- `third_party/mirage/` holds the pinned upstream tree (commit recorded in `PIN`), unmodified files plus our patches only.
- `patches/` holds numbered `NNNN-short-name.patch` files with a one-line reason each, applied in order by the build script.
  Rebasing onto a newer upstream is then mechanical: apply, fix, renumber.
- `scripts/build-mirage-vendor.sh` builds it and supports two modes: the pinned toolchain (CUDA 12.x, gcc 12–14, as
  `docker/Dockerfile` does) and a `--check-env` mode that refuses with the exact mismatch instead of failing mid-build.
  Both measured mismatches go in that check: CUDA 13.x (`dim3` redefined) and gcc 16 (`target_compile_features` abort).
- The build writes artefacts into `third_party/mirage/_native/lib/` and records their sha256 in `BUILD.lock`. A rebuild that
  changes a hash is a visible event.

## Compatibility, in order of preference

1. **Patch upstream minimally** — our patches touch the fewest lines; every patch names why.
2. **Behaviour flags, not forks** — if a change can be a flag we pass at build time, it is a flag, not a patch.
3. **Adapter-side shims** — when upstream's shape does not fit, adapt in `adapters/mirage/`, never in `builders/`.
4. **Last resort: replace the implementation** — the port makes this cheap, which is the point.

## Definition of done

- The four rules above each have a failing-if-violated test.
- `scripts/build-mirage-vendor.sh --check-env` names the two known mismatches and exits non-zero on this box.
- Deleting the mirage adapter leaves 100% of the portable tests green (marked `portable`).
