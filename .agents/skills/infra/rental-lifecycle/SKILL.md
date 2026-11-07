---
name: rental-lifecycle
description: "Use when a rented GPU box is about to be created, is running, or should already be gone. Decides whether to rent now, and which lifecycle question to answer next."
version: 1.0.0
---

# One rental, created and returned inside the turn that needs it

rental → one meter, started by `create`, stopped only by `destroy`
`stop` → GPU charge ends, disk charge continues ← MEASURED(700 GB disk, storage_cost 0.4539 $/day)
idle box → the only waste per-second billing permits
written pass criterion before `create` → the rental ends on a fact, not on a log to read
rental outliving the turn that created it → forbidden

## Route

price or card count unknown ? infra/offer-pricing : next
box created, no shell yet ? infra/node-reachability : next
weights must land before the bench ? infra/ingress-gate : next
collective latency will be quoted ? infra/fabric-topology : next
instance in the list may be someone else's ? infra/instance-ownership : next
work answered, or box cannot advance it ? infra/teardown-proof : stay
about to repeat a known-expensive error ? infra/rental-mistake-costs : stay

## Order inside one rental

1. criterion written, abort rule stated → `create`
2. shell reached (infra/node-reachability) → toolchain install as the first minutes
3. repo's own env check → a verdict line (`RESULT: TOKENS-8` / `RESULT: BUILD-FAIL`)
4. credit delta recorded → `destroy … -y` → absence confirmed (infra/teardown-proof)

build failure on the box → bills exactly like a good run ← MEASURED(four rentals in one night, one round each lost to `no cargo`, cmake 3.22, missing `libz3.so.4.16`, `graphviz`/`cuda-python`)
toolchain debugging → belongs on the laptop, where it costs nothing
two boxes at once → two meters, one debugging context

## Depth

per-second proof, the two-number ledger, attendance rules: `references/what-does-a-short-rental-cost.md`
