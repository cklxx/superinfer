---
name: rental-lifecycle
description: "Use when a rented GPU box is about to be created, is running, or should already be gone. Decides whether to rent now, and which lifecycle question to answer next."
version: 1.0.0
---

# Look at whether the box still exists: per-second billing refunded an 8.9-min H200 at $0.54 against $3.50 for a started hour, so an idle box is pure loss — there is no hour to use up ← MEASURED

Rental → one meter, opened by `create`, closed only by `destroy`.
`stop` → GPU charge ends, disk charge continues: 700 GB at $0.4539/GB-month = **$0.454/day** ← MEASURED.
Pass criterion written before `create` → the rental ends on a fact, not on a log to read.
Rental outliving the turn that created it → forbidden.

## Order inside one rental

1. Criterion and abort rule written → `create`.
2. Shell reached (infra/node-reachability) → toolchain install in the first minutes.
3. Repo's env check → one verdict line (`RESULT: TOKENS-8` / `RESULT: BUILD-FAIL`).
4. Credit delta recorded → `destroy … -y` → absence confirmed (infra/teardown-proof).

## Trap

`stop` reads as teardown → the row leaves the GPU list while the disk meter keeps running ← MEASURED.
"Keep it to use up the hour" → the hour was never charged; the remaining minutes are refunded ← MEASURED.
Build failure on the box → bills exactly like a good run ← MEASURED(four rentals in one night, one round each lost to `no cargo`, cmake 3.22, missing `libz3.so.4.16`, `graphviz`/`cuda-python`).

## Boundary

No pass criterion, or no abort rule → do not `create`.
Toolchain debugging → the laptop, where it costs nothing; on the box it is indistinguishable from a paid run.
Stated minute cap reached → `destroy -y` whatever is still running; a later re-rent resets the clock.
Two boxes at once → two meters, one debugging context; that is the line at which the plan is wrong.

## Route

price or card count unknown ? infra/offer-pricing : next
box created, no shell yet ? infra/node-reachability : next
weights must land before the bench ? infra/ingress-gate : next
collective latency will be quoted ? infra/fabric-topology : next
instance in the list may be someone else's ? infra/instance-ownership : next
work answered, or box cannot advance it ? infra/teardown-proof : stay
about to repeat a known-expensive error ? infra/rental-mistake-costs : stay

## Depth

per-second proof, the two-number ledger, attendance rules: `references/what-does-a-short-rental-cost.md`
