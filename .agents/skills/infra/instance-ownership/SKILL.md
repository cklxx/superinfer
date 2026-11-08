---
name: instance-ownership
description: "Use when an instance list on a shared provider account holds rows you did not create. Decides whether a box is ours to destroy."
version: 1.0.0
---

# Look for the instance id under `/data/tmp/*/id` and the `mpk-` label: both make it ours — a refused key alone has already killed a colleague's job ← MEASURED

The Vast account is a team account (`JS Team`) → other members' instances appear in the same list and refuse our key.
A refused SSH key → NOT evidence the instance is abandoned.
Every rental writes `/data/tmp/<run>/id` (and `create.json` with `new_contract`, the same id) → the local proof.
Ours ? label prefix `mpk-` AND a key that opens it : leave it alone and say whose it looks like.
Print `id | label | gpus | $/h | duration | status`, cost from `dph_total x duration`.

## Trap

The label looks like ownership → free text, stale or wrong: a box labelled for four cards held eight, and `num_gpus` from `show instances --raw` is the only card count — the disagreement changes the arithmetic by 2x ← MEASURED.
`actual_status: exited` → still listed, not computing; answering 「GPU 开着吗」 from the row's existence reports a stopped box as running.
`grep -l <instance-id> /data/tmp/*/id` finding nothing, plus a blank label → not ours; say so and move on.

## Boundary

Either half alone → stop: no local id hit and no `mpk-` label means never destroy; a hit with a key that does not open it means read ownership, do not force.
A falling team balance is not evidence of our spend; attribute only the labelled window.

## Depth

why a falling team balance is not our spend, and what a team-context key cannot do: `references/account-balance-and-key-context.md`
