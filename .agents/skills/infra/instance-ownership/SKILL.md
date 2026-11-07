---
name: instance-ownership
description: "Use when an instance list on a shared provider account holds rows you did not create. Decides whether a box is ours to destroy."
version: 1.0.0
---

# On a shared account, a plausible orphan is someone's running job

the Vast account is a team account (`JS Team`) → other members' instances appear in the same list and refuse our key
a refused SSH key → NOT evidence the instance is abandoned
destroying a plausible-looking orphan → has already killed a colleague's job ← MEASURED

## The test, both halves required

ours ? label prefix `mpk-` AND a key that opens it : leave it alone and say whose it looks like
local proof: every rental writes `/data/tmp/<run>/id` (and `create.json` with `new_contract`, the same id)
`grep -l <instance-id> /data/tmp/*/id` finding nothing, plus a blank label → not ours; say so and move on

## Reading a row

print `id | label | gpus | $/h | duration | status`, cost from `dph_total x duration`
label → free text whoever rented it typed; stale or simply wrong ← MEASURED(a box labelled for four cards held eight)
`num_gpus` from `show instances --raw` → the only card count; label and count disagreeing changes the arithmetic by 2x
`actual_status: exited` → still listed, not computing; answering 「GPU 开着吗」 from the row's existence reports a stopped box as running

## Depth

why a falling team balance is not our spend, and what a team-context key cannot do:
`references/account-balance-and-key-context.md`
