---
name: teardown-proof
description: "Use when reporting that a rented box is gone and the meter stopped. Decides what counts as proof of absence."
version: 1.0.0
---

# A destroy that printed is not a destroy that happened

`destroy instance <id>` without `-y` → prompts, reads no answer on a non-tty, prints `Aborted.`, keeps billing ← MEASURED
the output still reads like an action → a scripted teardown without `-y` leaves the instance running
`destroy instance <id> -y` → `destroying instance <id>.`
proof is the next read: `show instances` answering `No instances found.` / `Total: 0 instances`
a small charge can post after `destroy` (minute boundary plus hourly disk) → compare the balance twice before reporting the meter stopped

## The three claims, kept apart

box absent from an authenticated inventory → absent at that observation time
absence → says nothing about charges, capacity rollback, or cause
cause → comes from the provider's activity/billing record, read separately

## Depth

console/API absence checks and the pre-delete gate: `references/portal-and-api-absence-checks.md`
