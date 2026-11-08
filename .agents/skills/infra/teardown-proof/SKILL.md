---
name: teardown-proof
description: "Use when reporting that a rented box is gone and the meter stopped. Decides what counts as proof of absence."
version: 1.0.0
---

# Look at the next authenticated inventory read, not the destroy output: `destroy` without `-y` prints `Aborted.` and keeps billing ← MEASURED

Proof is the next read: `show instances` answering `No instances found.` / `Total: 0 instances`.
A small charge can post after `destroy` (minute boundary plus hourly disk) → compare the balance twice before reporting the meter stopped.
Box absent from an authenticated inventory → absent at that observation time.
Absence → says nothing about charges, capacity rollback, or cause; cause comes from the provider's activity/billing record, read separately.

## Trap

`destroying instance <id>.` reads like an action → a scripted teardown without `-y` prompts, reads no answer on a non-tty, prints `Aborted.`, and leaves the instance running ← MEASURED.
A console tab still showing `Active` looks like a live box → the display is loaded once and not re-read; reload is not the check ← MEASURED(DigitalOcean).
A destroyed droplet keeps its detail page → the page rendering is not proof the box exists ← MEASURED(DigitalOcean).

## Boundary

Destroy before export → 0.228 ms of paired measurements lost plus ~**$0.33** idle ← MEASURED; the gate before DELETE:
- any measurement this box can still run ? run it : next
- every run directory's evidence fetched and hash-recorded ? next : fetch first
- transfer in flight ? destroy only after it lands : destroy
A half-transferred file reads as truncated JSON, not as a missing file → verify the md5 on both sides, then destroy.
Export failure → does not extend a hard budget; report missing evidence and end the session NOT-COMPLETE.

## Depth

console/API absence checks and the pre-delete gate: `references/portal-and-api-absence-checks.md`
