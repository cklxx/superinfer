# Proving absence from a console, and the gate before the DELETE

## Verification without a token

console display is loaded once and not re-read → a box destroyed minutes ago still shows `Active` and `$1.990 / hour`, and reloading the tab is not the check ← MEASURED(DigitalOcean)
a destroyed droplet keeps its detail page, marked → the page rendering is not proof the box exists ← MEASURED
`This Droplet has been destroyed` plus a `Destroy <n> days ago` row under `Activity` → the portal's proof
`droplet.status: "archive"` = destroyed, `"active"` = live ← MEASURED(`/api/v1/droplets/<id>` with credentials)
a powered-off DO droplet keeps billing → only the destroy stops it ← EXTERNAL(provider docs)

## The gate before the DELETE

is there any measurement this box can still run ? run it : next
is every run directory's evidence fetched and hash-recorded ? next : fetch first
transfer in flight ? destroy only after it lands : destroy
a half-transferred file reads as truncated JSON, not as a missing file → verify the md5 on both sides, then destroy

destroying before the export → MEASURED: 0.228 ms of paired measurements destroyed unrun, plus ~10 min of idle billing (**$0.33**)
export failure → does not extend a hard budget; report missing evidence and end the session NOT-COMPLETE

teardown authorization → required; a prior instruction to destroy after verified export already supplies it, and does not need a second confirmation
unrelated resources disappearing, or an account-wide rate reaching zero → not required, not evidence
