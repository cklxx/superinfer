# Proving the meter's granularity, and reporting spend the owner can audit

## Prove per-second billing from the account, not the price page

1. record credit; 2. run the session; 3. record credit; 4. compare the delta with
`elapsed_seconds / 3600 * hourly_rate`.

- MEASURED: an 8.9-minute H200 instance moved credit 154.40 → 153.86, i.e. **$0.54**, against
  `8.9/60 x 3.4967 = $0.52` and against the **$3.50** a started-hour tariff would have taken.
- MEASURED: a 4-minute GTX 1070 test cost **$0.0013** (54.4037 → 54.4024).
- MEASURED: a 1xRTX 4090 single-GPU check cost **$0.30** (run markov-device-2026-11-07).

Consequence: never keep a box alive "to use up the hour". The remaining minutes are refunded.

`dph_total` splits into GPU plus disk — MEASURED on an H200: `dph_total 3.4967` = `dph_base 3.4211`
plus storage quoted per GB-month (`0.4539`/GB-month, 120 GB ~ `$0.0756/h`).

The `duration` field of `show instance --raw` is NOT wall-clock uptime: it resets on a restart or a
status change. Compute elapsed from your own timestamps; when the field and the balance disagree,
the balance is the invoice.

## Two numbers, two jobs

When the owner reasons in hours (「20 分钟按一小时算吧」):

- the **ledger** charges a whole hour per session, because it exists to stop a session growing silently;
- the **meter** is what the invoice says, and it is what you report as spend.

One line each — rate, elapsed, accrued, balance — not a single derived figure. State the GPU/disk split.

## Keep the disk, or re-download?

- Keeping a 700 GB disk: **$0.454/day**, ~**$13.6/month** ← MEASURED(`storage_cost`)
- One re-download of a 476 GiB snapshot: ~**$3** on a fast host (539 s) and ~**$22** at 121 MB/s
  (65 min) ← MEASURED
- Break-even: ~**7 days** against a fast re-download, ~**49 days** against a slow one ← MODEL(the two above)

A kept disk belongs to that instance on that host; `start` returns the same machine and the same card
count. It cannot be attached to a different GPU or count. The cross-host routes are a container
snapshot (`take snapshot --repo`), a network volume (`search network-volumes --raw 'disk_space > 400'`
returned **0 offers** ← MEASURED, so it cannot be the plan's first step), or object storage
(`cloud copy`), after which infra/ingress-gate applies again.

A release-width fixture on the box's own disk is not a reason to keep it alive: 57.7 GiB written in
29 s ← MEASURED. Destroy, fix, re-rent.
