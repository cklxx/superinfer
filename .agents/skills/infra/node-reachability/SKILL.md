---
name: node-reachability
description: "Use when a freshly created GPU box refuses ssh, closes the connection, or answers a banner instead of a shell. Decides whether to wait, retry, or re-provision."
version: 1.0.0
---

# Look at minutes since `create`: inside the boot window every first-connect failure is sshd not up yet, and the box answers after ~30 s — re-provisioning pays twice for the same boot ← MEASURED

`Connection refused` in the first minutes → sshd not up; not a firewall, not a rejected key.
`Connection closed by <ip> port 22` → the same boot window.
`actual_status: running` → arrives before sshd listens; first connect fails on both routes, succeeds after ~**30 s** ← MEASURED.
`status_msg: Download complete` on an 8-GPU node → image still landing, ssh refused for minutes, meter already running ← MEASURED.
`"status": "new"` with an empty `networks.v4` list → boot in progress, never a failed provision ← MEASURED(DO).
Retry in a bounded loop (~20 s apart) → start work on the first success; never re-provision from an uncertain list.

## Trap

`actual_status: running` reads as ready → the meter runs while sshd does not, and the first connect fails for ~30 s ← MEASURED.
`Host key verification failed` after a re-image → the IP is reused, not the key rejected: `ssh-keygen -R <ip>` ← MEASURED.
An rsync started inside the boot window → `unexpected tag 25`; the stream is corrupt, the flags are fine ← MEASURED.

## Boundary

Readiness is the card count, not the status string: `ssh -o ConnectTimeout=15 <host> 'nvidia-smi -L | wc -l'` must return the count you paid for.
Fewer cards than paid → stop; a partly-initialised node hands you fewer (`torch.cuda.device_count()`), and the first poll belongs inside the budget, not after `scp` fails.
Never report an IP or a running box you did not read from the provider API.

## Depth

which host's key opens the box, the payload hop, and polling a long job: `references/reaching-the-box-and-watching-the-job.md`
host-key and cloud-init failures that read as auth or firewall problems: `references/boot-window-failures-that-look-like-auth.md`
