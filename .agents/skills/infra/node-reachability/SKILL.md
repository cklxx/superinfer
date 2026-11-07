---
name: node-reachability
description: "Use when a freshly created GPU box refuses ssh, closes the connection, or answers a banner instead of a shell. Decides whether to wait, retry, or re-provision."
version: 1.0.0
---

# Every first-connect failure on a new box is boot, and the boot is billed

`Connection refused` in the first minutes → sshd not up yet; not a firewall, not a rejected key
`Connection closed by <ip> port 22` → the same boot window
`actual_status: running` → arrives before sshd listens; first connect fails on both routes, succeeds after ~**30 s** ← MEASURED
`status_msg: Download complete` on an 8-GPU node → image still landing, ssh refused for minutes, meter already running ← MEASURED
`"status": "new"` with an EMPTY `networks.v4` list → boot in progress, never a failed provision ← MEASURED(DO)

retry a bounded loop (~20 s apart) ? start work on the first success : never re-provision from an uncertain list
never report an IP or a running box you did not read from the provider API

## Readiness is the card count, not the status string

`ssh -o ConnectTimeout=15 <host> 'nvidia-smi -L | wc -l'` returning the count you paid for → the clock on your work starts here
`torch.cuda.device_count()` equals the paid count → a partly-initialised node hands you fewer
the first readiness poll belongs inside the budget, not after `scp` fails

## Depth

which host's key opens the box, the payload hop, and polling a long job:
`references/reaching-the-box-and-watching-the-job.md`
host-key and cloud-init failures that read as auth or firewall problems: `references/boot-window-failures-that-look-like-auth.md`
