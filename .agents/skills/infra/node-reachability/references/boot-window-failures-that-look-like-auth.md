# Host keys, cloud-init banners, and the rsync that dies inside the boot window

## The failures that look like auth and are not

reused IP on a re-imaged box → `Host key verification failed`; `ssh-keygen -R <ip>`, then connect
`Please wait while we get your droplet ready...` with no shell → cloud-init, not a rejected key; poll `echo READY` every ~45 s and push only on READY ← MEASURED(devcloud)
rsync started inside that window → dies `rsync: error: unexpected tag 25 (0x20746961), len <n>` — a corrupted stream from an sshd still serving the banner, NOT a version incompatibility ← MEASURED
macOS openrsync (protocol 29) against the box's rsync 3.2.7 (protocol 31) → both plain `-az` and `--from0 --files-from` succeed after READY → re-run the same push, do not debug flags
a missing file minutes after READY → `/opt/rocm/.info/version` appeared only later; re-read before diagnosing the job ← MEASURED

