# Which machine can ssh in, and how to poll a long job

## The key lives on one machine

the provider accepts the ssh key of the machine that created the instance → another host on the same LAN answers `Permission denied (publickey)` on the same host and port ← MEASURED
hop the payload through the machine that has the key ? two extra `scp` calls : do not repair the second host's key
MEASURED cost of the hop: a 16 MB tree into `/workspace` in seconds
no account key at all → `vastai attach ssh <id> "$(cat ~/.ssh/id_ed25519.pub)"` per instance ← MEASURED(2026-11-07)

routes, both verified ← MEASURED(2026-10-24): `--direct` gives `public_ipaddr` + `ports["22/tcp"][0]["HostPort"]`; the proxy is `ssh_host`:`ssh_port` (`ssh3.vast.ai:25110`)

## Long jobs

`nohup … < /dev/null &` → otherwise the ssh session stays attached ← MEASURED(2026-11-07)
poll with `ssh <host> 'ps -eo args | grep -q "[e]tx.tools.gpu_jobs"'` → never with foreground sleeps
`pgrep` for that check → the devcloud image does not ship it; the ssh returns non-zero and the poller exits on a false "runner gone" ← MEASURED(2026-10-10, 27 s into a healthy session)
bracket the first character → an unbracketed pattern matches the poller's own ssh command line
