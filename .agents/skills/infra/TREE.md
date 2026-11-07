# infra — rent a box, drive the agents on it, give it back

`<node> ← <parent> — <the one question it answers>`

rental-lifecycle ← root — when may a box exist, and which lifecycle question comes next?
offer-pricing ← rental-lifecycle — which offer, and what will the bill actually be?
node-reachability ← rental-lifecycle — the new box refuses ssh: wait, retry, or re-provision?
ingress-gate ← rental-lifecycle — can this host feed the disk fast enough for the run to happen?
instance-ownership ← rental-lifecycle — is this row in the shared account ours to destroy?
teardown-proof ← rental-lifecycle — what proves the box is gone and the meter stopped?
rental-mistake-costs ← rental-lifecycle — which failure do I guard against first, by what it has cost?
fabric-topology ← rental-lifecycle — SXM or NVL: can the box carry the collective the design assumes?

agent-driving ← root — how do I send work to another agent's pane and read its answer?
agent-liveness ← agent-driving — is that session working, waiting, or stalled?
ccd-provider-wrapper ← agent-driving — which model route is this session really on?

git-dual-remote ← root — what proves the work is pushed to both remotes, and on main?
pr-discipline ← git-dual-remote — what must hold before this work becomes a PR, and who signs for it?
macos-container-runtime ← root — Docker on this Mac is broken: which layer?
ttyd-ingress ← root — the web terminal is unreachable or stale: which hop?

## Boundaries

- Serving and kernel performance numbers are not in this tree. `fabric-topology` carries the
  interconnect fact and the per-fabric collective floor; what a design does with that floor does not
  live here.
- Provider console layouts, balance panels and credential onboarding are out of scope. The nodes here
  carry only the fields a rental decision reads (`credit`, `num_gpus`, `dph_total`, `actual_status`)
  and name the command that produced each.
- `pr-discipline` defers to the repo's own `AGENTS.md` for contribution policy and restates only the
  clauses that change what an agent may do.
