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
macos-container-runtime ← root — Docker on this Mac is broken: which layer?
ttyd-ingress ← root — the web terminal is unreachable or stale: which hop?

## Boundaries

- Serving and kernel performance numbers are not in this tree. `fabric-topology` carries the
  interconnect fact and the per-fabric collective floor; what a design does with that floor does not
  live here.
- Balance panels and provider onboarding surfaces stay in the `system` category's own skills; this
  tree links to them rather than restating credentials and console layouts.
