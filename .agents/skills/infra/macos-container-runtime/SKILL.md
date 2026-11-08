---
name: macos-container-runtime
description: "Use when Docker on this Mac has no socket, a cask install vanished, or a pull answers Bad Gateway. Decides which layer is actually broken."
version: 1.0.0
---

# Look for `~/.orbstack/run/docker.sock`, not the app window: `open -a OrbStack` leaves it absent and prints `dial unix …: no such file or directory` ← MEASURED

The container runtime on this Mac is OrbStack, never Docker Desktop ← the owner's standing choice for sandbox work.
`~/.orbstack/bin/orb start` → creates `~/.orbstack` and the VM; this is the command that starts the service.
`open -a <App>` proves nothing about the service that app provides.

## Trap

The app being "launched" reads as the service being up → the socket is the only evidence, and `open -a OrbStack` leaves it absent ← MEASURED.
`~/.orbstack` absent → `orb version` misreports; the directory exists only after first run.
A Sparkle updater running with `~/.orbstack/run/.update-pending` present → the socket stays absent while the app looks launched ← MEASURED.

## Boundary

Brew `docker` CLI looks for buildx/compose under `/opt/homebrew/lib/docker/cli-plugins` → add `"cliPluginsExtraDirs": ["/opt/homebrew/lib/docker/cli-plugins"]` to `~/.docker/config.json`.
`Bad Gateway` on a pull → the runtime inherited a broken macOS proxy, not the registry: `orbctl config set network_proxy none`, restart OrbStack, re-pull ← MEASURED.
`~/.orbstack` is several GiB and LIVE while OrbStack is installed → never delete it to "reinstall"; that destroys containers in use ← MEASURED.

## Depth

the DMG install route, the proxy fault behind `Bad Gateway`, and which host owns a tmux server: `references/installing-orbstack-and-the-proxy-fault.md`
