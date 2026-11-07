---
name: macos-container-runtime
description: "Use when Docker on this Mac has no socket, a cask install vanished, or a pull answers Bad Gateway. Decides which layer is actually broken."
version: 1.0.0
---

# The runtime here is OrbStack, and launching the app is not starting the service

the container runtime on this Mac is OrbStack, never Docker Desktop ← the owner's standing choice for sandbox work
`open -a OrbStack` → leaves the Docker socket absent (`dial unix ~/.orbstack/run/docker.sock: no such file or directory`) ← MEASURED
`~/.orbstack/bin/orb start` → creates `~/.orbstack` and the VM; this is the command that starts the service
`open -a <App>` proves nothing about the service that app provides

## Three traps

brew `docker` CLI looks for buildx/compose under `/opt/homebrew/lib/docker/cli-plugins` → add `"cliPluginsExtraDirs": ["/opt/homebrew/lib/docker/cli-plugins"]` to `~/.docker/config.json`
`~/.orbstack` absent → `orb version` misreports; the directory exists only after first run
`orbctl` lives at `/Applications/OrbStack.app/Contents/MacOS/bin/orbctl` until first run creates `~/.orbstack`

## Depth

the DMG install route, the proxy fault behind `Bad Gateway`, and which host owns a tmux server: `references/installing-orbstack-and-the-proxy-fault.md`
