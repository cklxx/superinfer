---
name: ttyd-ingress
description: "Use when the web terminal is unreachable, unwritable, 404s, or shows a stale page. Decides which hop in the ttyd / frp / nginx chain is broken."
version: 1.0.0
---

# Four hops, each with its own failure signature

| hop | where | failure it produces |
|---|---|---|
| ttyd unit | cachyos user systemd: `ttyd-flora` :7682 (`-b /spawn`), `ttyd-mac-root` :7683 | 404 on a wrong `-b`; read-only view without `-W` |
| frpc | `~/.config/frp/frpc.toml`, remotePort 7101 (spawn) / 7103 (Mac root) | nothing reaches the proxy |
| frps | tx 152.136.32.119, `allowPorts 7100-7200` | a port outside the range is silently unroutable |
| nginx | tx `/etc/nginx/sites-enabled/tmux-flora`: `/` → 7103, `/spawn/` → 7101 | 500 on a wrong htpasswd mode |

`/etc/nginx/.htpasswd-tmux` → owner `www-data`, mode 640, else **500** ← MEASURED
`auth_basic` plus `Cache-Control: no-store` → without `no-store`, page edits stay invisible behind a cached 730 KB page and read as "still broken" ← MEASURED

## The ssh target needs absolute paths

the ssh target is a non-login shell whose PATH has neither `tmux` nor `orb` → the process exits 127 and the page stays blank ← MEASURED
root target: `ssh -tt flora "env -u TMUX LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 /opt/homebrew/bin/tmux attach -t si-iter"`
spawn target: `ssh -tt flora "env -u TMUX /usr/local/bin/orb -m spawn -u ckl tmux attach -t supervisor"`
which host owns the server → infra/macos-container-runtime

## Depth

the glyph, locale and renderer bugs that look like font problems: `references/rendering-faults.md`
WebSocket/auth checks, DOM evidence, and the layer rule: `references/verifying-the-chain.md`
adding a new base path or a parallel agent pane: `references/adding-an-entry.md`
