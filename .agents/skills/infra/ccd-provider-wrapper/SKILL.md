---
name: ccd-provider-wrapper
description: "Use when pointing Claude Code at a non-vendor Anthropic-shaped endpoint, or when a session's model banner is doubted. Decides how to prove which route a running session is on."
version: 1.0.0
---

# Look at `ANTHROPIC_BASE_URL` on the client process, not the banner: the pane still prints the previous model's name after the swap ← MEASURED

`~/.local/bin/ccd` sets `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL` and all four `*_DEFAULT_*_MODEL` vars, then `exec`s the real client.
Base URL carries the `/anthropic` suffix (`https://api.deepseek.com/anthropic`) ← MEASURED(verified against DeepSeek); the exact path is part of the route, not an example.
Setting all four `*_DEFAULT_*_MODEL` → stops the session switching back to a vendor model on its own.
Key read from the file that already holds it (`$HOME/.hermes/.env`) → no key in the wrapper.
Flash model only ? that is the working configuration : the pro model is refused on this route ← EXTERNAL(owner, 2026-11-08; falsifier: a `ccd` turn completing on the pro model id).

## Order of proof, cheapest first

1. `curl $ANTHROPIC_BASE_URL/v1/messages` with `x-api-key` and `anthropic-version: 2023-06-01` → `type: message`.
2. `ccd -p "Reply with exactly: ok"` → `ok`.
3. Only then swap it into a running session.

## Trap

The banner is the trap → after the swap the pane prints `Opus 5.5 · API Usage Billing`; that label comes from the client, not the endpoint ← MEASURED.
Confirm on the process: `ps eww -p <pid of the pane's client>` and read `ANTHROPIC_BASE_URL`, `ANTHROPIC_MODEL`, and that the token is set.

## Boundary

`curl` does not answer `type: message` → stop; do not swap the session on a route that has not answered.
Swap inside the pane → send `/exit`, wait for the shell prompt, start the wrapper with the same flags; starting it beside the pane loses the working directory.
A `ccd` turn completing on the pro model id → the route changed; re-read the process env, not the banner.

## Depth

quota reasoning and the slow-prefill misread: `references/why-swap-the-route.md`
