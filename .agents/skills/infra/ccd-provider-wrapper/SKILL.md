---
name: ccd-provider-wrapper
description: "Use when pointing Claude Code at a non-vendor Anthropic-shaped endpoint, or when a session's model banner is doubted. Decides how to prove which route a running session is on."
version: 1.0.0
---

# The wrapper is one file; the proof is the process, not the banner

`~/.local/bin/ccd` sets `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL` and all four `*_DEFAULT_*_MODEL` vars, then `exec`s the real client
base URL carries the `/anthropic` suffix (`https://api.deepseek.com/anthropic`) ← MEASURED(verified against DeepSeek)
setting all four `*_DEFAULT_*_MODEL` → stops the session switching back to a vendor model on its own
key read from the file that already holds it (`$HOME/.hermes/.env`) → no key in the wrapper

flash model only ? that is the working configuration : the pro model is refused on this route ← EXTERNAL(owner, 2026-11-08; falsifier: a `ccd` turn completing on the pro model id)

## Order of proof, cheapest first

1. `curl $ANTHROPIC_BASE_URL/v1/messages` with `x-api-key` and `anthropic-version: 2023-06-01` → `type: message`
2. `ccd -p "Reply with exactly: ok"` → `ok`
3. only then swap it into a running session

## The banner is not evidence

after the swap the pane still prints the previous model's name (`Opus 5.5 · API Usage Billing`) → that label comes from the client, not the endpoint ← MEASURED
confirm on the process: `ps eww -p <pid of the pane's client>` and read `ANTHROPIC_BASE_URL`, `ANTHROPIC_MODEL`, and that the token is set
swap inside the pane ? send `/exit`, wait for the shell prompt, start the wrapper with the same flags : starting it beside the pane loses the working directory

## Depth

quota reasoning and the slow-prefill misread: `references/why-swap-the-route.md`
