# Pushing from a host with no GitHub key, and sending remote work through fish

## From the Mac, which has no GitHub key

`git@github.com: Permission denied (publickey)` → expected here; `gh repo clone cklxx/superinfer` plus `gh auth setup-git` is the pair that works ← MEASURED
`Error in the HTTP2 framing layer` on a big tree → `git config http.version HTTP/1.1` in the repo, then retry ← MEASURED
a push answering `Empty reply from server` → succeeds on the second or third attempt; retry before reporting a network failure ← MEASURED

## Remote work is sent as a quoted heredoc

the login shell on the Linux box is fish → `ssh host 'bash -lc "…"'` is re-parsed before bash sees it and dies as `fish: $" 在 fish 中不是有效变量` or `fish: 预期 a string，但找到 a redirection` ← MEASURED
the same command fails differently depending on which quote it trips over → reads like a dozen unrelated bugs
the form that survives `$(…)`, backticks, `#{…}` tmux formats, embedded quotes and SQL:

```bash
ssh cachyos 'bash -s' <<'SCRIPT'
…body verbatim…
SCRIPT
```

reach for it the moment the body contains `$`, a quote, or a tmux format string
