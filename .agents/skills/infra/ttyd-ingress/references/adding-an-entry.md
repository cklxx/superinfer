# Adding a terminal entry without touching the existing units

## Adding an entry without touching the units

```bash
ttyd -p 7682 -b /si-iter -W tmux attach -t si-iter   # -W allows input; -c user:pass for auth
curl -sI http://<lan-ip>:7682/si-iter/ | head -1     # 200 = base path right; wrong -b gives 404
```

a bare `ttyd … tmux attach` with no `-b` → collides with whatever owns `/` on that port
new tmux windows appear in the web view with no restart → a second tmux window is the cheapest parallel-agent pane: no extra tunnel, port or nginx entry

