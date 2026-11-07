# Verifying the chain without the device, and what counts as fixed

## Verifying without the device

a headless browser cannot pass nginx basic auth on the WebSocket handshake → it reports `Press ⏎ to Reconnect` while a real browser works ← MEASURED
test the tunnel separately: a raw `GET /ws` carrying `Upgrade` plus `Authorization`, expect **101**
real evidence is the DOM, not a screenshot → `.xterm-rows > div` innerText shows the literal characters the server sent, separating a server-side transliteration from a font fallback

a file edit is not a fix, and a 200 is not a working page → report something fixed only from the layer the owner looks at
grepping the file you just wrote, or curling a status code → proves the edit landed and nothing more; this mix-up produced three 「已经好了」 replies that were still broken on his screen, which he names 「总是说了但是没做」 ← MEASURED
layer unobservable ? say which layer you did verify : do not claim the result

## The two nginx settings that produce a 500 and a stale page

- `/etc/nginx/.htpasswd-tmux` → owner `www-data`, mode 640; anything else answers **500** ← MEASURED
- `auth_basic` without `Cache-Control: no-store` → page edits stay invisible behind a cached 730 KB
  page and read as "still broken" ← MEASURED
