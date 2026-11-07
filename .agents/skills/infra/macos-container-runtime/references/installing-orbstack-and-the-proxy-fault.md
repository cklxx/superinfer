# Installing OrbStack when the cask rolls itself back, and the Bad Gateway pull

## A cask whose postflight waits for GUI onboarding rolls its own install back

`brew install --cask orbstack` → prints `Moving App ... /Applications/OrbStack.app` and `Purging files`; the app is gone and `/Applications` looks untouched ← MEASURED
install from the cached DMG instead:

```bash
D=$(ls ~/Library/Caches/Homebrew/downloads/*OrbStack*.dmg | head -1)
hdiutil attach -quiet "$D"
cp -R "/Volumes/Install OrbStack v<ver>/OrbStack.app" /Applications/
hdiutil detach -quiet "/Volumes/Install OrbStack v<ver>"
xattr -dr com.apple.quarantine /Applications/OrbStack.app
```

a Sparkle updater running with `~/.orbstack/run/.update-pending` present → the socket stays absent while the app looks launched ← MEASURED

## `Bad Gateway` on a pull is the proxy, not the registry

the runtime inherits a broken macOS proxy → pulls fail with `Bad Gateway`, and the mirror list is not the cause ← MEASURED
`orbctl config set network_proxy none`, restart OrbStack, re-pull → the mirrors in `~/.orbstack/config/docker.json` stay useful afterwards

`~/.orbstack` is several GiB and LIVE while OrbStack is installed → deleting it destroys containers in use ← MEASURED

## Which host owns a tmux server

a tmux server belongs to one host → on the Mac the process may be a CLIENT (`orb -m spawn -u ckl tmux attach`), so a window created on the Mac never appears in the VM's view
decide by parent process before debugging anything visual: `ps -ax -o pid,ppid,command | grep -E '[t]mux (new-session|-d|attach)|[o]rb -m'`
the pane pid's tree lives on the server's host → if `orb -m spawn -u ckl ps -o command= -p <pid>` answers and the host answers nothing, the server is in the VM
a host-side server attached by a host-side ttyd → the only combination that shows host processes (infra/ttyd-ingress)
