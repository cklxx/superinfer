# The web terminal looks wrong: which layer, and the proof for each

Four distinct faults present as 「字体有问题」. They are in different layers and the fix for one does not touch
another.

## 1. The unit's `-t` flags win over the saved page

ttyd injects `-t fontSize/fontFamily/rendererType` into the page at serve time, so a value baked into the `-I`
copy is overridden. MEASURED: the page said `Menlo,ttySym,monospace`, the unit still said
`Menlo,Monaco,monospace`, and `getComputedStyle(.xterm-rows).fontFamily` returned the unit's value.

Edit the `-t` flags in the unit first. Only touch literals in `index.html` for a value the unit does not pass.
Prove it in the DOM: computed `font-family`, `document.fonts.check('12px ttySym')`, and
`[...document.fonts].map(f => f.family + ':' + f.status)`.

The ExecStart is a single-quoted `bash -c`, so a family name containing a space (`'Apple Symbols'`) breaks the
unit. Use quote-free stacks and let the browser fall back.

## 2. All unicode collapses to `_`, `L`, `-`

The tmux CLIENT runs over a non-login ssh with no UTF-8 locale, so tmux decides the terminal is not UTF-8 and
transliterates `⏺ ⎿ ✻ ⏵⏵` to ASCII. `tmux show-environment` does not show it; check with `ps -E` on the pane's
client. Fix by setting `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8` on the tmux client process, not on the app.

## 3. Symbols become colourful emoji

Every non-ASCII glyph must come from a font present ON THE VIEWING DEVICE. A phone has no Menlo, so the
desktop-ready stack falls through to Apple Color Emoji even though the Mac looks right. The fix is a webfont
inlined in the page, not a longer local stack.

Cover the whole symbol set the app emits — the agent spins through `✢ ✳ ✶ ✻ ✽`, prefixes tool lines with
`⏺`/`⎿`, and draws box borders. Read the live set off the pane before building.

Menlo has every star and box glyph but NOT `⏺`(U+23FA), `⏵`(U+23F5) or `⎿`(U+23BF) — remap those in the cmap to
Menlo's `●`(U+25CF), `▶`(U+25B6), `└`(U+2514). Ship as `scripts/make_tty_symbols.py` (Menlo subset → cmap remap
→ woff2 → base64, **~1.3 KB** MEASURED) inlined as `@font-face{font-family:ttySym;…}`.

Check coverage with `TTFont(path).getBestCmap()` before trusting any third-party symbol font:
NerdFontsSymbolsOnly has almost none of these codepoints. `pyftsubset` is often not on PATH — call
`python3 -m fontTools.subset`.

## 4. `rendererType:"webgl"` has no per-glyph fallback

The canvas/atlas renderer uses one font, so a missing glyph cannot come from the CSS stack. `"dom"` renders
spans and lets the browser fall back per character.

## Emoji vs text is a width question

In the page, measure through the terminal's own computed stack:
`c.font = '13px ' + getComputedStyle(document.querySelector('.xterm-rows')).fontFamily`, then
`c.measureText(ch).width`. One cell (**7.83 px** at Menlo 13 px, MEASURED) is a text glyph; roughly double is an
emoji glyph. Measure with `'13px ttySym'` ALONE to prove the phone case.

## Mouse, selection, copy

- `set -g mouse on` (off by default in tmux 3.4) makes status-bar windows clickable and the wheel scroll — and
  is also what steals right-click, because tmux binds `MouseDown3Pane` to a pane menu.
- `unbind -n MouseDown3Pane` returns plain right-click to the browser; `M-MouseDown3Pane` stays as the tmux menu.
- Drag = tmux copy-mode (with `set-clipboard on` the copy reaches the system clipboard via OSC52);
  Shift+drag = native browser selection.
- `set -g window-size largest` stops a narrow client shrinking the window for everyone. MEASURED:
  `window-size latest` plus a phone client squeezed the desktop view to ~42 columns.
