
## Removals log

- 2026-10-25 `tests/server/test_interface_freeze.py` — symbol and import snapshot, banned by rule "may not snapshot a
  symbol list". Its only live value was catching undeclared public names; the black-box route and engine contract tests
  catch the same break at a real entry point.
- 2026-10-25 `tests/server/test_group_tags.py` — asserted the presence of a tag string in source, not a behaviour.
