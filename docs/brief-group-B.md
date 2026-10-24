# superinfer worker brief — group B: text pipeline

Read `docs/brief-common.md` first. It carries the frozen-contract rules, the owner decisions, and
the report format. Your section of `docs/parallel-plan.md` is the authority on owned paths, items to
fill and must-not-touch.

## Your job

Implement every task `T-B*`: three chat encoders, three reasoning parsers, three tool-call parsers, `IncrementalDetokenizer`, `StopStringMatcher`, `TokenizerManager`. Golden token-id tests come from HF `chat_template` rendered by `transformers`; DeepSeek-V4.1 tokens are checked against the checked-in `deepseek-recipe` fixtures. No network at test time.

## Acceptance command (must exit 0 before you report)

`scripts/gate.sh && .venv/bin/pytest -q tests/server/text && ! grep -rn 'NotImplementedError("group B")' superinfer/`

## Notes that are yours alone

- Work only in your worktree. `git status` on the main checkout must stay clean.
- The stubs of other groups keep raising `NotImplementedError("group <other>")`. Do not fill them.
- If your acceptance command exposes a defect in the round-1 skeleton, fix it inside your owned
  paths and record it under item 7 of the report.
