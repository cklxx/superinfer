# Counting tests in an agent PR, and reviewing several at once

## Run a pytest target as a path

`pytest superinfer` → dies in collection with `mainloop: caught unexpected SystemExit! / no tests ran`, because a module in the tree calls `sys.exit` at import ← MEASURED
reads as "the PR has no tests" while the same tests pass by the dozen under their own directory → give every count with the path that produced it
several agent PRs open ? review them as a set, worktree per PR, path-scoped run, stacked and duplicate PRs merged in order : a per-PR pass says nothing about the set
