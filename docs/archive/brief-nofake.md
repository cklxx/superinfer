# Brief — delete the fake runtime, put a real CPU adapter in its place (worker NOFAKE)

Owner's instruction: 「不要有任何 fake 的代码，fake 代码可以完全删掉，没有意义，没有用。你可以用 CPU」.

The fake runtime is worse than useless: it returns invented tokens, keeps tests green that should be red, and hides the very
bugs we are hunting. Delete it. Where a device is absent, execute the same plan on the CPU with real torch maths — slower,
but true.

Deliver, on branch `no-fake`:

1. Delete `superinfer/mpk/adapters/fake/` (or wherever `FakeRuntime` lives) and every mention of it: the engine's
   `device="auto"` fallback, `bind.py`'s fake branch, `metrics()["runtime"] == "fake"`, `SUPERINFER_MPK_RUNTIME=fake`, any
   test that asserts a fake runtime, any doc line that says the fake path proves something.
2. Write `superinfer/mpk/adapters/cpu/` implementing the same port with real torch on CPU: embedding gather, rmsnorm,
   linear (matmul), silu+mul, router top-k with the config's scoring function, expert combine, and a paged attention that
   really attends over the pages it is given. No random numbers, no `if testing: return [...]`.
   For a 4-layer synthetic checkpoint this must produce stable, input-dependent token ids.
3. `MPKEngine` with no CUDA device uses the CPU adapter; with CUDA it uses the Mirage adapter. If neither can run, it refuses
   with one line naming what is missing. `metrics()["runtime"]` is `"cpu"` or `"mirage"`; the string `"fake"` no longer
   exists in the tree.
4. Tests, black box, at most four: the CPU adapter returns ids that change with the prompt and stay stable across two runs;
   a plan op the CPU adapter cannot execute raises with the op name; the engine refuses cleanly when neither adapter is
   available; `grep -rn "fake" superinfer/ --include=*.py` returns zero hits.

Acceptance:

```sh
grep -rni "fake" superinfer/ tests/ --include=*.py | wc -l        # 0
.venv/bin/python -m pytest -q tests                                # green
.venv/bin/python -m superinfer.server --engine mpk --model <synthetic 4-layer> --port 30001 &  # answers 200 with ids
```

Rules: deleting the fake is the point — do not rename it, do not keep it behind a flag. Do not weaken a test to hide the
loss; if a test only existed because of the fake, delete it and say so in the commit message. Branch `no-fake`, commit
small, do not push, do not merge.
