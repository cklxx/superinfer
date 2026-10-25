# Brief — make Mirage's code ours, and cut the environment variables (worker MPKCOPY)

Two owner decisions, both hard:

1. 「不留第三方 要么就copy变成咱们自己的要么就不要」 — Mirage's code is needed at run time, so copy it into our package
   and treat it as our source. No `third_party/`, no runtime fetch, no path env var.
2. 「尽量删除所有的环境变量」 — replace env-var configuration with explicit constructor arguments and one config object.
   Keep only what is an external runtime fact.

Measured today:

- `third_party/mirage_mpk`: 2.2 MB, 112 `.cuh`, 22 `.py`. One consumer: `superinfer/engine/_mirage.py:44` (`VENDOR_ROOT`).
  Two builders hardcode task-header paths: `superinfer/mpk/builders/v41_moe.py:52-53`.
- Env vars read by `superinfer/`: 6 through `os.environ.get` — `CUDA_VISIBLE_DEVICES`, `DEVICE_OFFSET`,
  `DEEPINFER_SM90_EXPERT_DTYPE`, `SUPERINFER_LOG_LEVEL`, `SUPERINFER_MPK_MAX_BATCH_SIZE`, `SUPERINFER_PROFILE`.
  Ten `SUPERINFER_*` names exist in total, including `SUPERINFER_PREFIX_CACHE`, `SUPERINFER_PD_*`,
  `SUPERINFER_FORCE_UNFUSED_ATTENTION`, `SUPERINFER_LOG_FORMAT`, `SUPERINFER_WORKER_START_TIMEOUT_S`.

Do this:

**Part A — copy, do not vendor**

1. `git mv third_party/mirage_mpk/python/mirage/mpk superinfer/mpk/runtime/` and the task headers to
   `superinfer/mpk/runtime/tasks/`, keeping the upstream relative layout inside `runtime/` so a diff against upstream
   stays possible.
2. Give every copied file one header line, same wording in all files:
   `# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.`
   For `.cuh` files use `//` instead of `#`.
3. Write `NOTICE` at the repo root: origin URL, commit, licence, the files copied, and the sentence that this code is
   maintained as part of superinfer now.
4. Delete `third_party/` from git entirely, including `README.md`. Grep the whole tree for `third_party` and
   `mirage_mpk` and remove every hit (docs briefs stay as history; code and scripts must be clean).
5. `superinfer/engine/_mirage.py` imports from `superinfer.mpk.runtime`. No env var decides the path. One constant, one
   import.

**Part B — cut env vars**

6. Replace the ten `SUPERINFER_*` reads with fields on the objects that already exist: `ServerArgs` for serving,
   `MPKEngineConfig` for the engine, and one `LogSettings` object for logging. Defaults live in code, not in the
   environment.
7. Keep exactly two env vars: `CUDA_VISIBLE_DEVICES` and `DEVICE_OFFSET`, both external runtime facts set by the launcher.
   Leave `deepinfer/**` alone entirely — its `DEEPINFER_*` flag is the substrate's business.
8. Tests that used `monkeypatch.setenv("SUPERINFER_...")` now construct the object with the argument. Do not delete a
   case that proves a refusal; move it to the argument form.

Acceptance:

```sh
git ls-files third_party | wc -l                                     # 0
grep -rn "third_party\|mirage_mpk" --include='*.py' --include='*.sh' . | wc -l   # 0
grep -rhoE "SUPERINFER_[A-Z0-9_]+" --include='*.py' superinfer/ | sort -u | wc -l  # 0
.venv/bin/python -m pytest -q tests                                  # green
.venv/bin/python -m superinfer.mpk.builders.v41_moe --config tests/server/models/checkpoints/deepseek_v4_1/config.json --tokens 8 --print-plan
```

Rules: never re-add `third_party/`. Do not touch `deepinfer/`. Keep the black-box test policy. Branch `mpk-copy`.
Small commits, each naming what it decides. Do not push, do not merge.
