# Brief — stop keeping Mirage's tree in our repository (worker DROPVENDOR)

Owner decision: 「我们不要留他们的仓库」. Upstream Mirage code must not live in this git repository. It is still needed
at run time, so fetch it on demand into a cache directory outside the repo and point the engine at it.

Today, measured: `third_party/mirage_mpk` is 2.2 MB, 112 `.cuh` files, 22 python files, pinned to
`mirage-project/mirage` branch `mpk`, commit `63af900000d8928a885f7af7889a3448621e18a9`.
`superinfer/engine/_mirage.py:44` hardcodes `VENDOR_ROOT = <repo>/third_party/mirage_mpk`, and
`superinfer/mpk/builders/v41_moe.py:52-53` hardcodes task-header paths under that tree.

Do this:

1. `scripts/fetch-mirage.sh`
   - `--dest DIR` (default `${SUPERINFER_MIRAGE_ROOT:-$HOME/.cache/superinfer/mirage-mpk}`), `--pin <sha>` (default the sha above).
   - Shallow clone the `mpk` branch, check out the pin, verify `git rev-parse HEAD` equals the pin; if it differs, exit 3 with both hashes printed.
   - Materialise only what we execute: `python/mirage/mpk/**`, `python/mirage/utils/**`, `include/mirage/**`, `LICENSE`, and a `PIN` file holding commit, date, and origin URL. Nothing else.
   - Idempotent: a second run with the same pin and a valid `PIN` exits 0 without network.
   - Honour `HTTPS_PROXY` if set; print the destination path as the last line.

2. `superinfer/engine/_mirage.py`: drop the hardcoded path. Resolve the root in this order: env
   `SUPERINFER_MIRAGE_ROOT`, then `$HOME/.cache/superinfer/mirage-mpk`, then fail with one line naming the
   command to run (`bash scripts/fetch-mirage.sh`). Keep the rest of the backend behaviour unchanged.

3. `superinfer/mpk/builders/v41_moe.py`: build task-header paths from that same resolved root, not from a literal
   under `third_party/`. Same for `deepseek_v4_1.py` and `v41_attention.py` if they contain such literals.

4. Delete `third_party/mirage_mpk/**` from git (`git rm -r`). Keep `third_party/README.md` and rewrite it as one page:
   what we fetch, the pin, the command, where it lands, and the rule that no upstream file may be committed again.
   Keep our own `.cuh` files (`v41_moe_tasks.cuh` and any other we wrote) — move them under `superinfer/mpk/builders/`.

5. Tests, black box only and no new file above 40 lines:
   - `git ls-files third_party` contains no `.py`, `.cuh`, `.h` file. One test, one assertion.
   - With no root and no env var, `MPKEngine.start()` fails with a message that contains `fetch-mirage.sh`.
   - `scripts/fetch-mirage.sh --dest <tmp>` twice: second run exits 0, no network, and the `PIN` file exists. Mark this one
     `@pytest.mark.network` and skip when the clone fails because of the sandbox.

Acceptance:

```sh
git ls-files third_party | grep -E '\.(py|cuh|h)$' | wc -l      # 0
.venv/bin/python -m pytest -q tests                             # green, count unchanged or lower
bash scripts/fetch-mirage.sh --dest /tmp/mirage-probe && ls /tmp/mirage-probe/PIN
```

Rules: no upstream file may be re-added. Do not weaken the two tests. Branch `drop-vendor`. Small commits naming what
they decide. Do not push, do not merge.
