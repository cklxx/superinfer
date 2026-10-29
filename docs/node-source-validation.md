# Node snapshot validation and conversion identity

Before converting or reusing a reference checkpoint:

```sh
python3 scripts/node_snapshot.py --snapshot "$REL" --workers 4
```

`node_reference.py convert` runs the same validation **before** its reuse check. Its checkpoint lock is now acquired
inside the Python CLI, so direct invocations receive the same protection as `node-reference-check.sh`. Validation
has a separate source-local lock, shared by backbone, MTP and Engram conversions. Do not acquire the checkpoint
lock again around the CLI.

## Source pins and cache

`scripts/v41-source-manifest.json` pins the release repository/revision, index SHA256 and exact shard filenames,
raw sizes and LFS SHA256 hashes. Metadata source, fetched 2026-10-29:

- `https://hf-mirror.com/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170?recursive=false&expand=false`
- The index at that same revision; SHA256 matches `docs/checkpoint-v41.md`.

MEASURED metadata totals: 48 shards, **510296708312 raw file bytes**. The index's **510286023000 tensor-payload
bytes** exclude safetensors headers; do not compare payload bytes to raw file lengths. Independently re-summed by
si-world4 against the retained pinned index on 2026-10-29. These are metadata counts, not measurements of
download/hash throughput.

Validation first requires every pinned filename and size. It hashes the index and shards using bounded worker
threads (default 4, accepted range 1–16), and checks the pinned index's shard-name set. A missing shard, even with
an old conversion stamp, or a same-size corrupt/preallocated shard fails closed.

The source must be writable for `.superinfer-source-validation.json` and its lock. Cache entries contain each
expected SHA256 and file size, mtime_ns, ctime_ns, inode and device. They also bind the resolved source directory,
manifest SHA256 and Linux boot ID. Missing/changed entries rehash that file; a different boot/root/manifest rehashes
all files. Fingerprints are checked again after hashing and before a successful validation result. This is trusted
local bookkeeping, not protection against a hostile process that can forge the cache or mutate files concurrently.

`SOURCE-VALIDATION: PASS` logs raw source bytes, actually hashed shard bytes/count, workers and **MEASURED wall
seconds** (including lock wait). Retain this log. There is no measured full-release node throughput yet; a run-plan
allowance is MODEL only until measured. Validation belongs after download completes, before conversion starts.
It is unrelated to the code archive's `SOURCE_REVISION` check, which belongs before download.

`--manifest FILE` (or conversion's `--source-manifest FILE`) explicitly selects a different **trusted** set of source
pins. The default is the checked-in release, never discovered from the snapshot being validated. Tiny CLI proofs
use this public option with an isolated 48-shard fixture.

## Conversion publication

A conversion stamp includes source identity/fingerprints, revision, actual converter/config hashes, layer/MTP/
Engram settings and all four output headers/extents/fingerprints. Legacy stamps, missing outputs and changed
inputs cannot authorize reuse. Output validation includes packed F4 shapes; it does not prove tensor values.

On a miss, conversion writes a fresh sibling `.ckpt-*.generation-*` directory and fresh source links. It checks disk
headroom for the new generation without crediting the old generation's bytes. `CONVERT-DISK` logs a MODEL bound
from the pinned converter's replication/sharding rules and MEASURED filesystem free bytes. Optional
`--disk-reserve-bytes` adds an operator reserve (default zero). This is a point-in-time check, not a disk reservation.

Only after all output files validate and the source fingerprints remain unchanged is a new stamp written. A new
checkpoint is renamed into place; replacing an existing checkpoint uses Linux `renameat2(RENAME_EXCHANGE)`.
Unsupported exchange fails without replacing the old checkpoint. The old generation is retained and logged.
Failed/interrupted generation directories are also retained, never selected by the checkpoint pathname. Cleanup
is operator-owned: inspect paths and ensure no readers still use them before removal. Capacity planning must
include retained generations; the early node preflight is not proof of replacement capacity.

No live-node replacement, full-release hash throughput or H200 conversion was verified by the CPU fixture tests.
