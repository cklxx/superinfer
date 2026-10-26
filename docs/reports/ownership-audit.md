# Independent V4.1 ownership audit

**FAIL for the original 1,613-row artifact; full-checkpoint coverage fixed on
`fix/v41-ownership-coverage`.** Audited 2026-10-26, original artifact at
`7bc91de378f32c0dbfde1b4fe8fe3e1d00c22e6d` (the local `LEAD3` worktree).
The initial CX1 checkout did not contain the artifact or builder; the fix branch starts from that LEAD3 commit.

The release index and all 48 shard headers contain **96,085 tensors / 510,286,023,000 bytes**.
The original map covers **95,819 tensors / 509,315,486,040 bytes**. The eight rank totals do **not** equal the
checkpoint total: they are short by **970,536,960 bytes**, representing **266 omitted vision/image tensors**.
Every existing map row has the correct dtype, shape, count and bytes. This is a missing-row defect, not an
incorrect byte value on an existing row. The text-only `tensors.tsv` was incorrectly treated as the full release.

The first missing row, directly from the header of `model-00001-of-00048.safetensors`, is:

```tsv
name	dtype	shape	bytes	shard
aligner.w1.bias	BF16	5120	10240	model-00001-of-00048.safetensors
```

All 266 exact missing rows, with their source shard, are recorded in
[the omission ledger](artifacts/v41-ownership-missing-before.tsv).

## Original artifact: exact counts

“Rows” counts TSV rows with a nonempty interval on that rank; `{e}` groups count as one row.
“Concrete names” expands each expert group into actual checkpoint tensor names.

| Rank | Bytes from headers | TSV rows | Concrete names |
|---:|---:|---:|---:|
| 0 | 63,664,413,736 | 1,522 | 13,072 |
| 1 | 63,664,454,696 | 1,526 | 13,076 |
| 2 | 63,664,414,080 | 1,608 | 13,158 |
| 3 | 63,664,454,960 | 1,526 | 13,076 |
| 4 | 63,664,413,736 | 1,522 | 13,072 |
| 5 | 63,664,455,040 | 1,612 | 13,162 |
| 6 | 63,664,413,736 | 1,522 | 13,072 |
| 7 | 63,664,466,056 | 1,613 | 13,163 |

Rank byte sum: **509,315,486,040**. Distinct map rows: **1,613**, excluding the header.

**Yes, tensor names appear on multiple ranks:** 1,354 concrete names in the original map.
For example, `embed.weight` appears on all eight ranks: rank 0 has rows `[0,16160)`, rank 1 has
`[16160,32320)`, through rank 7 with `[113120,129280)`. The ranges are disjoint. There are **zero overlapping
owned element ranges**, and each routed expert tensor has one owner. Repeated tensor names are therefore
not evidence of repeated parameter bytes. A claim of “no name appears in two ranks” would be false.

## Method and provenance

The independent [recount script](../../scripts/audit-v41-ownership.py) uses Python's standard library only.
It imports no project modules, including `ownership.py` or `tp_shard.py`. It reads the release index and raw
cached safetensors JSON headers, checks name uniqueness and index-to-shard membership, and checks contiguous
shard data offsets. Every tensor's `data_offsets[1] - data_offsets[0]` is independently compared with shape
product times its stored dtype width. The header total exactly matches index `metadata.total_size`.
These are tensor payload bytes; file headers, index JSON, tokenizer and other file overhead are excluded.

For each map row the script expands `{e}` into concrete header names and checks dtype, shape and summed offset
lengths against the declared bytes. It accounts expert intervals using whole header entries; other intervals
use the header's bytes per coordinate along the declared axis. It checks bounds and that sorted intervals tile
the whole axis exactly once. This is a recount of the declared map, not a second ownership implementation:
checkpoint headers do not encode rank assignments, so intervals and axis are necessarily taken from the map.
It does not establish that this analysis-only ownership layout is a working distributed serving plan.

Source release: `deepseek-ai/DeepSeek-V4.1-Flash-1017` at
`1bae0e1088993b9b82de08f59de5be5a34e42170`. Cached metadata is in `/tmp/v41-headers`, fetched by the existing
`scripts/v41-shard-headers.py` workflow. The index hash matches the previously recorded release hash in
`tests/server/models/checkpoints/README.md`. This audit read local metadata; it did not download tensor payloads.

- Index SHA256: `74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8`.
- Headers SHA256: `dc073b9908e8c082547079f34572df4ecfa4ae10323d66e9c967d91586798a7a`
  (sorted shard filename, NUL, raw cached header bytes, concatenated).
- Original map SHA256: `6b390cd8fdc81c5188ce1e8c0b9018afbb294bb622dedb8ce30bd61d5779a719`.
- Corrected map SHA256: `24c90c894e9de3e2e58f7d4b3daa6230fabe3a6617675bf96ee0d4fe89301244`.

## Fix and independent recheck

Added `tests/server/models/checkpoints/deepseek_v4_1/release-tensors.tsv`, derived from the headers with only
expert IDs folded. It contains **1,879 rows / 96,085 concrete tensors**, including the previously omitted 266.
The original serving fixture `tensors.tsv` is retained. The existing ownership builder generated the corrected
map from the complete release table; its algorithm was not changed. Generator output is not used as audit evidence.
Ownership tests now check complete-release coverage and pin the name-set digest from the release index,
preventing the old self-consistent text-subset test from passing as a full-checkpoint check.

| Rank | Corrected bytes from headers | TSV rows | Concrete names |
|---:|---:|---:|---:|
| 0 | 63,785,730,856 | 1,788 | 13,338 |
| 1 | 63,785,771,816 | 1,792 | 13,342 |
| 2 | 63,785,731,200 | 1,874 | 13,424 |
| 3 | 63,785,772,080 | 1,792 | 13,342 |
| 4 | 63,785,730,856 | 1,788 | 13,338 |
| 5 | 63,785,772,160 | 1,878 | 13,428 |
| 6 | 63,785,730,856 | 1,788 | 13,338 |
| 7 | 63,785,783,176 | 1,879 | 13,429 |

Corrected rank byte sum: **510,286,023,000**, exactly the checkpoint total (**difference 0 bytes**).
Each rank gains 266 rows and 121,317,120 bytes. Missing tensors: **0**; mismatching rows: **0**;
overlapping element ranges: **0**. The corrected map has **1,620 concrete names on multiple ranks**, through
slicing, including the added vision/image tensors. Thus coverage and element uniqueness pass; literal
name uniqueness across ranks does not hold and is not claimed.

Machine-readable evidence: [before](artifacts/v41-ownership-audit-before.json) and
[after](artifacts/v41-ownership-audit-after.json).

## Reproduction commands

Run from the repository root. `python -I` ensures the independent recount cannot import local project modules.
The metadata cache must contain the index and all 48 `.safetensors.json` headers; if absent, the existing
`python -I scripts/v41-shard-headers.py --cache /tmp/v41-headers` command fetches metadata at the pinned revision.

```bash
git show 7bc91de378f32c0dbfde1b4fe8fe3e1d00c22e6d:docs/reports/artifacts/v41-ownership-w8.tsv > /tmp/v41-ownership-w8-before.tsv
python -I scripts/audit-v41-ownership.py --headers /tmp/v41-headers --map /tmp/v41-ownership-w8-before.tsv --missing /tmp/v41-ownership-missing-before.tsv > /tmp/v41-ownership-audit-before.json
# Expected exit 1: 266 omitted tensors, 970536960 omitted bytes.
python -I scripts/audit-v41-ownership.py --headers /tmp/v41-headers --map docs/reports/artifacts/v41-ownership-w8.tsv --missing /tmp/v41-ownership-missing-after.tsv > /tmp/v41-ownership-audit-after.json
# Expected exit 0: no omitted tensors; rank_sum == 510286023000.
```

The complete release table can be reproduced without any ownership imports:

```bash
python -I - <<'PYCODE'
import collections, json, re
from pathlib import Path
cache = Path('/tmp/v41-headers')
index = json.loads((cache / 'model.safetensors.index.json').read_text())
groups = collections.Counter()
for shard in sorted(set(index['weight_map'].values())):
    for name, t in json.loads((cache / (shard + '.json')).read_text()).items():
        if name != '__metadata__':
            group = re.sub(r'\.experts\.\d+\.', '.experts.{e}.', name)
            groups[group, t['dtype'], tuple(t['shape'])] += 1
lines = []
for (name, dtype, shape), count in sorted(groups.items()):
    line = f'{name}\t{dtype}\t{",".join(map(str, shape))}'
    lines.append(line + (f'\t{count}' if '{e}' in name else ''))
expected = '\n'.join(lines) + '\n'
assert expected == Path('tests/server/models/checkpoints/deepseek_v4_1/release-tensors.tsv').read_text()
PYCODE
```

Fix-generation command (separate from the independent recount):

```bash
/home/ckl/projects/superinfer/.venv/bin/python -m superinfer.mpk.builders.ownership --tensors tests/server/models/checkpoints/deepseek_v4_1/release-tensors.tsv --config tests/server/models/checkpoints/deepseek_v4_1/config.json --world 8 --out docs/reports/artifacts/v41-ownership-w8.tsv
```

Validation:

```bash
/home/ckl/projects/superinfer/.venv/bin/python -m pytest -q tests/mpk/test_ownership.py tests/mpk/test_tp_shard.py tests/mpk/test_wired_weights.py
# 20 passed in 9.45s
/home/ckl/projects/superinfer/.venv/bin/python -m ruff check scripts/audit-v41-ownership.py
/home/ckl/projects/superinfer/.venv/bin/python -m ruff format --check scripts/audit-v41-ownership.py
git diff --check
```

The recount's negative checks also rejected a one-byte declaration error and an overlapping interval, each
identifying the modified row at TSV line 2. Both saved evidence JSONs were reproduced after formatting the
checker, and the release-table reproduction command matched the committed file byte for byte.
The checker passes Ruff. The existing ownership test file retains 18 pre-existing annotation/`zip` lint
findings (the base revision has 20); no new lint finding was introduced. All validation was CPU/metadata-only.
