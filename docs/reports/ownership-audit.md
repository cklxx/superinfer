# V4.1 ownership audit

Measured again on 2026-10-26 and recorded on `cx-engram`. The report was previously
committed only on `fix/v41-ownership-coverage`; it was absent from `cx-engram`
at `b093d950c50165121c27e7c70af9979107529037`.

The full release has **96,085 tensors / 510,286,023,000 tensor payload bytes**
across 48 safetensors shards. Header data-offset lengths sum exactly to the
release index's `metadata.total_size`. File headers and other file overhead
are excluded.

| Rank | Original map bytes | Corrected map bytes |
|---:|---:|---:|
| 0 | 63664413736 | 63785730856 |
| 1 | 63664454696 | 63785771816 |
| 2 | 63664414080 | 63785731200 |
| 3 | 63664454960 | 63785772080 |
| 4 | 63664413736 | 63785730856 |
| 5 | 63664455040 | 63785772160 |
| 6 | 63664413736 | 63785730856 |
| 7 | 63664466056 | 63785783176 |
| **Sum** | **509315486040** | **510286023000** |

- Original sum check: 509315486040 != 510286023000; short by **970536960 bytes**,
  comprising **266 omitted vision/image tensors**. Coverage fails.
- Corrected sum check: 510286023000 == 510286023000; difference **0 bytes**,
  **0 missing tensors**, and **0 row byte mismatches**. Coverage passes.
- **Yes, tensor names appear on more than one rank:** **1,354** concrete names
  in the original map and **1,620** in the corrected map. The checker expands
  grouped expert names before counting. Both maps have **0 overlapping element
  ranges**; repeated names represent disjoint tensor slices, not duplicated
  owned bytes. Literal cross-rank name uniqueness does not hold.

The original map contains 1,613 grouped rows / 95,819 concrete tensors; the
corrected map contains 1,879 grouped rows / 96,085 concrete tensors. For example,
`embed.weight` is split across all eight ranks. This is an audit of the declared
ownership intervals, not proof of a working distributed serving implementation.

## Source and method

Release: `deepseek-ai/DeepSeek-V4.1-Flash-1017`, revision
`1bae0e1088993b9b82de08f59de5be5a34e42170`. Measurements read the locally cached
index and raw shard headers in `/tmp/v41-headers`; no tensor payloads or GPU
execution are involved.

The standard-library recount imports no project modules. It validates index
membership, unique header names, dtype/shape byte widths, contiguous shard
offsets, map row sizes, ownership bounds, and complete disjoint intervals.
Rank assignments come from the audited map; byte lengths come from headers.

Original map: commit `7bc91de378f32c0dbfde1b4fe8fe3e1d00c22e6d`.
Corrected map and independent recount script: commit
`63987c6e70c015de2e9be41ece9c88a02ba281f8` on
`fix/v41-ownership-coverage`. Those implementation/artifact changes are not
part of this documentation commit on `cx-engram`. Use the pinned Git objects
below to reproduce this audit without relying on the current branch's builder.

Index SHA256: `74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8`.
Headers SHA256: `dc073b9908e8c082547079f34572df4ecfa4ae10323d66e9c967d91586798a7a`
(sorted shard filename, NUL, then raw cached header bytes, concatenated).
The original and corrected map hashes appear in the command outputs below.

## Reproduction and captured outputs

Run from this repository with the cached metadata present. Prepare the pinned
audit inputs:

```bash
mkdir -p /data/tmp/cx-engram-ownership-audit
git show 63987c6e70c015de2e9be41ece9c88a02ba281f8:scripts/audit-v41-ownership.py > /data/tmp/cx-engram-ownership-audit/audit-v41-ownership.py
git show 7bc91de378f32c0dbfde1b4fe8fe3e1d00c22e6d:docs/reports/artifacts/v41-ownership-w8.tsv > /data/tmp/cx-engram-ownership-audit/original.tsv
git show 63987c6e70c015de2e9be41ece9c88a02ba281f8:docs/reports/artifacts/v41-ownership-w8.tsv > /data/tmp/cx-engram-ownership-audit/corrected.tsv
```

The following are the three measurement commands and their complete captured
outputs. Command 2's exit 1 is the expected original-map coverage failure.

### Command 1 (exit 0)

```bash
python -I - <<'PY'
import json
from pathlib import Path
cache = Path('/tmp/v41-headers')
index = json.loads((cache / 'model.safetensors.index.json').read_text())
tensors = {}
shards = sorted(set(index['weight_map'].values()))
for shard in shards:
    for name, meta in json.loads((cache / (shard + '.json')).read_text()).items():
        if name == '__metadata__':
            continue
        assert name not in tensors and index['weight_map'][name] == shard
        tensors[name] = meta['data_offsets'][1] - meta['data_offsets'][0]
assert tensors.keys() == index['weight_map'].keys()
total = sum(tensors.values())
print(f'shards={len(shards)}')
print(f'checkpoint_tensors={len(tensors)}')
print(f'checkpoint_bytes={total}')
print(f'index_total_size={index["metadata"]["total_size"]}')
print(f'header_sum_equals_index={total == index["metadata"]["total_size"]}')
assert total == index['metadata']['total_size']
PY
```

```text
shards=48
checkpoint_tensors=96085
checkpoint_bytes=510286023000
index_total_size=510286023000
header_sum_equals_index=True
```

### Command 2 (exit 1)

```bash
python -I /data/tmp/cx-engram-ownership-audit/audit-v41-ownership.py --headers /tmp/v41-headers --map /data/tmp/cx-engram-ownership-audit/original.tsv --missing /data/tmp/cx-engram-ownership-audit/missing-original.tsv
```

```text
{
  "index_sha256": "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8",
  "headers_sha256": "dc073b9908e8c082547079f34572df4ecfa4ae10323d66e9c967d91586798a7a",
  "map_sha256": "6b390cd8fdc81c5188ce1e8c0b9018afbb294bb622dedb8ce30bd61d5779a719",
  "checkpoint_tensors": 96085,
  "checkpoint_bytes": 510286023000,
  "map_rows": 1613,
  "map_tensors": 95819,
  "map_header_bytes": 509315486040,
  "rank_bytes": [
    63664413736,
    63664454696,
    63664414080,
    63664454960,
    63664413736,
    63664455040,
    63664413736,
    63664466056
  ],
  "rank_rows": [
    1522,
    1526,
    1608,
    1526,
    1522,
    1612,
    1522,
    1613
  ],
  "rank_concrete_names": [
    13072,
    13076,
    13158,
    13076,
    13072,
    13162,
    13072,
    13163
  ],
  "rank_sum": 509315486040,
  "equals_checkpoint": false,
  "missing_tensors": 266,
  "missing_bytes": 970536960,
  "names_on_multiple_ranks": 1354,
  "overlapping_element_ranges": 0,
  "row_errors": []
}
```

### Command 3 (exit 0)

```bash
python -I /data/tmp/cx-engram-ownership-audit/audit-v41-ownership.py --headers /tmp/v41-headers --map /data/tmp/cx-engram-ownership-audit/corrected.tsv --missing /data/tmp/cx-engram-ownership-audit/missing-corrected.tsv
```

```text
{
  "index_sha256": "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8",
  "headers_sha256": "dc073b9908e8c082547079f34572df4ecfa4ae10323d66e9c967d91586798a7a",
  "map_sha256": "24c90c894e9de3e2e58f7d4b3daa6230fabe3a6617675bf96ee0d4fe89301244",
  "checkpoint_tensors": 96085,
  "checkpoint_bytes": 510286023000,
  "map_rows": 1879,
  "map_tensors": 96085,
  "map_header_bytes": 510286023000,
  "rank_bytes": [
    63785730856,
    63785771816,
    63785731200,
    63785772080,
    63785730856,
    63785772160,
    63785730856,
    63785783176
  ],
  "rank_rows": [
    1788,
    1792,
    1874,
    1792,
    1788,
    1878,
    1788,
    1879
  ],
  "rank_concrete_names": [
    13338,
    13342,
    13424,
    13342,
    13338,
    13428,
    13338,
    13429
  ],
  "rank_sum": 510286023000,
  "equals_checkpoint": true,
  "missing_tensors": 0,
  "missing_bytes": 0,
  "names_on_multiple_ranks": 1620,
  "overlapping_element_ranges": 0,
  "row_errors": []
}
```
