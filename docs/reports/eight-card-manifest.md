# Eight-card checkpoint views

`bench-eight-w4a8.sh` now defaults to `--no-copy`. Set `W4A8_LOCAL_DIR` to the
existing immutable snapshot and `--model` to the cache directory. Fetch reads
metadata and writes `REV/rank-N.manifest.json`; `rank-N/manifest.json` points to
it. No tensor payload is read or copied during manifest fetch. The snapshot and
cached headers must remain available while loading. `--copy` retains resumable
sparse rank checkpoints, including the HTTP range path.

The planner reads original shapes from the cached headers. The manifest loader
uses `os.pread` for only the rank's row-major slice intervals, including strided
column slices; expert ownership follows `rank_slice`. Workers use the already
sliced consumer, avoiding a second TP cut. Packed codes and scales remain bytes.
Neither `single_card.py`, the REPORT schema, nor existing verdict text changes.
Switching a cache back to `--copy` removes its manifest pointer.

## Metadata-only release calculation

Computed offline from the 48 cached headers in `/tmp/v41-headers`, pinned release
`1bae0e1088993b9b82de08f59de5be5a34e42170`. No download or device query was needed.
The compact JSON serialization uses reference source `/workspace/checkpoint`
and cache `/workspace/w4a8-eight/REV`; pathname lengths affect manifest size.
Each manifest has 12,778 selected tensors and 48 shared header references.

| Rank | Manifest bytes | Payload bytes read per complete load |
| --- | ---: | ---: |
| 0 | 2,847,510 | 64,776,101,632 |
| 1 | 2,854,586 | 64,776,101,632 |
| 2 | 2,850,300 | 64,776,101,632 |
| 3 | 2,859,748 | 64,776,101,896 |
| 4 | 2,866,754 | 64,776,101,632 |
| 5 | 2,866,754 | 64,776,101,632 |
| 6 | 2,866,755 | 64,776,101,632 |
| 7 | 2,866,796 | 64,776,101,896 |

These are logical payload bytes requested, excluding metadata; they are not
physical storage traffic or HBM measurements. Fetch payload reads are zero.
The cache adds about 2.85 MB per rank rather than 64.78 GB per rank.

To reproduce from those local headers:

```python
import json, struct
from pathlib import Path
from scripts.bench_eight_w4a8 import REV, rank_manifest
headers = {}
for path in sorted(Path('/tmp/v41-headers').glob('*.safetensors.json')):
    raw = path.read_bytes()
    headers[path.name.removesuffix('.json')] = (
        struct.pack('<Q', len(raw)) + raw, json.loads(raw))
for rank in range(8):
    manifest, payload = rank_manifest(headers, '/workspace/checkpoint',
        Path('/workspace/w4a8-eight') / REV, rank, 384)
    size = len(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode())
    print(rank, size, payload)
```

## CPU equivalence

`--cpu-fixture` runs a local, CPU-sized checkpoint through fetch, eight rank
loaders, prefill and decode. For example:

```bash
export TMPDIR=/data/tmp
export W4A8_LOCAL_DIR=/path/to/tiny-checkpoint
scripts/bench-eight-w4a8.sh --cpu-fixture --no-copy --model /data/tmp/view-cache
scripts/bench-eight-w4a8.sh --cpu-fixture --copy --model /data/tmp/copy-cache
```

Both emit identical REPORT fields for the same fixture. This is an untimed
correctness run: timing fields are null, rather than unstable wall-clock numbers
or fabricated device measurements. The unchanged dry-run verdict is used.
The black-box fixture uses two layers and eight experts, with FP8 dense weights,
MXFP4 experts, and stored scales. Tests additionally compare every selected tensor with both the copied
checkpoint and an independent slice of the original tensor, on all eight ranks.
The low-level reader also tests a partial, noncontiguous expert-shaped tensor and
fails on a truncated source.

A real eight-card run would add measured device execution performance; CPU
checks establish byte/report equivalence, not GPU timing or fabric behavior.

Focused validation: `python -m pytest tests/mpk/test_bench_eight_manifest.py -q`
passed all 9 tests, including exact equality of the complete CPU reports.

Full acceptance: `python -m pytest tests -q` passed with **488 passed,
103 skipped, 2 warnings in 831.30s**. The run used `TMPDIR=/data/tmp` and
`OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`, with no device execution.
The two warnings concern an existing AnyIO type annotation and an existing
read-only PyTorch buffer conversion. Full output: `/data/tmp/wt-cm-pytest-final.log`.
