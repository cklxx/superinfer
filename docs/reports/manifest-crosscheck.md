# Independent manifest crosscheck

MANIFEST-CHECK: PASS rank manifests equal the NumPy oracle byte for byte (synthetic) and the release headers (real), 0 mismatches

Audited branch `si-manifest` at main `36bc44a`. CPU only; no GPU, no device execution, no payload downloads.
The previous FAIL (branch `codex-crosscheck`, base `4f6ecce`) was taken on a checkout without the manifest code.
Main now has it: `scripts/bench_eight_w4a8.py:rank_manifest` writes `rank-N.manifest.json` (default `--no-copy`) and
`superinfer/engine/_manifest.py:read_tensor` serves a rank's slice with `os.pread`. Both were checked here.

## Synthetic: manifest reader against NumPy

`tests/mpk/test_manifest_crosscheck.py` writes its own two-layer, four-expert, 45-tensor checkpoint over two shards
(values depend on tensor and element position; BF16 compared as raw uint16 bits). For ranks 0–7 it calls `rank_slice`
directly, takes the expected bytes with a plain NumPy slice, and checks the manifest route:

- the manifest's tensor set equals the expected set exactly: other ranks' experts and `mtp.*` are absent, not empty;
- every entry's `source`, `data_start` (8 + header length), `data_offsets` and `slice` match the shard header;
- `read_tensor(manifest, name)` equals the NumPy bytes;
- no `*.safetensors` is created in the rank directory.

Two variants: many tensors with nonzero offsets, and a second shard whose payloads start past `2**31 + 123`.
Each checks **184 tensor/rank pairs, 10 of them empty cuts**: **0 mismatches** in both. Coverage is the same as the
copy-route oracle: row cuts, strided column cuts (`wo_b`, shared `w2`), replicated norms/embedding, `model.` prefixes,
whole-expert ownership (ranks 1, 3, 5, 7 for four experts), zero-length `attn_sink` cuts, MTP excluded.

The copy-route oracle is kept (`fetch(..., no_copy=False)`) and still passes: 184 checked, 176 omitted, 10 empty,
journal intervals equal the independent byte-position oracle. Both routes equal the same NumPy bytes, so they equal
each other. On main this test failed (2 failed) because `fetch()` now defaults to `no_copy=True` and the test read a
copy journal that manifest mode does not write; it now passes `no_copy=False` explicitly. No assert was removed.

## Real release headers: manifest against the header oracle

`scripts/manifest-crosscheck-release.py` runs `rank_manifest` for ranks 0–7 on the 48 shard headers range-fetched
from hf-mirror at revision `1bae0e1`, 18 MB, no payload. The `/tmp/v41-headers` cache used by the earlier
metadata audit parses to the same 48 headers, which settles that report's open provenance question. Per tensor
and rank it checks `data_start`, `data_offsets` and `slice` against the header and `rank_slice`; the `ranges`
intervals are ordered, disjoint, sum to the slice size, start at the slice's first element and end after its last,
inside the tensor; the manifest survives the JSON round trip it is written with; per-rank payload equals
`tp_shard.rank_bytes` over the header table; and every non-MTP tensor is either held whole by some rank or tiled
exactly along its split axis by the eight cuts.

| rank | tensors | payload bytes | = rank_bytes | read intervals | reads ending past 2³¹ | manifest JSON |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 12,778 | 64,776,101,632 | yes | 435,018 | 4,572 | 2,819,842 B |
| 1 | 12,778 | 64,776,101,632 | yes | 435,018 | 5,772 | 2,826,918 B |
| 2 | 12,778 | 64,776,101,632 | yes | 435,018 | 492 | 2,822,632 B |
| 3 | 12,778 | 64,776,101,896 | yes | 435,018 | 1,747 | 2,832,080 B |
| 4 | 12,778 | 64,776,101,632 | yes | 435,018 | 5,772 | 2,839,086 B |
| 5 | 12,778 | 64,776,101,632 | yes | 435,018 | 5,772 | 2,839,086 B |
| 6 | 12,778 | 64,776,101,632 | yes | 435,018 | 5,772 | 2,839,087 B |
| 7 | 12,778 | 64,776,101,896 | yes | 435,018 | 5,772 | 2,839,128 B |

**0 mismatches** (`docs/reports/artifacts/manifest-crosscheck-release.json`). The per-rank payload matches the
64,776,101,6xx B per rank measured for the copy route. 95,819 text tensors; 266 vision-tower tensors (`vision.*`,
`aligner.*`, `image_*`) are outside the text-model allowlist `weights.RELEASE_TENSORS` by design and both routes skip
them. No other released tensor falls outside the allowlist, and no allowlisted non-MTP tensor is missing.

Shard-boundary and offset facts from the earlier metadata audit still hold and reproduce byte-identically
(`docs/reports/artifacts/manifest-crosscheck-metadata.json`): no tensor crosses a shard boundary; the two Engram
shards end payloads at 101,535,150,272 and 101,537,925,968 B. Python ints carry these through JSON and `os.pread`.

## Commands

```sh
export TMPDIR=/data/tmp
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q -s -p no:cacheprovider tests/mpk/test_manifest_crosscheck.py
#   manifest oracle large=False: checked=184, empty=10 / large=True: checked=184, empty=10; 5 passed in 8.91s
# headers: for each shard, curl -r 0-7 for the length n, then curl -r 8-$((7+n)); concatenated into <shard>.header
.venv/bin/python scripts/manifest-crosscheck-release.py /data/tmp/si-manifest-headers /tmp/v41-headers \
  > docs/reports/artifacts/manifest-crosscheck-release.json
#   stderr: MANIFEST-CHECK: PASS 0 mismatches over 8 ranks of 95819 release text tensors; exit 0, 31 s
.venv/bin/python scripts/manifest-crosscheck-metadata.py /tmp/v41-headers   # exit 0, identical to the committed JSON
```

## Still open

Payload bytes of the real checkpoint: `read_tensor` was run byte for byte only on the synthetic shards; on the
release it was checked against headers, not against downloaded payload. Device correctness and load time on a node
are untested. 435,018 `pread` intervals per rank (column cuts read one interval per row) is a load-time question for
the node run, not a correctness one.
