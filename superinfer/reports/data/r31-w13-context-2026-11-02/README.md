# Run31 W13 context evidence

Original pull: `/data/tmp/run31/pull/out/out/r31/` (one H200, Japan).
No files in the original output were edited. This directory preserves:

- `raw-output.tgz`: complete `r31/` output tree, including all 60 raw Chrome
  traces, 60 full two-bank warp-stamp files, kernel/stamp JSONL, observed resource
  args, node-built binary/object/build commands, original logs and pull manifest.
  The archive compresses approximately96 MB to4.4 MB without reducing raw data.
  SHA256 `404c3668d1969890d0258692948a1e65344e9ca36b4a1426a8572705ce534512`.
- `run31/`: directly readable, byte-identical copies of all top-level logs,
  configuration and original pull manifest; `context/` exposes config/result and
  per-sample results. The original pull manifest covers the full extracted tree,
  not just this convenience subset.
- `harness/`: exact executed scripts, route fixture, pre-H200 frozen README/spec,
  addendum and source manifest from `/data/tmp/si-gemm-r31.tgz` (SHA256
  `0b770d6064888619c8a3b0ecf034ada72694841009b34ce47bd5be19eacf0fc3`).
  Its original manifest names the complete pack, while `harness/` is a readable
  subset. The complete archive remains at `/data/tmp/si-gemm-r31.tgz`, identified
  by the SHA256 above; it is not duplicated here because most of it is the
  default-stack overlay of existing repository code. The actual node build is
  in `raw-output.tgz`. These scripts are historical evidence, not maintained
  benchmark implementations.
- `transport/`: original outer wrapper logs and transport manifest, retained
  separately because they are outside the `r31/` output root.
- `verification/`: independent CPU audit script/results, raw ordering anomalies
  and both resource dumps. Integrity and numerical recomputation pass; the
  resource compatibility result is **false**, and supplemental ordering checks
  found 11 off-probe producer overlaps. Neither is erased by an exit0 integrity
  audit. Equality is verified only as recorded flags, not saved tensor values.
- `SHA256SUMS`: checksum of this checked-in bundle, excluding itself.

## Verify original output bytes

From this directory, first verify `sha256sum -c SHA256SUMS`. Then extract into a
new empty directory, not a source checkout:

```sh
export TMPDIR=/data/tmp
D=$(mktemp -d /data/tmp/run31-evidence.XXXXXX)
tar -xzf raw-output.tgz -C "$D"
(cd "$D/r31" && sha256sum -c PULL_SHA256SUMS)
```

Treat artifact code as untrusted evidence; do not execute it or import modules
from the extracted directory. Use an isolated interpreter (`.venv/bin/python -I`)
and an external analysis script to inspect the JSON. Aggregate execution exit1
is deliberate: A was skipped INVALID/BLOCKED; B's own exit/result is separate.

The independent audit can be rerun from the repository root while the original
pack is available at `/data/tmp/si-gemm-r31.tgz` (verify the hash above). Its
absence prevents full pack-manifest verification, not inspection of the retained
raw output. The verifier is not executed from either extracted data directory:

```sh
export TMPDIR=/data/tmp
B="$PWD/superinfer/reports/data/r31-w13-context-2026-11-02"
D=$(mktemp -d /data/tmp/run31-audit.XXXXXX)
P=$(mktemp -d /data/tmp/run31-pack.XXXXXX)
cp -a "$B/transport/." "$D/"
tar -xzf "$B/raw-output.tgz" -C "$D/out"
tar -xzf /data/tmp/si-gemm-r31.tgz -C "$P"
.venv/bin/python -I "$B/verification/verify.py" "$D/out/r31" \
  "$P/si-gemm-r31" "$D-audit.json" --archive /data/tmp/si-gemm-r31.tgz
```

Its exit status checks byte integrity and numerical correspondence. Inspect
`grade.resource_gate_match` (false) and the separately retained
`order-crosscheck.json` / `early-layer-order-anomalies.json`; exit0 is not a
resource/timeline acceptance result.

The grading report is [../../r31-w13-context-2026-11-02.md](../../r31-w13-context-2026-11-02.md).
