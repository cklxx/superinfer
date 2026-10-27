# 4×H200 run 2 evidence

See the [completed run report](../../h200x4-run2-2026-10-27.md) for interpretation, metrics and limits.

## Provenance

- Instance 57942873; run date 2026-10-27.
- Collection source: `/data/tmp/four-run/pulled/run2/x/final/`.
- Original archive: `/data/tmp/four-run/pulled/run2/collect-final.tar.gz`.
- Desktop MD5 verified by the scribe: `e544b0c86138f27009725e16c1c17a53`; coordinator reports the same node MD5.
- `workspace/SOURCE_REVISION` records base a795633 plus node-local MPK-STEP, diagnostic MPI-rank and argmax patches. Do not treat the benchmark's commit field alone as the full source identity.

## Contents

- `workspace/`: original run/probe/ladder outputs, scripts and patches. **Read-only historical evidence; do not execute these scripts.** They contain destructive probe-directory cleanup commands appropriate only to their former node context.
- `runs/full-argmaxfix-20261027T103803Z/`: successful full benchmark report, rank logs, console and final watchdog counter snapshot.
- `runs/node-run-four-20261027T094317Z-0d03775/`: earlier failed run-f evidence.
- `runs/ladder-20261027T100016Z/`: retained rung outputs.
- `runs/extra/selftest/run.log`: NVSHMEM self-test PASS.
- `runs/extra/san/P1/`: repeated pre-argmax-fix local-allreduce sanitizer probe after the diagnostic MPI-rank correction. Rank 2/3 logs show embedding reads; rank 0/1 files contain only headers.
- `runs/extra/san/P3/`: NVSHMEM sanitizer attempt, including CUDA symbol-resolution errors. Not a clean sanitizer result.
- `probes/iam/`: selected text logs/reports from regular members of `runs/extra/iam.tgz`; scripts were not executed. This includes fixed Q1 and failed diagnostic probes.
- `system/`: small GPU topology/tool-version records.
- `iam-brief.md`: desktop coordinator brief copied after its 18:30 update. It preserves the initial diagnostic wrong-device finding whose first sanitizer logs were overwritten; it is not a raw sanitizer log.

## Omitted files and integrity

`source-manifest.tsv` inventories all regular files in the extracted collection, with MD5, byte size and whether the file is retained here at the same relative path. Generated CUDA source, shared objects, binaries, large task graphs/plans, redundant outputs and archives remain outside git. `probe-members.tsv` separately inventories every regular member of iam.tgz, including omitted members; retained members are under `probes/<member_path>`.

`retained-md5.tsv` lists byte hashes of the retained evidence (excluding this README and the manifests themselves). Raw logs and patches retain original trailing whitespace/blank lines so their hashes continue to match the collection; repository whitespace checks therefore flag those evidence files. The authored report and this README pass whitespace checks. `archive-md5.txt` identifies the original collection. MD5 is an evidence identity check here, not an authenticity guarantee. No generated `.cu`/`.so`, executable binaries or archive blobs are included.
