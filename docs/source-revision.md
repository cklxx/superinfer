# Source revision on a benchmark node

Package the committed source before transferring it to the node:

```bash
scripts/package-source.sh /tmp/superinfer-source.tar.gz
scp /tmp/superinfer-source.tar.gz NODE:/data/
# On the node, extract into an empty source directory:
mkdir -p /data/superinfer-source
tar -xzf /data/superinfer-source.tar.gz -C /data/superinfer-source
cd /data/superinfer-source
cat SOURCE_REVISION
# Bootstrap/build as usual, then scripts/bench-w4a8.sh with the selected bench arguments.
```

The archive contains exactly committed `HEAD`, plus `SOURCE_REVISION`: the full commit SHA on line one and
`tree <git tree SHA>` on line two. Packaging refuses tracked edits; commit changes first. Untracked files and
ignored build artifacts are excluded. The record is generated, never committed, and travels inside the archive.

Smoke, both bench layouts and MPI workers resolve the report's `commit` from that record first, then their own
git checkout, then `SUPERINFER_SOURCE_COMMIT` (a full SHA supplied by an operator who knows the source).
No available revision is a failure before measurement. A malformed record fails explicitly. A copied tree
inside another repository cannot borrow the parent repository's revision. `judge` rejects a missing, null,
unknown, abbreviated or malformed commit, including the all-zero SHA, with an `unknown source revision` reason
in the failing verdict.

For a CPU rehearsal on the extracted tree, use the existing environment's Python:

```bash
PY=/path/to/venv/bin/python OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  scripts/bench-w4a8.sh --dry-run --prompt 1 --out 2 --warmup 0 --reps 1
```

Both REPORT rows must carry the first line of `SOURCE_REVISION`, even though `git rev-parse HEAD` fails there.
