#!/usr/bin/env bash
# Before copying code to a node:
#   scripts/package-source.sh /tmp/superinfer-source.tar.gz
#   scp /tmp/superinfer-source.tar.gz NODE:/data/
# Extract into an empty source directory, then run scripts/bench-w4a8.sh there.
# Only committed HEAD is shipped; ignored build artifacts and untracked files are excluded.
set -euo pipefail
if [ "$#" != 1 ]; then
  echo "usage: scripts/package-source.sh ARCHIVE.tar.gz" >&2
  exit 2
fi
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ARCHIVE=$(realpath -m "$1")
cd "$ROOT"
[ "$(git rev-parse --show-toplevel)" = "$ROOT" ] || { echo "source must be its own git checkout" >&2; exit 1; }
git diff --quiet HEAD -- || { echo "commit tracked source changes before packaging" >&2; exit 1; }
SHA=$(git rev-parse --verify HEAD)
TREE=$(git rev-parse "$SHA^{tree}")
[[ "$SHA" =~ ^[0-9a-f]{40}$ && "$TREE" =~ ^[0-9a-f]{40}$ ]] || { echo "expected full SHA-1 revisions" >&2; exit 1; }
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
printf '%s\ntree %s\n' "$SHA" "$TREE" > "$TMP/SOURCE_REVISION"
git archive --format=tar "$SHA" > "$TMP/source.tar"
tar --append --file="$TMP/source.tar" -C "$TMP" SOURCE_REVISION
# Publish only a complete archive, including its revision record.
gzip -c "$TMP/source.tar" > "$TMP/source.tar.gz"
mv "$TMP/source.tar.gz" "$ARCHIVE"
echo "packaged commit $SHA tree $TREE -> $ARCHIVE"
