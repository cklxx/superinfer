#!/usr/bin/env bash
# check_tree.sh [REV]: prove REV (default HEAD) is built on the verified vLLM import and list what it changes.
#   PASS when: the import commit is an ancestor of REV, the import commit's tree is still byte-identical to the
#   vLLM tag it claims (pins.yaml base.vllm_commit), and every third_party/ tree still matches its import.
#   Prints every vLLM file REV changes relative to the import: that list is exactly what node_check.sh overlays.
# exit 0 ALIGN-TREE PASS, 1 FAIL
set -u
cd "$(git rev-parse --show-toplevel)" || exit 1
REV=${1:-HEAD}
pins=superinfer/pins.yaml
pin() { grep -m1 -E "^\s*$1:" "$pins" | sed -E "s/^\s*$1:\s*//; s/\s*#.*//"; }
IMPORT=$(pin import_commit) VLLM=$(pin vllm_commit)
fail() { echo "ALIGN-TREE FAIL: $*"; exit 1; }

git merge-base --is-ancestor "$IMPORT" "$REV" || fail "$REV does not descend from the vLLM import $IMPORT"
# the import tree must equal the upstream tag tree (fetch it once into the object store if missing)
git cat-file -e "$VLLM^{tree}" 2>/dev/null || git fetch -q --depth 1 https://github.com/vllm-project/vllm.git "$VLLM" \
  || fail "cannot fetch vLLM $VLLM to compare"
[ "$(git rev-parse "$IMPORT^{tree}")" = "$(git rev-parse "$VLLM^{tree}")" ] \
  || fail "import $IMPORT tree differs from vLLM $VLLM"
echo "import $IMPORT == vLLM $VLLM (tree $(git rev-parse --short "$VLLM^{tree}"))"

# third_party/: each kernel tree is frozen at the commit that imported it; changes must go through a pin bump
if git ls-tree -d --name-only "$REV" third_party/ > /dev/null 2>&1; then
  for d in $(git ls-tree -d --name-only "$REV" third_party/); do
    first=$(git log --format=%H --diff-filter=A --reverse "$REV" -- "$d" | head -1)
    [ -n "$first" ] || continue
    changed=$(git diff --name-only "$first" "$REV" -- "$d" | head -5)
    [ -z "$changed" ] || fail "$d changed since its import ${first:0:8}: $changed"
  done
  echo "third_party: $(git ls-tree -d --name-only "$REV" third_party/ | wc -l) trees unchanged since import"
fi

echo "vLLM files changed vs import (overlay set):"
git diff --name-status "$IMPORT" "$REV" -- . ':!superinfer' ':!third_party' | sed 's/^/  /'
n=$(git diff --name-only "$IMPORT" "$REV" -- . ':!superinfer' ':!third_party' | wc -l)
echo "ALIGN-TREE PASS $REV ($(git rev-parse --short "$REV")): $n vLLM files changed"
