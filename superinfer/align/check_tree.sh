#!/usr/bin/env bash
# check_tree.sh [REV]: prove REV (default HEAD) is built on the verified vllm#64893 import and list what it changes.
#   PASS when: the import commit is an ancestor of REV, the import commit equals the PR head (pins.yaml
#   base.pr_commit) at every path outside superinfer/ and third_party/, and every third_party/ tree still matches
#   its import. Prints every vllm/ file REV changes relative to the wheel's commit (base.vllm_commit): that list is
#   exactly what node_check.sh overlays. Also prints what REV adds over the PR head.
# exit 0 ALIGN-TREE PASS, 1 FAIL
set -u
cd "$(git rev-parse --show-toplevel)" || exit 1
REV=${1:-HEAD}
pins=superinfer/pins.yaml
pin() { grep -m1 -E "^\s*$1:" "$pins" | sed -E "s/^\s*$1:\s*//; s/\s*#.*//"; }
IMPORT=$(pin import_commit) PR=$(pin pr_commit) BASE=$(pin vllm_commit)
fail() { echo "ALIGN-TREE FAIL: $*"; exit 1; }
OURS=(-- . ':!superinfer' ':!third_party')

git merge-base --is-ancestor "$IMPORT" "$REV" || fail "$REV does not descend from the import $IMPORT"
for c in "$PR" "$BASE"; do  # fetch once into the object store if missing
  git cat-file -e "$c^{commit}" 2>/dev/null || git fetch -q --depth 1 https://github.com/vllm-project/vllm.git "$c" \
    || fail "cannot fetch vLLM $c"
done
diff=$(git diff --name-only "$PR" "$IMPORT" "${OURS[@]}" | head -5)
[ -z "$diff" ] || fail "import $IMPORT differs from PR head $PR outside superinfer/ and third_party/: $diff"
echo "import $IMPORT == vllm#$(pin pr) head $PR outside superinfer/ and third_party/"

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

echo "changes over the PR head (ours):"
git diff --name-status "$PR" "$REV" "${OURS[@]}" | sed 's/^/  /'
n=$(git diff --name-only --no-renames "$BASE" "$REV" -- vllm | wc -l)
echo "ALIGN-TREE PASS $REV ($(git rev-parse --short "$REV")): $n vllm/ files overlaid on wheel ${BASE:0:9}"
