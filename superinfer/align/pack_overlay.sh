#!/usr/bin/env bash
# pack_overlay.sh REV OUT.tgz: everything a node needs to check and overlay REV without the repo (nodes cannot clone
# it): REV's superinfer/, every vllm/ file REV changes vs the wheel's commit (pins.yaml base.vllm_commit),
# superinfer/align/overlay.list naming them, superinfer/align/tree.sha256 hashing every file of REV's vllm/, and
# REV's tests/evals/gsm8k/gsm8k_eval.py (q1_gsm8k.sh's scorer). On the node: untar into an empty dir, then
# `VENV_PY=<runtime venv>/bin/python bash superinfer/align/node_check.sh --overlay` there (docs/b-base.md).
set -eu
cd "$(git rev-parse --show-toplevel)"
REV=${1:?usage: pack_overlay.sh REV OUT.tgz} OUT=${2:?usage: pack_overlay.sh REV OUT.tgz}
pin() { grep -m1 -E "^[[:space:]]*$1:" superinfer/pins.yaml | sed -E "s/^[[:space:]]*$1:[[:space:]]*//; s/[[:space:]]*#.*//; s/[[:space:]]+$//"; }
IMPORT=$(pin import_commit) BASE=$(pin vllm_commit)
git merge-base --is-ancestor "$IMPORT" "$REV" || { echo "PACK FAIL: $REV does not descend from import $IMPORT"; exit 1; }
git cat-file -e "$BASE^{commit}" 2>/dev/null || git fetch -q --depth 1 https://github.com/vllm-project/vllm.git "$BASE" \
  || { echo "PACK FAIL: cannot fetch vLLM $BASE"; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git archive "$REV" superinfer | tar -x -C "$tmp"
# the node runs this checkout's node_check.sh
git show HEAD:superinfer/align/node_check.sh > "$tmp/superinfer/align/node_check.sh"
{
  echo "# rev $(git rev-parse --short "$REV")"
  echo "# base $BASE"
  git diff --name-status --no-renames "$BASE" "$REV" -- vllm
} > "$tmp/superinfer/align/overlay.list"
mkdir "$tmp/tree"
git archive "$REV" vllm | tar -x -C "$tmp/tree"
(cd "$tmp/tree" && find vllm -type f -print0 | sort -z | xargs -0 sha256sum) > "$tmp/superinfer/align/tree.sha256"
rm -rf "${tmp:?}/tree"
mapfile -t files < <(git diff --name-only --no-renames --diff-filter=d "$BASE" "$REV" -- vllm)
[ "${#files[@]}" -eq 0 ] || git archive "$REV" "${files[@]}" | tar -x -C "$tmp"
EVAL=tests/evals/gsm8k/gsm8k_eval.py
git cat-file -e "$REV:$EVAL" 2>/dev/null && git archive "$REV" "$EVAL" | tar -x -C "$tmp"
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -czf "$OUT" -C "$tmp" .
echo "PACKED $(git rev-parse --short "$REV"): ${#files[@]} vLLM files vs ${BASE:0:9} + superinfer/ -> $OUT ($(du -h "$OUT" | cut -f1))"
