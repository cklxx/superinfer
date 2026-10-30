#!/usr/bin/env bash
# pack_overlay.sh REV OUT.tgz: everything a node needs to check and overlay REV without the repo (nodes cannot clone
# it): REV's superinfer/, every vllm/ file REV changes vs the import commit, superinfer/align/overlay.list naming
# them, and REV's tests/evals/gsm8k/gsm8k_eval.py (q1_gsm8k.sh's scorer). On the node: untar into an empty dir, then
# `bash superinfer/align/node_check.sh --overlay` there.
set -eu
cd "$(git rev-parse --show-toplevel)"
REV=${1:?usage: pack_overlay.sh REV OUT.tgz} OUT=${2:?usage: pack_overlay.sh REV OUT.tgz}
IMPORT=$(grep -m1 -E '^\s*import_commit:' superinfer/pins.yaml | sed -E 's/^\s*import_commit:\s*//; s/\s*#.*//')
git merge-base --is-ancestor "$IMPORT" "$REV" || { echo "PACK FAIL: $REV does not descend from import $IMPORT"; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git archive "$REV" superinfer | tar -x -C "$tmp"
# the node runs this checkout's node_check.sh: REV's own copy may predate overlay.list (anything before #437)
git show HEAD:superinfer/align/node_check.sh > "$tmp/superinfer/align/node_check.sh"
{
  echo "# rev $(git rev-parse --short "$REV")"
  echo "# import $IMPORT"
  git diff --name-status --no-renames "$IMPORT" "$REV" -- vllm
} > "$tmp/superinfer/align/overlay.list"
mapfile -t files < <(git diff --name-only --no-renames --diff-filter=d "$IMPORT" "$REV" -- vllm)
[ "${#files[@]}" -eq 0 ] || git archive "$REV" "${files[@]}" | tar -x -C "$tmp"
EVAL=tests/evals/gsm8k/gsm8k_eval.py
git cat-file -e "$REV:$EVAL" 2>/dev/null && git archive "$REV" "$EVAL" | tar -x -C "$tmp"
tar -czf "$OUT" -C "$tmp" .
echo "PACKED $(git rev-parse --short "$REV"): ${#files[@]} vLLM files + superinfer/ -> $OUT ($(du -h "$OUT" | cut -f1))"
