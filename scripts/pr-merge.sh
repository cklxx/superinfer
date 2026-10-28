#!/usr/bin/env bash
# pr-merge.sh BRANCH SHA "TITLE" "BODY" — open one PR on cklxx/superinfer (private) for exactly SHA, merge it with a
# merge commit, delete the remote branch, fast-forward the local main checkout, push main to `amd`
# (metalopscloud/superinfer) as well. Coordinator use only. Run from the main checkout (/home/ckl/projects/superinfer).
#   exit 0 PR-MERGED, 1 PR-MERGE FAIL, 3 PR-MERGE NOOP (SHA already on main)
set -uo pipefail
B=$1 SHA=$2 TITLE=$3 BODY=$4
REPO=cklxx/superinfer
cd /home/ckl/projects/superinfer || exit 1
fail() { echo "PR-MERGE FAIL $B $SHA: $*"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || fail "main checkout has uncommitted changes"
[ "$(git rev-parse --abbrev-ref HEAD)" = main ] || fail "main checkout is not on main"
git fetch -q origin main || fail "fetch"
git merge --ff-only -q origin/main || fail "local main diverged from origin/main"
full=$(git rev-parse --verify --quiet "$SHA^{commit}") || fail "unknown commit"
[ "$(git rev-list --count "origin/main..$full")" -gt 0 ] || { echo "PR-MERGE NOOP $B: $SHA is already on main"; exit 3; }
# docs/core-standards.md (the user, 2026-10-28: core standards firmly established and enforced): a PR touching the core
# carries the five-heading body; docs-only changes are exempt
CORE_RE='^(superinfer/mpk/|scripts/mirage-native-patches/|scripts/gate\.sh|scripts/build-mirage-native\.sh|scripts/node-)'
if git diff --name-only "origin/main...$full" | grep -qE "$CORE_RE"; then
  for h in 'What:' 'Switch:' 'Proof:' 'Mutant:' 'Not verified:'; do
    grep -q "^$h" <<<"$BODY" || fail "core PR body lacks '$h' (docs/core-standards.md, PR body template)"
  done
fi
git push -q -f origin "$full:refs/heads/$B" || fail "push"
url=$(gh pr list --repo "$REPO" --head "$B" --state open --json url --jq '.[0].url')
if [ -n "$url" ]; then
  gh pr edit --repo "$REPO" "$url" --title "$TITLE" --body "$BODY" >/dev/null || fail "gh pr edit $url"
else
  url=$(gh pr create --repo "$REPO" --base main --head "$B" --title "$TITLE" --body "$BODY") || fail "gh pr create"
fi
for i in 1 2 3 4 5; do
  if gh pr merge --repo "$REPO" "$url" --merge --subject "Merge $B: $TITLE" >/dev/null 2>"/data/tmp/pr-merge-$B.err"; then ok=1; break; fi
  ok=0; sleep 3
done
[ "$ok" = 1 ] || fail "gh pr merge: $(tail -n 2 "/data/tmp/pr-merge-$B.err" | tr '\n' ' ') ($url left open)"
git push -q origin --delete "$B" 2>/dev/null || true
git fetch -q origin main && git merge --ff-only -q origin/main || fail "merged on GitHub but local fast-forward failed"
# the user (2026-10-27 14:3x): both remotes get main; a fast-forward only, never forced
amd=pushed; git push -q amd main 2>"/data/tmp/pr-merge-amd.err" || amd="NOT pushed ($(tail -n 1 /data/tmp/pr-merge-amd.err))"
echo "PR-MERGED $B $(git rev-parse --short "$full") via $url; main now $(git rev-parse --short main); amd $amd"
