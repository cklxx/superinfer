#!/usr/bin/env bash
# Merge one worker branch into main, fast-forward only. Every refusal is an error, never a silent success:
#   exit 1  MERGE FAIL   the branch is missing, main is frozen, the branch is not rebased on main, or it changes
#                        a path another owner holds (docs/owners.tsv on main)
#   exit 3  MERGE NOOP   the branch exists and is 0 commits ahead: nothing merged; a loop must not count it
#   exit 0  MERGED       main now equals the branch tip
#
#   scripts/merge-branch.sh BRANCH OWNER          # MAIN=main by default
set -uo pipefail
BRANCH=${1:-} OWNER=${2:-}
MAIN=${MAIN:-main}
[[ -n "$BRANCH" && -n "$OWNER" ]] || { echo "usage: $0 BRANCH OWNER" >&2; exit 2; }
fail() { echo "MERGE FAIL $BRANCH: $*"; exit 1; }

tip=$(git rev-parse --verify --quiet "refs/heads/$BRANCH^{commit}") \
  || fail "no local branch '$BRANCH' (a missing branch is 0 ahead too; that is not a merge)"
base=$(git rev-parse --verify --quiet "refs/heads/$MAIN^{commit}") || fail "no branch '$MAIN'"
if git cat-file -e "$base:FREEZE" 2>/dev/null; then
  fail "$MAIN is frozen: $(git show "$base:FREEZE" | head -n1)"
fi
ahead=$(git rev-list --count "$base..$tip")
if [ "$ahead" = 0 ]; then echo "MERGE NOOP $BRANCH: 0 commits ahead of $MAIN; nothing merged"; exit 3; fi
git merge-base --is-ancestor "$base" "$tip" \
  || fail "not rebased on $MAIN $(git rev-parse --short "$base"): git rebase $MAIN $BRANCH, rerun the tests, push"

owners=$(git show "$base:docs/owners.tsv" 2>/dev/null | grep -v '^#' | grep .) || fail "no docs/owners.tsv on $MAIN"
foreign=()
while IFS= read -r path; do
  holder=""
  while IFS=$'\t' read -r glob who; do
    # shellcheck disable=SC2053  # the glob is meant to match
    if [[ "$path" == $glob ]]; then holder=$who; break; fi
  done <<< "$owners"
  [[ "$holder" == "*" || "$holder" == "$OWNER" ]] || foreign+=("$path ($holder)")
done < <(git diff --name-only "$base" "$tip")
[ ${#foreign[@]} = 0 ] || fail "$OWNER changes paths it does not own: ${foreign[*]}"

# Fast-forward main where it is checked out (so that worktree is not left stale), else move the ref atomically.
wt=$(git worktree list --porcelain | awk -v ref="refs/heads/$MAIN" '/^worktree /{w=substr($0, 10)} $0 == "branch " ref {print w}')
if [ -n "$wt" ]; then
  git -C "$wt" merge --ff-only --quiet "$tip" || fail "fast-forward of $MAIN in $wt failed (local changes there?)"
else
  git update-ref "refs/heads/$MAIN" "$tip" "$base" || fail "$MAIN moved during the merge; rerun"
fi
[ "$(git rev-parse "refs/heads/$MAIN")" = "$tip" ] || fail "$MAIN is not at $BRANCH's tip after the merge"
echo "MERGED $BRANCH: $ahead commit(s), $MAIN now $(git rev-parse --short "$tip")"
