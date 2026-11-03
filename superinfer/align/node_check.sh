#!/usr/bin/env bash
# node_check.sh [--overlay]: run inside the vllm/vllm-openai container on a node, from a checkout of this branch.
#   1. every file of the pinned image's vLLM and kernel packages (image-files.sha256, taken from the verified image
#      befccf0e...) must be present and byte-identical here, so the node runs the pinned image and nothing else;
#   2. with --overlay, copy the vLLM files this checkout changes vs the import commit into site-packages (deleting
#      the ones it deletes), then re-hash: exactly the overlaid files may differ, nothing else. The changed-file list
#      comes from git when the import commit is present, else from superinfer/align/overlay.list, written by
#      pack_overlay.sh (nodes get a tarball, not the repo).
# Also prints the GPU / driver / topology facts a result needs. exit 0 ALIGN-NODE PASS, 1 FAIL
set -u
cd "$(dirname "$0")/../.." || exit 1
SP=${SITE_PACKAGES:-/usr/local/lib/python3.12/dist-packages}
LIST=superinfer/align/image-files.sha256
fail() { echo "ALIGN-NODE FAIL: $*"; exit 1; }
IMPORT=$(grep -m1 -E '^\s*import_commit:' superinfer/pins.yaml | sed -E 's/^\s*import_commit:\s*//; s/\s*#.*//')
OLIST=superinfer/align/overlay.list
if [ "${1:-}" = --overlay ]; then  # OVL = "STATUS<TAB>path" for every vllm/ file this checkout changes vs the import
  if git cat-file -e "$IMPORT" 2>/dev/null; then
    OVL=$(git diff --name-status --no-renames "$IMPORT" HEAD -- vllm) OVL_REV=$(git rev-parse --short HEAD)
  elif [ -f "$OLIST" ]; then
    OVL=$(grep -v '^#' "$OLIST") OVL_REV=$(sed -n 's/^# rev //p' "$OLIST")
    shipped=$(find vllm -type f 2>/dev/null | sort | comm -23 - <(echo "$OVL" | cut -f2 | sort))
    [ -z "$shipped" ] || fail "vllm/ files not in $OLIST: $(echo "$shipped" | head -3 | tr '\n' ' ')"
  else fail "no git history with import $IMPORT and no $OLIST (pack with superinfer/align/pack_overlay.sh)"; fi
fi
[ -f "$LIST" ] || fail "missing $LIST"

check() {  # -> prints mismatching relative paths
  (cd "$SP" && LC_ALL=C sha256sum --quiet -c - 2>/dev/null < "$OLDPWD/$LIST" | sed -E 's/: (FAILED|FAILED open or read)$//')
}
bad=$(check)
if [ -n "$bad" ] && [ "${1:-}" = --overlay ]; then
  # re-run on an already overlaid container: a file may differ only if it is this branch's version of it
  mine=$(echo "$OVL" | cut -f2)
  bad=$(echo "$bad" | while read -r f; do
    echo "$mine" | grep -qxF "$f" && [ -f "$f" ] && cmp -s "$f" "$SP/$f" && continue
    echo "$f"; done)
fi
[ -z "$bad" ] || fail "$(echo "$bad" | wc -l) image files differ before any overlay (first: $(echo "$bad" | head -3 | tr '\n' ' '))"
echo "image: $(wc -l < "$LIST") files of vllm + kernel packages identical to the pinned image"

if [ "${1:-}" = --overlay ]; then
  if git cat-file -e "$IMPORT" 2>/dev/null; then
    outside=$(git diff --name-only "$IMPORT" HEAD -- . ':!superinfer' ':!third_party' ':!vllm' ':!.pre-commit-config.yaml' | head -5)
    [ -z "$outside" ] || echo "WARNING: changes outside vllm/ are not overlaid (need a build): $outside"
  fi
  expect=$(mktemp) || fail "mktemp failed (TMPDIR=${TMPDIR:-unset}): nothing overlaid"
  echo "$OVL" | sed '/^$/d' | while IFS=$'\t' read -r st f; do
    if [ "$st" = D ]; then rm -f "$SP/$f"; else mkdir -p "$SP/$(dirname "$f")" && cp "$f" "$SP/$f"; fi
    echo "$f"
  done | sort > "$expect" || fail "overlay copy failed"
  want=$(echo "$OVL" | sed '/^$/d' | wc -l)
  [ "$(wc -l < "$expect")" = "$want" ] || fail "overlaid $(wc -l < "$expect") of $want listed files"
  got=$(check | sort)
  # every listed file that differs now must be one we overlaid; new files are not in the list, so check them too
  extra=$(comm -23 <(echo "$got" | sed '/^$/d') "$expect")
  [ -z "$extra" ] || fail "files differ that the overlay did not touch: $extra"
  while read -r f; do [ -z "$f" ] || [ ! -f "$f" ] || cmp -s "$f" "$SP/$f" || fail "overlay of $f did not land"; done < "$expect"
  echo "overlay: $(wc -l < "$expect") vLLM files from $OVL_REV (vs import $IMPORT), nothing else changed"
fi

[ -n "${ALIGN_SKIP_PACKAGES:-}" ] && echo "packages: SKIPPED (ALIGN_SKIP_PACKAGES, local test only)" || python3 - superinfer/pins.yaml <<'EOF' || fail "kernel packages differ from the pins (see above)"
# every pinned package must be installed at its pinned version, and every file its wheel RECORD lists must still
# hash to the RECORD's sha256 (pip writes RECORD at install time from the wheel's own hashes)
import base64, hashlib, importlib.metadata as m, re, sys
pins, section = {}, None
for line in open(sys.argv[1]):
    if re.match(r"^\S", line):
        section = line.split(":")[0]
    elif section == "python_packages" and (g := re.match(r"^\s+([\w.-]+):\s*([^\s#]+)", line)):
        pins[g[1]] = g[2]
bad = 0
for name, want in pins.items():
    try:
        dist = m.distribution(name)
    except m.PackageNotFoundError:
        print(f"package {name} MISSING (pin {want})"); bad += 1; continue
    have = dist.version
    n = mism = 0
    for f in dist.files or []:
        if not f.hash or f.hash.mode != "sha256":
            continue
        try:
            data = f.locate().read_bytes()
        except OSError:
            mism += 1; continue
        n += 1
        mism += base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode() != f.hash.value
    ok = (have == want or have.startswith(want + "+")) and mism == 0
    bad += not ok
    print(f"package {name} {have} (pin {want}): {n} files, {mism} differ from RECORD{'' if ok else '  <-- FAIL'}")
sys.exit(1 if bad else 0)
EOF
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | sort | uniq -c
nvidia-smi topo -m 2>/dev/null | sed -n '1,9p'
echo "ALIGN-NODE PASS"
