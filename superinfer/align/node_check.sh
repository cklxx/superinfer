#!/usr/bin/env bash
# node_check.sh [--overlay]: run inside the pinned image on a node, from a checkout or an unpacked pack of this
# branch, with VENV_PY naming the runtime venv's python (the 51d2a8559 wheel + b.lock.txt, see docs/b-base.md).
#   1. every pinned package (pins.yaml python_packages, vllm included) is installed in the venv at its pinned
#      version, and every file its wheel RECORD lists still hashes to the RECORD's sha256, except the vllm/ files
#      this branch overlays;
#   2. with --overlay, copy the vllm/ files this branch changes vs the wheel's commit (pins.yaml base.vllm_commit)
#      into the venv (deleting the ones it deletes), then prove every file of this branch's vllm/ tree is
#      byte-identical in the venv. The lists come from git when base.vllm_commit is present, else from
#      superinfer/align/overlay.list and tree.sha256, written by pack_overlay.sh (nodes get a tarball, not the repo).
# Also prints the GPU / driver / topology facts a result needs. exit 0 ALIGN-NODE PASS, 1 FAIL
set -u
cd "$(dirname "$0")/../.." || exit 1
fail() { echo "ALIGN-NODE FAIL: $*"; exit 1; }
PY=${VENV_PY:?set VENV_PY to the runtime venv python}
SP=$("$PY" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') || fail "cannot run $PY"
pin() { grep -m1 -E "^\s*$1:" superinfer/pins.yaml | sed -E "s/^\s*$1:\s*//; s/\s*#.*//"; }
BASE=$(pin vllm_commit)
OLIST=superinfer/align/overlay.list TLIST=superinfer/align/tree.sha256
mkdir -p "${TMPDIR:-/tmp}" 2>/dev/null; tmp=$(mktemp -d) || fail "mktemp failed (TMPDIR=${TMPDIR:-unset})"
trap 'rm -rf "$tmp"' EXIT
# OVL = "STATUS<TAB>path" for every vllm/ file this branch changes vs the wheel; TREE = sha256sum lines of its vllm/
if git cat-file -e "$BASE^{commit}" 2>/dev/null; then
  OVL=$(git diff --name-status --no-renames "$BASE" HEAD -- vllm) OVL_REV=$(git rev-parse --short HEAD)
  git archive HEAD vllm | tar -x -C "$tmp" && (cd "$tmp" && find vllm -type f -print0 | sort -z | xargs -0 sha256sum) > "$tmp/tree"
elif [ -f "$OLIST" ] && [ -f "$TLIST" ]; then
  OVL=$(grep -v '^#' "$OLIST") OVL_REV=$(sed -n 's/^# rev //p' "$OLIST")
  cp "$TLIST" "$tmp/tree"
  shipped=$(find vllm -type f 2>/dev/null | sort | comm -23 - <(echo "$OVL" | cut -f2 | sort))
  [ -z "$shipped" ] || fail "vllm/ files not in $OLIST: $(echo "$shipped" | head -3 | tr '\n' ' ')"
else fail "no git history with $BASE and no $OLIST + $TLIST (pack with superinfer/align/pack_overlay.sh)"; fi
echo "$OVL" | cut -f2 | sed '/^$/d' > "$tmp/overlaid"

[ -n "${ALIGN_SKIP_PACKAGES:-}" ] && echo "packages: SKIPPED (ALIGN_SKIP_PACKAGES, local test only)" \
  || "$PY" -I - superinfer/pins.yaml "$tmp/overlaid" <<'EOF' || fail "packages differ from the pins (see above)"
# every pinned package must be installed at its pinned version, and every file its wheel RECORD lists must still
# hash to the RECORD's sha256 (pip writes RECORD at install time from the wheel's own hashes); vllm's overlaid
# files are exempt here and checked byte for byte against the branch tree below
import base64, hashlib, importlib.metadata as m, re, sys
pins, section = {}, None
for line in open(sys.argv[1]):
    if re.match(r"^\S", line):
        section = line.split(":")[0]
    elif section == "python_packages" and (g := re.match(r"^\s+([\w.-]+):\s*([^\s#]+)", line)):
        pins[g[1]] = g[2]
overlaid = set(open(sys.argv[2]).read().split())
# A path two installed wheels both list (e.g. a stray top-level build_backend.py)
# holds whichever was installed last; uv installs in parallel, so the winner
# varies by node. Such a file is a collision, not a modified package, when it
# matches the other wheel's RECORD hash exactly; anything else still fails.
owners = {}
for other in m.distributions():
    for f in other.files or []:
        if f.hash and f.hash.mode == "sha256":
            owners.setdefault(str(f), []).append((other.metadata["Name"] or "?", f.hash.value))
bad = 0
for name, want in pins.items():
    try:
        dist = m.distribution(name)
    except m.PackageNotFoundError:
        print(f"package {name} MISSING (pin {want})"); bad += 1; continue
    have = dist.version
    n = mism = skipped = 0
    named, shared = [], []
    for f in dist.files or []:
        if not f.hash or f.hash.mode != "sha256":
            continue
        if name == "vllm" and str(f) in overlaid:
            skipped += 1; continue
        try:
            data = f.locate().read_bytes()
        except OSError as e:
            mism += 1; named.append(f"{f} unreadable {type(e).__name__}"); continue
        n += 1
        got = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        if got != f.hash.value:
            winner = [o for o, h in owners.get(str(f), []) if h == got and o.lower() != name.lower()]
            if winner:
                shared.append(f"{f} matches {winner[0]}'s RECORD (both wheels ship it)")
            else:
                mism += 1; named.append(f"{f} hash size={len(data)}")
    ok = have == want and mism == 0
    bad += not ok
    extra = f", {skipped} overlaid" if skipped else ""
    print(f"package {name} {have} (pin {want}): {n} files, {mism} differ from RECORD{extra}{'' if ok else '  <-- FAIL'}")
    for item in named[:20]:
        print(f"  differs: {item}")
    for item in shared[:20]:
        print(f"  shared: {item}")
sys.exit(1 if bad else 0)
EOF

if [ "${1:-}" = --overlay ]; then
  outside=$(git diff --name-only "$(pin pr_commit)" HEAD -- . ':!superinfer' ':!third_party' ':!vllm' \
    ':!.pre-commit-config.yaml' 2>/dev/null | head -5)
  [ -z "$outside" ] || echo "WARNING: changes outside vllm/ are not overlaid (need a build): $outside"
  while IFS=$'\t' read -r st f; do
    if [ "$st" = D ]; then
      rm -f "$SP/$f"
      [ ! -e "$SP/$f" ] || fail "$f still present after its deletion"
    else
      mkdir -p "$SP/$(dirname "$f")" || fail "mkdir for $f"
      cp "$f" "$SP/$f" || fail "copy $f"
    fi
  done < <(echo "$OVL" | sed '/^$/d')
  bad=$(cd "$SP" && LC_ALL=C sha256sum --quiet -c - 2>/dev/null < "$tmp/tree" | sed -E 's/: (FAILED|FAILED open or read)$//')
  [ -z "$bad" ] || fail "$(echo "$bad" | wc -l) vllm/ files differ from $OVL_REV after the overlay (first: $(echo "$bad" | head -3 | tr '\n' ' '))"
  echo "overlay: $(wc -l < "$tmp/overlaid") vLLM files from $OVL_REV (vs wheel ${BASE:0:9}); all $(wc -l < "$tmp/tree") files of its vllm/ byte-identical in $SP"
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | sort | uniq -c
nvidia-smi topo -m 2>/dev/null | sed -n '1,9p'
echo "ALIGN-NODE PASS"
