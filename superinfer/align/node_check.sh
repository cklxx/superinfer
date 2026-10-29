#!/usr/bin/env bash
# node_check.sh [--overlay]: run inside the vllm/vllm-openai container on a node, from a checkout of this branch.
#   1. every file of the pinned image's vLLM and kernel packages (image-files.sha256, taken from the verified image
#      befccf0e...) must be present and byte-identical here, so the node runs the pinned image and nothing else;
#   2. with --overlay, copy the vLLM files this checkout changes vs the import commit into site-packages (deleting
#      the ones it deletes), then re-hash: exactly the overlaid files may differ, nothing else.
# Also prints the GPU / driver / topology facts a result needs. exit 0 ALIGN-NODE PASS, 1 FAIL
set -u
cd "$(dirname "$0")/../.." || exit 1
SP=${SITE_PACKAGES:-/usr/local/lib/python3.12/dist-packages}
LIST=superinfer/align/image-files.sha256
fail() { echo "ALIGN-NODE FAIL: $*"; exit 1; }
[ -f "$LIST" ] || fail "missing $LIST"

check() {  # -> prints mismatching relative paths
  (cd "$SP" && sha256sum --quiet -c - 2>/dev/null < "$OLDPWD/$LIST" | sed -E 's/: (FAILED|FAILED open or read)$//')
}
bad=$(check)
[ -z "$bad" ] || fail "$(echo "$bad" | wc -l) image files differ before any overlay (first: $(echo "$bad" | head -3 | tr '\n' ' '))"
echo "image: $(wc -l < "$LIST") files of vllm + kernel packages identical to the pinned image"

if [ "${1:-}" = --overlay ]; then
  IMPORT=$(grep -m1 -E '^\s*import_commit:' superinfer/pins.yaml | sed -E 's/^\s*import_commit:\s*//; s/\s*#.*//')
  git cat-file -e "$IMPORT" 2>/dev/null || fail "checkout lacks the import commit $IMPORT (clone with history)"
  outside=$(git diff --name-only "$IMPORT" HEAD -- . ':!superinfer' ':!third_party' ':!vllm' | head -5)
  [ -z "$outside" ] || echo "WARNING: changes outside vllm/ are not overlaid (need a build): $outside"
  expect=$(mktemp)
  git diff --name-status --no-renames "$IMPORT" HEAD -- vllm | while read -r st f; do
    if [ "$st" = D ]; then rm -f "$SP/$f"; else mkdir -p "$SP/$(dirname "$f")" && cp "$f" "$SP/$f"; fi
    echo "$f"
  done | sort > "$expect"
  got=$(check | sort)
  # every listed file that differs now must be one we overlaid; new files are not in the list, so check them too
  extra=$(comm -23 <(echo "$got" | sed '/^$/d') "$expect")
  [ -z "$extra" ] || fail "files differ that the overlay did not touch: $extra"
  while read -r f; do [ -z "$f" ] || [ ! -f "$f" ] || cmp -s "$f" "$SP/$f" || fail "overlay of $f did not land"; done < "$expect"
  echo "overlay: $(wc -l < "$expect") vLLM files from $(git rev-parse --short HEAD) (vs import $IMPORT), nothing else changed"
fi

python3 - <<'EOF'
import importlib.metadata as m
for p in ("vllm", "torch", "triton", "flashinfer-python", "humming-kernels", "tilelang", "apache-tvm-ffi",
          "nvidia-cutlass-dsl", "quack-kernels", "tokenspeed-mla"):
    try:
        print(f"package {p} {m.version(p)}")
    except m.PackageNotFoundError:
        print(f"package {p} MISSING")
EOF
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | sort | uniq -c
nvidia-smi topo -m 2>/dev/null | sed -n '1,9p'
echo "ALIGN-NODE PASS"
