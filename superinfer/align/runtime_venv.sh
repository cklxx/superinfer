#!/usr/bin/env bash
# runtime_venv.sh VENV: build the runtime venv (CPU + network only; never the image's site-packages, never a GPU):
# the official precompiled wheel of pins.yaml base.vllm_commit (sha256 checked) and runtime.lock.txt
# (--require-hashes --no-deps). Then overlay this branch with VENV_PY=VENV/bin/python node_check.sh --overlay.
# From si-gemm's run-43 b_install.sh. Env: RUNTIME_PY (venv base python, default python3), RUNTIME_INDEX_URL,
# RUNTIME_NO_GITHUB=1 (local CPU test only: skip the GitHub-hosted FlashInfer jit/cubin wheels).
# Last line: RUNTIME-VENV PASS, else rc != 0.
export TMPDIR=${TMPDIR:-/data/tmp}
set -euo pipefail
AD=$(cd "$(dirname "$0")" && pwd)
VB=${1:?usage: runtime_venv.sh VENV}
pin() { grep -m1 -E "^\s*$1:" "$AD/../pins.yaml" | sed -E "s/^\s*$1:\s*//; s/\s*#.*//"; }
URL=$(pin wheel) SHA=$(pin wheel_sha256)
WHEEL=$(basename "$URL" | sed 's/%2B/+/')
# The image's env carries uv settings for its own build (UV_OVERRIDE broke --require-hashes on run 40): drop them.
for v in $(compgen -e | grep '^UV_'); do unset "$v"; done
export UV_CACHE_DIR=${RUNTIME_UV_CACHE:-$VB.uvcache} UV_HTTP_TIMEOUT=500 UV_NO_CONFIG=1
[ ! -e "$VB" ] || { echo "RUNTIME-VENV FAIL: $VB exists"; exit 1; }
DL=$VB.dl
mkdir -p "$DL"
command -v uv > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$DL/uv" UV_NO_MODIFY_PATH=1 sh; export PATH="$DL/uv:$PATH"; }
[ -f "$DL/$WHEEL" ] || curl -fsSL --retry 3 -o "$DL/$WHEEL" "$URL"
echo "$SHA  $DL/$WHEEL" | sha256sum -c -
sed "s#^vllm @ file://[^ ]*#vllm @ file://$DL/$WHEEL#" "$AD/runtime.lock.txt" > "$DL/lock.txt"
if [ -n "${RUNTIME_NO_GITHUB:-}" ]; then
  awk '/^flashinfer-(jit-cache|cubin)/{skip=1; next} skip && /^    --hash/{next} {skip=0; print}' "$DL/lock.txt" > "$DL/lock.local" \
    && mv "$DL/lock.local" "$DL/lock.txt"
fi
uv venv -q --python "${RUNTIME_PY:-$(command -v python3)}" "$VB"
uv pip install -q --python "$VB/bin/python" --require-hashes --no-deps \
  --index-url "${RUNTIME_INDEX_URL:-https://pypi.org/simple}" --extra-index-url https://download.pytorch.org/whl/cu130 \
  --index-strategy unsafe-best-match -r "$DL/lock.txt"
echo "RUNTIME-VENV PASS: $VB ($("$VB/bin/python" -I -c 'import importlib.metadata as m; print(m.version("vllm"))'))"
