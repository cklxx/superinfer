#!/usr/bin/env bash
# CPU dry-run never imports Torch or touches a GPU. All work uses a private runtime.
set -uo pipefail
export TMPDIR=/data/tmp
H=$(cd "$(dirname "$0")" && pwd)
PY=${R31_PY:-python3}
if [ "${1:-}" = --dry-run ]; then
  (cd "$H" && sha256sum --quiet -c SHA256SUMS) || exit 2
  bash -n "$H/run.sh" || exit 2
  exec "$PY" "$H/launch.py" --dry-run
fi
exec "$PY" "$H/launch.py"
