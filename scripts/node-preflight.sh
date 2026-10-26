#!/bin/bash
# Node preflight: docs/boot-execution.md §S0.0 checked in order, one line per check. Run before S0 on the rented node.
# Each FAIL names the S0.0 command that fixes it. Exit 0 only when every check holds.
set -u
MODEL="${1:-}"
FAIL=0
PY=.venv/bin/python
RT=superinfer/mpk/adapters/mirage/runtime
say() { printf '%-22s %s\n' "$1" "$2"; }

# 1. flashinfer with the two symbols the kernel table gates on (S0.0 row 1)
if $PY - >/dev/null 2>&1 <<'PY'
import importlib, sys
m = importlib.import_module("flashinfer.mla")
sys.exit(0 if all(hasattr(m, n) for n in ("BatchMLAPagedAttentionWrapper", "MLAPlanMetadata")) else 1)
PY
then say "flashinfer.mla" "OK (both symbols present)"
else say "flashinfer.mla" "FAIL — uv pip install --python $PY flashinfer-python==0.7.2.post1; attention stays torch without it"; FAIL=1; fi

# 2. z3-solver 4.16.x, imported by the copied runtime (S0.0 row 2)
z3v=$($PY -c "import z3; print(z3.get_version_string())" 2>/dev/null)
if [[ "$z3v" == 4.16.* ]]; then say "z3-solver" "OK ($z3v)"
else say "z3-solver" "FAIL (got '${z3v:-not importable}') — uv pip install --python $PY z3-solver==4.16.0.0"; FAIL=1; fi

# 3. the four native artefacts (S0.0 row 4)
CORE_SO=core.cpython-312-x86_64-linux-gnu.so
sizes=() missing=()
for f in _native/lib/libabstract_subexpr.so _native/lib/libformal_verifier.so deps _native/$CORE_SO; do
  p="$RT/$f"
  if [[ "$f" == deps ]]; then
    if [[ -d "$p/cutlass" && -d "$p/json" && -d "$p/z3" ]]; then sizes+=("deps/=$(du -sb "$p" | cut -f1)")
    else missing+=("deps/{cutlass,json,z3}"); fi
  elif [[ -f "$p" ]]; then sizes+=("$(basename "$f")=$(stat -c %s "$p")")
  else missing+=("$(basename "$f")"); fi
done
if [ "${#missing[@]}" = 0 ]; then say "native artefacts" "OK (${sizes[*]})"
else say "native artefacts" "FAIL (missing ${missing[*]}) — bash scripts/build-mirage-native.sh"; FAIL=1; fi

# 4. native import: persistent_kernel imports and the adapter bind reports no reason (S0.0 row 5)
why=$($PY - 2>&1 <<'PY' | tail -1
from pathlib import Path
from superinfer.mpk.adapters.mirage.bind import _mirage_unavailable
from superinfer.mpk.adapters.mirage.runtime import RUNTIME_ROOT
why = _mirage_unavailable(Path(RUNTIME_ROOT))  # checks the CUDA device before it imports the native module
if why is None:
    try:
        import superinfer.mpk.adapters.mirage.runtime.persistent_kernel  # noqa: F401
    except Exception as exc:
        why = f"persistent_kernel does not import: {type(exc).__name__}: {exc}"
print(str(why).replace("\n", " "))
PY
)
if [ "$why" = "None" ]; then say "native import" "OK (the adapter's _mirage_unavailable is None)"
else say "native import" "FAIL ($why) — S0.0 rows 2-4, then bash scripts/build-mirage-native.sh"; FAIL=1; fi

# 5. a CUDA device that is actually SM90
cc=$($PY -c "import torch; print('%d.%d' % torch.cuda.get_device_capability(0) if torch.cuda.is_available() else 'none')" 2>/dev/null)
if [[ "$cc" == 9.* ]]; then say "sm90 device" "OK (compute capability $cc)"
else say "sm90 device" "FAIL (compute capability ${cc:-unknown}) — the sheet is written for H200 (SM90) only"; FAIL=1; fi

# 6. checkpoint complete enough for S3 (weights and tokenizer); V4.1-Flash also by its index (S0.0 row 6)
if [ -n "$MODEL" ] && [ -d "$MODEL" ]; then
  shards=$(ls "$MODEL"/*.safetensors 2>/dev/null | wc -l)
  tok=$([ -f "$MODEL/tokenizer.json" ] || [ -f "$MODEL/tokenizer.model" ] && echo yes || echo no)
  cfg=$([ -f "$MODEL/config.json" ] && echo yes || echo no)
  if [ "$shards" -gt 0 ] && [ "$tok" = yes ] && [ "$cfg" = yes ]; then
    if [[ "$(basename "$(realpath "$MODEL")")" == *DeepSeek-V4.1-Flash* ]]; then
      idx=$($PY -c "from superinfer.mpk.builders.weights import open_checkpoint as o; i=o('$MODEL'); print(len(i.shards), i.total_bytes)" 2>&1 | tail -1)
      if [ "$idx" = "48 510286023000" ]; then say "checkpoint" "OK (48 shards, 510286023000 bytes, tokenizer yes, config yes)"
      else say "checkpoint" "FAIL (open_checkpoint: '$idx', expected '48 510286023000') — docs/checkpoint-v41.md: DeepSeek-V4.1-Flash-1017 @ 1bae0e10, then $PY -c \"from superinfer.mpk.builders.weights import open_checkpoint as o; i=o('\$M'); print(len(i.shards), i.total_bytes)\""; FAIL=1; fi
    else
      say "checkpoint" "OK ($shards shards, tokenizer yes, config yes)"
    fi
  else
    say "checkpoint" "FAIL (shards=$shards tokenizer=$tok config=$cfg) — S3 needs all three"; FAIL=1
  fi
else
  say "checkpoint" "SKIPPED (pass the model dir as \$1; S3 needs it)"; FAIL=1
fi

echo
[ "$FAIL" = "0" ] && echo "NODE-PREFLIGHT: PASS" || echo "NODE-PREFLIGHT: FAIL"
exit "$FAIL"
