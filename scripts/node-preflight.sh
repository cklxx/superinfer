#!/bin/bash
# Node preflight: docs/boot-execution.md §S0.0 checked in order, one line per check. Run before S0 on the rented node.
# Checks 7-8 are the W4A8 ones (docs/checklist-w4a8-mpk.md G5): for the single-card smoke pass the fixture dir as $1.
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

# 7. the packed SM90 operand tasks are in the built core (patch 0004; task 1, docs/reports/task1-packed-operand.md)
core="$RT/_native/$CORE_SO"
if [ -f "$core" ] && LC_ALL=C grep -aq v41_linear_packed_hopper_impl "$core" && LC_ALL=C grep -aq v41_moe_packed_hopper_impl "$core"; then
  say "packed tasks" "OK (v41_linear_packed_sm90, v41_moe_packed_sm90 in $CORE_SO)"
else say "packed tasks" "FAIL (the core has no packed SM90 task codegen) — bash scripts/build-mirage-native.sh (applies 0004)"; FAIL=1; fi

# 8. dtypes (G2): the checkpoint plans W4A8, every tensor is a release dtype, the map packs FP8/FP4 with no dtype
#    error, and the device bytes fit one card when this is the single-card fixture
if [ -n "$MODEL" ] && [ -f "$MODEL/config.json" ]; then
  dt=$("$PY" - "$MODEL" 2>&1 <<'PY' | tail -1
import sys
from superinfer.mpk.adapters.mirage.bind import device_weight_bytes
from superinfer.mpk.builders.deepseek_v4_1 import H200_HBM_BYTES, W4A8_STORAGE, build_v41_graph, releases_packed
from superinfer.mpk.builders.weights import map_parameters, open_checkpoint
index = open_checkpoint(sys.argv[1])
release = {"BF16", "F32", "F8_E4M3", "F8_E8M0", "I8"}
odd = sorted({t.dtype for t in index.tensors.values()} - release)
plan = build_v41_graph(index.config, seq_len=2048, max_new=256)
why = []
if not releases_packed(index.config) or plan.weights != "w4a8":
    why.append(f"plan weights {plan.weights}: config.json lacks the release quantization_config")
if odd:
    why.append(f"dtypes outside the release's: {odd}")
try:
    pmap = map_parameters(index, plan)
except Exception as exc:  # DtypeMismatchError and friends: one line each
    print(f"FAIL ({'; '.join(why + [f'{type(exc).__name__}: {exc}'])})")
    sys.exit()
held = device_weight_bytes(plan, pmap)
try:
    import torch
    total = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else H200_HBM_BYTES
except Exception:
    total = H200_HBM_BYTES
fmts = sorted({r.fmt for r in pmap.packed.values()})
fixture = "fixture" in index.config
if pmap.unmapped_ops:
    why.append(f"{len(pmap.unmapped_ops)} plan ops unmapped")
kept = {pmap.entries[n][1] for n in pmap.packed}
wide = sorted({k for op in plan.ops for k in op.weights if k in W4A8_STORAGE} - kept)
if wide:  # e.g. a widened BF16 checkpoint that kept the release's quantization_config
    why.append(f"BF16 where W4A8 keeps FP8/FP4: {', '.join(wide)}")
if fixture and held > 0.85 * total:
    why.append(f"fixture {held / 2**30:.2f} GiB on the device exceeds 0.85 x {total / 2**30:.1f} GiB")
scope = "fits one card" if held <= 0.85 * total else "more than one card: the single-card smoke runs the fixture"
print(f"FAIL ({'; '.join(why)})" if why else
      f"OK (w4a8 plan, {len(pmap.packed)} packed tensors {'/'.join(fmts)}, {held / 2**30:.2f} GiB on the device, {scope})")
PY
)
  case "$dt" in
    OK*) say "dtypes" "$dt" ;;
    *) say "dtypes" "$dt — docs/checklist-w4a8-mpk.md G1/G2: scripts/convert-w4a8.py, or the fixture: python -m superinfer.mpk.builders.fixture --write DIR"; FAIL=1 ;;
  esac
else
  say "dtypes" "SKIPPED (pass the model or fixture dir as \$1)"; FAIL=1
fi

echo
[ "$FAIL" = "0" ] && echo "NODE-PREFLIGHT: PASS" || echo "NODE-PREFLIGHT: FAIL"
exit "$FAIL"
