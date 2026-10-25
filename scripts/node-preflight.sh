#!/bin/bash
# Node preflight: the three things that decide whether the money buys a result.
# Run before S0 on the rented node. Exit 0 only when all three hold.
set -u
MODEL="${1:-}"
FAIL=0
say() { printf '%-22s %s\n' "$1" "$2"; }

# 1. flashinfer with the two symbols the kernel table gates on
if .venv/bin/python - <<'PY' 2>/dev/null
import importlib, sys
m = importlib.import_module("flashinfer.mla")
need = ("BatchMLAPagedAttentionWrapper", "MLAPlanMetadata")
missing = [n for n in need if not hasattr(m, n)]
print("flashinfer.mla ok" if not missing else f"missing {missing}")
sys.exit(1 if missing else 0)
PY
then say "flashinfer.mla" "OK (both symbols present)"
else say "flashinfer.mla" "FAIL — pip install flashinfer-python, then re-run; attention stays torch without it"; FAIL=1; fi

# 2. a CUDA device that is actually SM90
if .venv/bin/python - <<'PY' 2>/dev/null
import torch, sys
ok = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] == 9
print(f"devices={torch.cuda.device_count()} cc={torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None}")
sys.exit(0 if ok else 1)
PY
then say "sm90 device" "OK (compute capability 9.x)"
else say "sm90 device" "FAIL — the sheet is written for H200 (SM90) only"; FAIL=1; fi

# 3. checkpoint complete enough for S3 (weights and tokenizer)
if [ -n "$MODEL" ] && [ -d "$MODEL" ]; then
  shards=$(ls "$MODEL"/*.safetensors 2>/dev/null | wc -l)
  tok=$([ -f "$MODEL/tokenizer.json" ] || [ -f "$MODEL/tokenizer.model" ] && echo yes || echo no)
  cfg=$([ -f "$MODEL/config.json" ] && echo yes || echo no)
  if [ "$shards" -gt 0 ] && [ "$tok" = yes ] && [ "$cfg" = yes ]; then
    say "checkpoint" "OK ($shards shards, tokenizer yes, config yes)"
  else
    say "checkpoint" "FAIL (shards=$shards tokenizer=$tok config=$cfg) — S3 needs all three"; FAIL=1
  fi
else
  say "checkpoint" "SKIPPED (pass the model dir as \$1; S3 needs it)"; FAIL=1
fi

echo
[ "$FAIL" = "0" ] && echo "NODE-PREFLIGHT: PASS" || echo "NODE-PREFLIGHT: FAIL"
exit "$FAIL"
