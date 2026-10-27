#!/usr/bin/env bash
# safety net: destroy instance 57932364 at T0+130 min unless already gone; only if its label is mpk-four-20261027
sleep $(( 1793086031 + 7800 - $(date -u +%s) ))
label=$(vastai show instance 57932364 --raw 2>/dev/null | jq -r '.label // empty')
if [ "$label" = "mpk-four-20261027" ]; then echo "$(date) destroying 57932364 (label $label)"; vastai destroy instance 57932364; else echo "$(date) not destroying: label '$label'"; fi
