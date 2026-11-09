# Vendored replay inputs

`deepseek_v41_encoding.py` is a byte-identical copy of
`vllm/tokenizers/deepseek_v41_encoding.py`, shipped by
`scripts/aa-session-sxm.sh` in `tools.tgz` and passed to
`replay_traces.py --encoder`. It cannot live under `vllm/` in the session pack:
`superinfer/align/node_check.sh --overlay` fails on any `vllm/` file that the
wheel overlay does not list, and this file is unchanged from the wheel's commit.
Its sha256 is the trace manifest's `inputs.encoder.sha256`; edit both copies
together or the pack preflight fails.
