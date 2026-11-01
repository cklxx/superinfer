# Attention early-gather prototype: local evidence

Measurement branch `si-attn/front-g1`; frozen prediction is CLAIMS record 6
(amd #36, merged before the local GPU checks).

- `local-smoke.log`: MEASURED RTX 4070 Ti SUPER functional check, every
  variant and all four points, with short graph/mark smoke loops. Exact
  equality includes out/orot/z, the full SWA cache and mHC outputs. Its
  timing and printed performance verdict are **not an H200 result**; SM89
  uses global gather scratch and cannot exercise T1's SM-count gate.
- `local-mutant.log`: MEASURED v9 (no slot repair) finishes with out/orot/z
  mismatches. The complete cache and mHC outputs remain identical.
- `sass-check.txt`: MEASURED entire SM90 baseline SASS dump equals main;
  instruction/code-size and STL/LDL counts for baseline, variants and tail
  probe. Compiled locally for SM90, not executed on H200.
- `dry-run.log`: CPU stubs of success and six failure paths, real overlay
  verification against a pristine private copy of the pinned image.
- `pack-check.log`: no required path from the previous measurement pack
  was dropped. The prior index-logits script is retained for that contract.

The tail probe is a separately compiled baseline with only the post-teardown
mark added: baseline register count and shared allocation, not the enlarged
experimental kernel. Raw local timing arrays and complete disassemblies are
in `/data/tmp/si-attn-scratch/front`; the delivery bundle includes compressed
SM90 SASS. `precommit6.log` and `precommit7.log` there passed, with actionlint
and check-torch-cuda-call explicitly skipped for this measurement branch.

Not verified locally: SM90 bulk copies, H200 T1 scheduling, H200 latency,
serving accuracy, gsm8k, long-context retrieval, or end-to-end throughput.
The H200 pack repeats equality and the mutant on the real SM90 path before
any performance conclusion can be accepted. E1 and F1 chunking are omitted.
