# Brief — repair the merged kernel packages (worker KXREPAIR)

Main was just merged with five kernel branches. Two defects block the capability detection that the whole upgrade depends
on. Fix only these; do not add features.

Defect 1, a syntax error: `superinfer/kernels/indexer/__init__.py` fails to import.

```
superinfer.kernels.indexer: SyntaxError: unterminated string literal (detected at line 51) (__init__.py, line 51)
```

Reproduce with `.venv/bin/python -c "import superinfer.kernels.indexer"`. The file appears to carry two docstrings' worth
of text after the merge; keep one module docstring, keep every public name the tests and the table entry use
(`CANDIDATE_INDEX_IMPLS`, `candidate_mqa_logits`, `reference_candidate_mqa_logits`, `reference` helpers), delete the
duplicated prose. Do not delete a function to make the file parse.

Defect 2, the symbols the build capability looks for: `deepinfer/platform.py` gates `triton_fused_small` on the module
`superinfer.kernels.fused` exporting `norm_rope_cast` and `topk_remap`, and gates `triton_indexer` on
`superinfer.kernels.indexer` exporting `triton_candidate_mqa_logits` and `triton_paged_mqa_logits`. Right now
`python -c "import superinfer.kernels.fused"` succeeds but exports neither name, because the re-export sits behind
`hasattr(rope_cast, "norm_rope_cast")` and the topk symbol is nested one level deeper. Make the package export both names
whenever their implementations are importable, and re-export the two indexer names the same way.

Rules:

- With Triton absent (this machine), importing both packages must succeed and must simply not define the four kernel
  symbols; the capability then stays undetected, which is honest. With Triton present, all four must be defined. Prove both
  paths: run the import test as-is, and again with a stub `triton` module injected into `sys.modules`.
- No file outside `superinfer/kernels/indexer/`, `superinfer/kernels/fused/` may change. `deepinfer/**` is forbidden; a
  table or capability change goes to `docs/CHANGE-REQUESTS.md`.
- One black-box test at most: it asserts the two import outcomes above and the four symbol names.

Acceptance, paste the output:

```sh
.venv/bin/python -c "import superinfer.kernels.indexer, superinfer.kernels.fused; print('imports clean')"
.venv/bin/python -m pytest -q tests | tail -1
```

Branch `kx-repair` from main. Small commits naming the defect. Do not push, do not merge.
