# third_party

`mirage_mpk/` is mirage-project/mirage (branch `mpk`) vendored verbatim: upstream code only, one source line per
file, checked by `tests/server/kernels/test_mpk.py`. Our own MPK code lives in `superinfer/mpk/builders/`. Nothing
else may be added under `mirage_mpk/`, including a README: upstream has one at that path, so a local note there
fails the byte-equality test.
