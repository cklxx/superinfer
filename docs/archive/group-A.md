# Group A report

Worktree: `/home/ckl/projects/superinfer-wt/A`, branch `group-A`.
Measured baseline: `a96d390` (the supplied worktree HEAD).
Python: local `.venv`, CPython 3.12.13, installed from unchanged `requirements-server.txt`.

## 1. Tasks done

- **T-A1:** Added reusable `async check_engine(make_engine)` in `tests/server/engine_contract.py`.
  The synchronous factory returns a fresh engine; await the checker in the caller's event loop.
  It checks all six frozen contract items, lifecycle, accounting alignment and resource cleanup.
  Stub conformance passes for UNIFIED, PREFILL, DECODE and ROUTER roles. The stub now rejects
  disaggregation on non-PD roles. Iterator close already used `finally` cleanup; the new suite
  verifies it removes the running request, frees its load and prevents later output/abort.
  Stub logprobs now include requested alternatives, and explicit stop ids survive `ignore_eos`.
- **T-A2:** Implemented all four conversions: strict base64 decoding, immutable sampling and
  disaggregation conversion, all nine finish-reason mappings, native chunk/logprob/usage conversion.
- **T-A3:** Implemented native JSON/SSE generation, abort and cache flush. Added first-step error
  handling before headers, duplicate-ID checks, role validation, cumulative usage, server stop-id
  enforcement, readiness/busy rejection, and cancellation-safe iterator cleanup. Real TCP tests
  verify abort, duplicate rejection, busy flush and disconnect cleanup against StubEngine.
- **T-A4:** Existing engine import guard remains unchanged and passes. No heavy imports added.
- **T-A5:** Implemented both OpenAI handlers against the frozen TokenizerManager signature.
  Covers JSON/SSE, reasoning, interleaved tool fragments, usage tails, chat/legacy logprobs and
  error finishes. HTTP serialization passes with frozen GenerationEvent test doubles. Exactly
  two real-manager tests retain `@pytest.mark.seam` and skip while B's constructor is unfilled.
  With the supplied B stubs, valid OpenAI generation still returns 501 with `code="group B"`;
  real end-to-end OpenAI generation is waiting on B, as permitted by the worker brief.

## 2. Tests added; counts before and after

- Baseline gate: **75 passed** (75 collected).
- Final gate: **144 passed, 2 skipped** (146 collected).
- HTTP directory: **0 -> 74 collected**, **72 passed, 2 skipped**.
- Added 4 stub conformance cases, 30 protocol cases, 13 native HTTP cases and 27 OpenAI HTTP
  cases (including the two skipped seam cases).
- Removed the three obsolete native/command 501 cases from the skeleton test. The two remaining
  dependency cases check B's tagged 501 or a successful response after B lands. All strict-body
  and rejected-field tests remain.
- The one warning is Starlette TestClient's upstream anyio BlockingPortal deprecation.

## 3. Acceptance command and actual result

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/http && ! grep -rn 'NotImplementedError("group A")' superinfer/
```

**Exit code: 0.** Actual output tail (warning text omitted):

```text
imported 33 modules
8 routes
144 passed, 2 skipped, 1 warning in 2.40s
72 passed, 2 skipped, 1 warning in 1.51s
```

The final grep produced no output. Other groups' 110 tagged placeholders remain untouched.
No GPU execution or real-model behavior is claimed. Only this worktree was modified; read-only
`git -C /home/ckl/projects/superinfer status --short` was empty before and after implementation.

## 4. Files changed and line counts

Relative to `a96d390`; additions/deletions and final file length:

| File | Added | Removed | Final lines |
|---|---:|---:|---:|
| `docs/api.md` | 3 | 0 | 255 |
| `superinfer/engine/stub.py` | 12 | 2 | 115 |
| `superinfer/server/app.py` | 339 | 12 | 494 |
| `superinfer/server/protocol.py` | 48 | 5 | 510 |
| `tests/server/conftest.py` | 10 | 0 | 33 |
| `tests/server/engine_contract.py` | 92 | 0 | 92 |
| `tests/server/http/test_conformance.py` | 12 | 0 | 12 |
| `tests/server/http/test_native_routes.py` | 183 | 0 | 183 |
| `tests/server/http/test_openai_routes.py` | 240 | 0 | 240 |
| `tests/server/http/test_protocol.py` | 79 | 0 | 79 |
| `tests/server/test_skeleton_routes.py` | 7 | 7 | 75 |
| `docs/reports/group-A.md` | 105 | 0 | 105 |

Implementation commits: `4dbc4c2` (T-A1), `659f98f` (T-A2), `4301174` (T-A3),
`af44b3a` (T-A5 and final error-path checks). T-A4 passed throughout.

## 5. CHANGE-REQUESTS entries

None. Frozen signatures, dataclass fields, enums, OpenAPI schema and eight-route table are unchanged.
No other groups' production paths or launch builders were edited.

## 6. Waiting on

- **Group B / T-B5:** TokenizerManager and its text pipeline, for the two real OpenAI seam tests.
  Test doubles establish HTTP serialization only, not tokenizer/template/parser correctness.
- **D-3, D-6, D-12, D-15, D-16:** Open owner decisions deferred to the H200 round. None blocked
  this CPU scope; no implementation or hardware claims are made for them.
- Native engines must honor their frozen terminal-delta contract. If a producer throws after
  headers without supplying a native finish reason, the connection fails and cleanup still runs;
  the HTTP layer does not invent an enum value or introduce an undocumented SSE payload.

## 7. Skeleton defect caught and fixed

The exact required `.venv/bin/pytest` console entry point failed immediately with
`ModuleNotFoundError: No module named 'superinfer'`, although `scripts/gate.sh` passed because it
uses `python -m pytest`. The uninstalled source tree was absent from the console entry point's
import path. Added the worktree root to `sys.path` in the owned top-level
`tests/server/conftest.py`; both invocation forms now pass. This changes no packaging files and
adds no child conftest that could shadow the shared fixtures.
