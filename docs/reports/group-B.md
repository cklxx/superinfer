# Group B: text pipeline report

## 1. Tasks done

- **T-B1:** incremental UTF-8 detokenizer and stop-string holdback. Valid UTF-8 never
  emits replacement characters mid-stream; incomplete tails flush once. Stop tests
  cover every split point, overlap, empty stops and misses. When stop strings overlap,
  the first completed match wins, independent of delta chunking.
- **T-B2:** HF tokenizer wrapper and ported DeepSeek-V4.1 encoder. Eleven checked-in
  recipe golden cases cover multi-turn, tools, thinking tiers and literal special
  strings. Ordinary regions are encoded without the added vocabulary; explicit
  structural fragments retain their control IDs. No runtime deepseek-recipe dependency.
- **T-B3:** GLM-5.3 and Kimi-K3 HF encoders with eleven reference cases each, direct
  HF comparison tests, history conversion, named tool validation and image ordering.
  Kimi's actual HF release has no Jinja `chat_template`: its Transformers tokenizer
  overrides `apply_chat_template` using `encoding_k3.py`. Tests call this release
  method directly. GLM uses the actual HF Jinja template rendered by Transformers.
- **T-B4:** three reasoning parsers and three native tool-call parsers. Tests feed
  transcripts whole, one character at a time and at every two-chunk split. Native
  DSML/GLM XML/Kimi XTML calls emit atomic JSON fragments after complete calls;
  truncated/malformed calls are dropped. Parameter literals survive the reasoning
  stage. Kimi handles skipped thinking and response/tool channel boundaries.
- **T-B5:** request preparation, semantic validation, structured-output and disaggregation
  conversion, per-request parser state, incremental streaming, stop strings and IDs,
  logprob bytes/alternatives, usage, cancellation, iterator close and failure cleanup.
  Raw completions preserve chat marker literals. Registry names select all families.

All frozen signatures and dataclass fields are unchanged. `_ChatRequest` is an
internal field-free `PreparedRequest` subclass, allowing non-thinking chat output
and raw completions to use distinct parsing behavior without changing the seam.

Tool choice `none` suppresses declarations and parsing; a named choice validates
and filters declarations. Required choice uses SGLang's recipe normalization to
`auto`, leaving call wrappers in generated output. This text pipeline does not
claim grammar enforcement of required or parallel-tool-call constraints.

## 2. Tests added and counts

Before: **75 server tests**, **0 text tests**. After: **169 server tests**, including
**94 text tests**; 94 added, no original test changed.

| Test module | Added tests |
|---|---:|
| `test_detokenizer.py` | 12 |
| `test_chat_deepseek.py` | 12 |
| `test_chat_glm_kimi.py` | 8 |
| `test_parsers.py` | 35 |
| `test_tokenizer_manager.py` | 27 |

No GPU/model loads and no network at test time. One test explicitly denies socket
connections while loading all three reference tokenizers. Fixture provenance pins
upstream revisions, SHA-256 hashes and reference package versions in
`tests/server/text/fixtures/provenance.json`; parser transcripts cite SGLang detector
filenames and commit in `parsers.json`. Golden regeneration is separate and offline.
Large tokenizer JSON files have only whitespace compacted.

This worktree uses Python **3.12.13**. The worktree-local venv contains
`requirements-server.txt` plus `transformers==4.57.6`, `tokenizers==0.22.2`,
`jinja2==3.1.6`, `tiktoken==0.14.0`, `blobfile==3.3.0`; golden regeneration also uses
`deepseek-recipe==0.2.0`. No torch/CUDA was installed. A local venv `.pth` points to
this worktree so both direct pytest and the gate's Python invocation resolve the
package; no main-checkout installation was modified.

## 3. Acceptance command and real result

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/text && ! grep -rn 'NotImplementedError("group B")' superinfer/
```

**Real exit code: 0.** Output tail:

```text
== import check
imported 33 modules
== route table
8 routes
== pytest
169 passed, 1 warning in 7.11s
94 passed, 1 warning in 6.25s
```

The warning is Starlette TestClient's existing deprecated AnyIO BlockingPortal alias.
The final grep produced no output. Other groups retain all **84** original tagged
stubs. Only group B owned paths plus this required report changed; `deepinfer/`,
server/engine files, registry, shared requirements and contracts were not edited.
The main checkout's `git status --porcelain` was empty before and after the work.

## 4. Files changed, line counts

Relative to the worktree starting commit `a96d390` (which includes the worker briefs).
Counts below are added/deleted lines; tokenizer data is fixture data, not executable
implementation. This report is included in the final row.

| File | Added / deleted |
|---|---:|
| `superinfer/managers/detokenizer.py` | +48 / -20 |
| `superinfer/managers/tokenizer_manager.py` | +183 / -9 |
| `superinfer/models/chat.py` | +239 / -6 |
| `superinfer/models/parsers.py` | +257 / -35 |
| `superinfer/models/tokenizer.py` | +89 / -2 |
| `tests/server/text/__init__.py` | +1 / -0 |
| `tests/server/text/fixtures/README.md` | +42 / -0 |
| `tests/server/text/fixtures/deepseek/golden.json` | +1975 / -0 |
| `tests/server/text/fixtures/deepseek/tokenizer.json` | +1 / -0 |
| `tests/server/text/fixtures/deepseek/tokenizer_config.json` | +1 / -0 |
| `tests/server/text/fixtures/generate_golden.py` | +84 / -0 |
| `tests/server/text/fixtures/glm/chat_template.jinja` | +257 / -0 |
| `tests/server/text/fixtures/glm/golden.json` | +953 / -0 |
| `tests/server/text/fixtures/glm/tokenizer.json` | +1 / -0 |
| `tests/server/text/fixtures/glm/tokenizer_config.json` | +33 / -0 |
| `tests/server/text/fixtures/kimi/encoding_k3.py` | +750 / -0 |
| `tests/server/text/fixtures/kimi/golden.json` | +1639 / -0 |
| `tests/server/text/fixtures/kimi/tiktoken.model` | +163584 / -0 |
| `tests/server/text/fixtures/kimi/tokenization_kimi.py` | +408 / -0 |
| `tests/server/text/fixtures/kimi/tokenizer_config.json` | +157 / -0 |
| `tests/server/text/fixtures/parsers.json` | +183 / -0 |
| `tests/server/text/fixtures/provenance.json` | +77 / -0 |
| `tests/server/text/helpers.py` | +20 / -0 |
| `tests/server/text/test_chat_deepseek.py` | +23 / -0 |
| `tests/server/text/test_chat_glm_kimi.py` | +80 / -0 |
| `tests/server/text/test_detokenizer.py` | +53 / -0 |
| `tests/server/text/test_parsers.py` | +95 / -0 |
| `tests/server/text/test_tokenizer_manager.py` | +289 / -0 |
| `docs/reports/group-B.md` | +171 / -0 |

Implementation commits:

- `eafda40` — Implement UTF-8 detokenization and stop string holdback.
- `735d44a` — Implement family chat encoders with offline reference token fixtures.
- `c5c5b1c` — Parse reasoning and native tool calls across arbitrary text boundaries.
- `7fed004` — Implement request preparation and streaming text lifecycle.

## 5. Change requests

None. No frozen seam was changed or needed a change. The Kimi HF rendering source
shape differs from the brief's Jinja wording; it is recorded above rather than
replacing the release renderer with an invented template.

## 6. Waiting on

- **D-9:** no owner table of numerical thinking token budgets exists. Low/high use
  the published release tiers; medium uses the family default. DeepSeek's source
  scores are 50/75, GLM's template uses low/high/default-max, and Kimi uses
  low/high/default-max. `none` disables thinking; GLM's always-open template is
  closed explicitly. No arbitrary token budget was chosen. A different product
  mapping remains an owner decision; it does not block the tested source behavior.
- **D-3, D-6, D-12, D-15:** remain open/deferred to H200 per the common brief and do
  not block group B CPU acceptance.
- **D-16:** listed as open/deferred in the common brief; this group's explicit brief
  selects a port and recipe reference fixtures. That direction is implemented.
- Required/parallel tool grammar enforcement is outside the implemented text seam.
  GLM schema-driven parameter coercion is also unavailable to the frozen zero-argument
  parser constructor: the parser follows the upstream schema-free fallback instead.

**D-8 cost:** the manager checks stop IDs even when the engine ignores non-EOS
stops, suppresses the matching token and aborts the request. Up to one extra token
can be decoded before abort reaches a sequential engine; an already-returned
speculative bundle may contain more. Usage counts every token in received bundles,
including stop tokens and any already-generated suffix, while content/logprobs after
the match are suppressed. Tests cover an engine that ignores custom stop IDs.

## 7. Skeleton defect caught by these tests

`CompletionRequest(prompt="")` is structurally valid. The skeleton ByteTokenizer
encodes it as `[]`, and StubEngine's cyclic replay computes `i % len(prompt)`,
raising **ZeroDivisionError** at `superinfer/engine/stub.py:73`.
`test_empty_completion_prompt` reproduced this before the fix. The fix stays inside
owned `TokenizerManager.prepare_completion`: when encoding yields no input IDs, it
uses the tokenizer's first EOS as a start token. The byte stub therefore receives
`(256,)`, returns STOP with no text, and reports one prompt and one completion token.
No engine change or frozen-field change was needed. The regression now passes.
