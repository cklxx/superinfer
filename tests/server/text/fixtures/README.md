# Offline text references

`provenance.json` pins upstream revisions, original hashes, fixture hashes and the
reference software versions. The large tokenizer JSON files only have whitespace
compacted; their JSON data is unchanged. Kimi's Python files and tiktoken ranks are
unmodified HF files. Downloads used the HF mirror because the upstream endpoint
was unreachable from this host. No test downloads files or loads a model.

The 11 cases per family cover default/none/low/medium/high thinking, multi-turn
history, historical tool calls and results, tool choice none/required/named, and
literal control-token spellings. DeepSeek IDs and explicit special ranges come
from the released `deepseek-recipe==0.2.0` Rust encoder. GLM IDs come from its HF
Jinja template rendered by `transformers`. Kimi's release contains no Jinja
`chat_template`: its HF `TikTokenTokenizer.apply_chat_template` calls
`encoding_k3.py` and encodes structural and ordinary segments separately. Its IDs
come directly from that HF method, without importing the implementation under test.

`generate_golden.py` is an explicit offline regeneration command, not a test:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python tests/server/text/fixtures/generate_golden.py
```

Test tooling in addition to requirements-server.txt: transformers==4.57.6,
tokenizers==0.22.2, jinja2==3.1.6, tiktoken==0.14.0, blobfile==3.3.0.
Only regeneration needs deepseek-recipe==0.2.0. These packages require no torch.
GLM's release uses Transformers 5's TokenizersBackend config shape; the runtime
normalizes its special-token metadata when using the Transformers 4 fast wrapper.
Kimi requires `trust_remote_code=True` to load its checked-in HF tokenizer code.

GLM historical `function.arguments` strings are decoded to objects before template
rendering, as its template calls `.items()`. `none` closes GLM's prefilled thinking
block. Low/high use each release's published tiers; medium uses the family default
until owner decision D-9 supplies a budget mapping. Required tool choice leaves
the call wrapper in generated output, matching SGLang's normalization. This text
pipeline does not claim grammar enforcement of required/parallel tool choices.

`parsers.json` cites the SGLang detector revision and filenames. These are hand
written transcripts of DSML, GLM XML and Kimi XTML, with typed argument and content
expectations. Complete calls emit atomic JSON fragments; unfinished or malformed
calls are dropped. GLM's frozen no-argument parser cannot apply tool-schema type
coercion, so it follows the detector's schema-free JSON/literal/string fallback.
