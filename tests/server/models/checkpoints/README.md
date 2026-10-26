# Real checkpoint configs

Unmodified `config.json` files, downloaded 2026-10-25 through hf-mirror.com (huggingface.co timed
out from this machine). Only the config is here: no weights, no tokenizer, no remote code.
`scripts/boot-check.sh` and `python -m superinfer.server --dry-run` resolve family, precision and
kernels from these files. The reduced excerpts in `../fixtures/` are for plan unit tests.

| Family | Repo | Revision | sha256 |
|---|---|---|---|
| deepseek_v4_1 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | `1bae0e1088993b9b82de08f59de5be5a34e42170` | `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879` |
| glm_5_3 | zai-org/GLM-5.3-Flash | `46a050bec13002ad29ee795c16e61cf4fa3c4a9c` | `bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f` |
| kimi_k3 | moonshotai/Kimi-K3 | `f831ab66814297da540d832a5235f8e904f29d06` | `9710e121a58d03ac92c8d6da287a19541994319afbbe6d6202af001ffd379213` |

Re-fetch: `curl -L https://hf-mirror.com/<repo>/resolve/<revision>/config.json`.

`deepseek_v4_1/tensors.tsv` is the release checkpoint's tensor table without the vision tower: one row per
tensor (`name`, safetensors `dtype`, `shape`), each routed-expert family folded into one `.experts.{e}.` row whose
last column is the expert count. It was read from `model.safetensors.index.json` (sha256
`74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8`) and the JSON headers of all 48 shards at the
revision above, fetched 2026-10-26 with HTTP range requests (no tensor payload). `tests/mpk/test_wired_weights.py`
resolves every weight the wired plan reads against it.

`deepseek_v4_1/release-tensors.tsv` includes all 96,085 release tensors in 1,879 folded rows, including the 266
vision/image tensors (970,536,960 bytes) excluded from `tensors.tsv`. It was independently recounted from that
same index and the cached shard headers. Use this complete table for checkpoint-wide ownership accounting;
keep `tensors.tsv` for the text serving plan. The full payload total is 510,286,023,000 bytes. Reproduction and
the correction to the original ownership map are in `docs/reports/ownership-audit.md`.
