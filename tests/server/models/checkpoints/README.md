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
