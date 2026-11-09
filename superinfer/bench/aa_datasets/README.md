# AA-shaped long-form datasets

Prompts for the four Artificial Analysis performance workloads, built from
public-domain books. The workloads are defined by length, not by a prompt set, so
this directory supplies the **content** the random-token sweep never had: unique,
coherent prompts at ~1K, ~10K and ~100K input tokens, each asking for a long-form
answer.

They are **AA-shaped, not AA's prompts**. AA runs its own generated prompts, and
the numbers AA publishes are P50 over a multi-day window. Numbers measured on
this dataset are comparable in shape and metric definition, not in headline.

## What ships

`superinfer/reports/data/aa-datasets/v1/`:

| File | Content |
| --- | --- |
| `aa-1k.jsonl.gz` | 32 prompts, ~1,000 input tokens, `output_tokens: 1000` |
| `aa-10k.jsonl.gz` | 16 prompts, ~10,000 input tokens, `output_tokens: 1500` |
| `aa-100k.jsonl.gz` | 16 prompts, ~100,000 input tokens, `output_tokens: 2000` |
| `manifest.json` | counts, tokenizer pin, source pins, per-workload token stats |
| `DATASET-CARD.md` | the generated card: workloads, sources, method, licensing |

`output_tokens` is the AA minimum answer length for that workload. The prompt also
asks for `min_answer_words` words of continuous prose, set to leave roughly a 15%
margin above the token minimum at 1.3 tokens per word. Reasoning tokens, if any,
count toward `output_tokens`; the answer-token minimum is unverified, as in the
AA sweep.

Vision stays **NOT-AA**: the pinned serve sets `language_model_only=true`, so a
1 MP vision request cannot be issued and no dataset is built for it.

## The prompt

Every record is:

```text
<fixed instruction with one of six analytical angles>
---
<contiguous excerpt from one pinned book>
```

The instruction names the book, the minimum essay length, and an analytical angle
(argument, rhetoric, context, structure, voices, comparison). Every excerpt is a
distinct, non-overlapping window; 64 records use 64 different contexts from nine
books. The record carries the source title, author, SHA-256, character interval,
context hash and prompt hash.

Excerpts are word-aligned but may begin or end mid-sentence; the instruction says
to work with the passage as given.

## Build

The books are not committed. Pins live in `sources.json`; any copy with the right
SHA-256 works.

```bash
.venv/bin/python -I superinfer/bench/aa_datasets/build.py \
    --source-dir /data/aa-sources \
    --tokenizer ~/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json \
    --out superinfer/reports/data/aa-datasets/v1 \
    --plain
```

`--download` fetches any missing source from its pinned URL. On networks where
`raw.githubusercontent.com` is slow, fetch the same file through the GitHub API
(`api_template` in `sources.json`) and place it in `--source-dir`; the hash check
is what pins the bytes.

The build is deterministic: fixed seed, pinned sources, pinned tokenizer, and
gzip with `mtime=0`. A rebuild is byte-identical. `--plain` also writes the
`.jsonl` files; only the `.gz` files are committed.

## Validate and materialize

```bash
.venv/bin/python -I superinfer/bench/aa_datasets/validate.py \
    --dir superinfer/reports/data/aa-datasets/v1 \
    --tokenizer ~/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json \
    --materialize /tmp/aa-datasets
```

It re-tokenizes every prompt, checks the recorded count and the ±3% shape, checks
source pins and hashes, rejects duplicate contexts, checks that excerpts do not
overlap, and rejects any surviving Project Gutenberg boilerplate. `--materialize`
writes the plain `.jsonl` files that `vllm bench serve` reads; vLLM does not read
the `.gz` files.

Tests, all on CPU:

```bash
.venv/bin/python -m pytest superinfer/bench/aa_datasets/test_build.py -q
```

## Serve command

```bash
vllm bench serve \
    --backend openai-chat --endpoint /v1/chat/completions \
    --model deepseek-ai/DeepSeek-V4.1-Flash \
    --dataset-name custom --dataset-path /tmp/aa-datasets/aa-1k.jsonl \
    --num-prompts 32 --max-concurrency 1 \
    --save-detailed --metric-percentiles 50,90,95,99
```

Use the matching file for each workload (`aa-1k` with 32, `aa-10k` and
`aa-100k` with 16). Do **not** pass `--output-len`: with the custom dataset,
each record's `output_tokens` becomes that request's max tokens. With
`--ignore-eos`, generation runs to exactly that length (the random-dataset
behavior); without it, the model stops on its own and the answer minimum is not
forced. Report which mode was used.

The input token counts in the manifest and card are tokenizer counts of the
prompt text. The server adds its chat template, for which the builder reserves
`chat_template_tokens` (16) per prompt; the sweep's ±10% shape check absorbs the
difference.

## Sources and licensing

Nine public-domain works, pinned by byte count, SHA-256 and GITenberg git blob
SHA-1: Tolstoy, Dumas, Eliot, Dickens, Dostoyevsky, Plato, Homer, and the King
James Bible. The source files are Project Gutenberg texts served by GITenberg.
The Project Gutenberg header and license are removed from every excerpt, as that
license requires for modified versions. Titles, authors and translators are
recorded in the manifest and card.

## Adding a source

Append an entry to `sources.json` with `id`, `title`, `author`, `translator`,
`repo`, `file`, `local_file`, `url`, `git_blob_sha1`, `sha256` and `bytes`, then
rebuild. Allocation is round-robin in file order, so adding a source changes
which windows are chosen; regenerate the data and the manifest together.
