# superinfer-aa-shape v1

Long-form prompts at the shape of Artificial Analysis's performance
workloads, built from public-domain books. AA-shaped, not AA's prompts:
numbers measured on this dataset are not AA headlines.

## Workloads

| Workload | Records | Target input | Measured input min / median / max | Output tokens | Minimum answer words |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1k | 32 | 1000 | 979 / 983 / 986 | 1000 | 900 |
| 10k | 16 | 10000 | 9944 / 9985 / 10017 | 1500 | 1350 |
| 100k | 16 | 100000 | 100236 / 100240 / 100242 | 2000 | 1800 |

Input counts are DeepSeek-V4.1-Flash tokenizer counts of the prompt text,
without the server chat template. The builder reserves 16 tokens for that template.

## Sources

| id | title | author | translator | source tokens | sha256 |
| --- | --- | --- | --- | ---: | --- |
| war-and-peace | War and Peace | Leo Tolstoy | Louise and Aylmer Maude | 757575 | `31b5d23be25f` |
| monte-cristo | The Count of Monte Cristo | Alexandre Dumas | - | 637869 | `5ece5c0e4543` |
| middlemarch | Middlemarch | George Eliot | - | 437973 | `f499b77eb0e4` |
| bleak-house | Bleak House | Charles Dickens | - | 484727 | `51c12bd20b0c` |
| anna-karenina | Anna Karenina | Leo Tolstoy | Constance Garnett | 479150 | `1886bafcba5f` |
| brothers-karamazov | The Brothers Karamazov | Fyodor Dostoyevsky | - | 485762 | `6cf57d26086e` |
| republic | The Republic | Plato | B. Jowett | 276531 | `961047d3396d` |
| iliad | The Iliad of Homer | Homer | Alexander Pope | 291330 | `838e23cd018b` |
| kjv | The King James Bible | the King James translators | - | 1143440 | `a681fbe6e2fc` |

Each source is pinned by byte count and SHA-256; the GITenberg git blob
SHA-1 is in `manifest.json`. The Project Gutenberg header and license are
removed from every excerpt. Every excerpt is a distinct, non-overlapping
window; the dataset has 64 records, each with its own context.

Reasoning tokens, if any, count toward `output_tokens`; the answer-token
minimum is unverified, as in the AA sweep.

## How the prompts were built

Each record is a fixed instruction (one of six analytical angles) plus a
contiguous excerpt from one source. The excerpt is fitted to the workload's
input length by token count, snapped to word boundaries, and recorded with
its source, character interval, and SHA-256. The build is seeded: the same
pinned sources and tokenizer reproduce the same bytes.

The prompt asks for an essay of at least `min_answer_words` words, which
leaves roughly a 15% margin above the AA answer-token minimum at 1.3
tokens per word. `output_tokens` is the AA minimum. A harness running with
`--ignore-eos` generates exactly that many tokens; without it, the model
stops on its own and the answer-token minimum is not enforced by the
dataset.

## Licensing

All sources are public-domain works. The source files are Project Gutenberg
texts served by GITenberg. Because the excerpts are modified versions, the
Project Gutenberg header and license are removed, as that license requires
for modified versions. Titles and authors are recorded for attribution.

## Running

```bash
python superinfer/bench/aa_datasets/validate.py --dir <this directory> \
    --tokenizer <tokenizer.json> --materialize /tmp/aa-datasets
vllm bench serve --dataset-name custom \
    --dataset-path /tmp/aa-datasets/aa-1k.jsonl ...
```

`--dataset-path` must end in `.jsonl`; vLLM does not read the `.jsonl.gz`
files directly. The vision workload is NOT-AA on the pinned language-only
serve and is not in this dataset.
