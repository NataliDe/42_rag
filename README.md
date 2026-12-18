*This project has been created as part of the 42 curriculum by ndemkiv.*

# RAG against the machine

## Description

This project is a Retrieval-Augmented Generation (RAG) system for the vLLM
0.10.1 source code and documentation. It retrieves passages with Okapi BM25 and
uses `Qwen/Qwen3-0.6B` to answer questions from those passages. Search results
include file paths and character ranges so the evidence can be checked directly.

## Instructions

Run the commands from the repository root. The project requires Python 3.10 or
newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Put the course-provided vLLM repository under `data/raw/vllm-0.10.1/` and the
public datasets under `data/datasets/UnansweredQuestions/` and
`data/datasets/AnsweredQuestions/`. The project creates `data/processed/` and
the requested output directories as needed. The first generation run downloads
the Qwen tokenizer and weights if they are missing from the local cache.

### Example usage

Build the index and try a single question. `search` prints ranked source
locations and `answer` prints the generated answer with its retrieved sources.

```bash
uv run python -m src index --max_chunk_size 2000

uv run python -m src search "What backends does vLLM support for generating structured outputs?" --k 5

uv run python -m src answer "What backends does vLLM support for generating structured outputs?" --k 5
```

Run batch retrieval, score the results, and generate answers from the same
retrieved sources.

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

To run the code dataset, replace `dataset_docs_public.json` with
`dataset_code_public.json` in the three batch commands. Batch commands keep the
input filename, so use separate output directories for different dataset scopes.
`index` accepts `--corpus_path` and `--output_path`. `search`, `search_dataset`,
and `answer` accept `--index_path`. The default index is
`data/processed/index.json`.

Run the project tests and lint checks with these commands.

```bash
uv run python -m pytest -q test.py tests
make lint
```

## System architecture

1. **Indexing.** The loader reads UTF-8 `.py`, `.md`, and `.txt` files without
   changing line endings. The indexer saves each chunk's text, tokens, file
   path, and half-open character range in a JSON index.
2. **Retrieval.** A retriever loads that index and builds an in-memory BM25
   inverted index. `search_dataset` reuses it across the whole dataset and
   writes a Pydantic `StudentSearchResults` JSON file.
3. **Context and generation.** The pipeline reads passages at their original
   offsets and sends them to Qwen with the question. Batch generation reuses one
   model and writes `StudentSearchResultsAndAnswer` while preserving the original
   question IDs and retrieved sources.
4. **Evaluation.** `evaluate` joins results and ground truth by `question_id`.
   A reference source counts as found when its path matches and the character
   spans have an intersection-over-union (IoU) of at least `0.05`. Recall@k
   averages the fraction of reference sources found across questions.

## Chunking strategy

- **Python.** Use the abstract syntax tree (AST) to find statement boundaries
  and keep decorators with their definitions. Split large definitions at
  statements inside their bodies when possible. Fall back to text splitting if
  parsing fails.
- **Markdown and plain text.** Use Markdown headings as section boundaries and
  ignore headings inside fenced code blocks. Merge short sections and prefer
  paragraph or line boundaries when splitting long sections.

The chunk size is measured in characters and can be set from 1 to 2,000. Every
range uses an inclusive start and an exclusive end, so `text[start:end]`
retrieves the original passage.

## Retrieval method

The tokenizer keeps lowercase identifiers and also splits snake_case and
camelCase into searchable parts. It filters common stop words and one-character
tokens. A Markdown chunk that starts inside a section inherits the heading's
tokens. Its original text and character range remain intact.

Okapi BM25 uses term frequency, inverse document frequency, and chunk length
normalization with `k1 = 1.5` and `b = 0.45`. A lower `b` reduces the influence
of chunk length on the ranking. An inverted index limits scoring to chunks that
contain query tokens.

## Performance analysis

Public retrieval results with chunks capped at 2,000 characters and `k=10`.
The standalone moulinette and the local `evaluate` command agreed on both sets.

| Dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Required Recall@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Docs | 100 | 63.0% | 79.0% | **83.0%** | 86.0% | 80% |
| Code | 99 | 43.4% | 63.6% | **67.7%** | 75.8% | 50% |

In one local run, indexing produced 33,704 chunks in 4.76 seconds and wrote a
73.1 MiB JSON file. Batch retrieval took 2.85 seconds for docs and 3.00 seconds
for code. These are elapsed CLI times, including startup and index loading. They
exclude answer generation and vary with the machine.

With Markdown heading tokens and a 2,000-character cap, lowering `b` from
`0.75` to `0.45` raised public Recall@5 from 81.0% to 83.0% for docs and from
63.6% to 67.7% for code.

A separate run at `b = 0.45` with a 1,000-character cap produced 45,676 chunks.
Docs Recall@5 rose to 86.0%, and code Recall@5 fell to 61.6%. The default cap is
2,000 characters.

Run the supplied evaluator from the shell to reproduce the public docs score.

```bash
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000
```

Recall measures retrieval. Answer quality was checked separately by comparing
sample Qwen outputs with the reference answers and retrieved passages. The
structured-output backends and the default value of the `dst` parameter were
two end-to-end checks.

## Design decisions

- **Persist text and tokens.** A JSON index is inspectable and can be loaded
  without reading and chunking the corpus again. BM25 postings are rebuilt once
  per search process from the saved tokens.
- **Keep sources independent from answers.** The saved ranked sources can be
  evaluated directly and reused for generation with the same question IDs.
- **Keep the best evidence in the prompt.** The Qwen prompt uses at most 7,680
  tokens and leaves 512 for the answer. Fragments are dropped from the end of
  the ranking until the full question, instructions, and remaining evidence
  fit. The system reports insufficient information if no usable context remains.

## Challenges faced

- Preserving exact character offsets required reading files with their original
  line endings and keeping project-relative corpus paths for evaluation.
- Public questions each have one reference source. A regression test with two
  sources was needed to catch the case where one match should score 50%.
- Long chunks can exceed the generation budget when combined. A regression test
  checks that trimming preserves the question and reserves tokens for the answer.

## Resources

- [RAG against the machine, 42 project brief](RAG.pdf)
- [Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*](https://doi.org/10.1561/1500000019)
- [Python `ast` documentation](https://docs.python.org/3/library/ast.html)
- [Python Fire](https://github.com/google/python-fire)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)

### Use of AI

Codex assisted with explaining the pipeline, reviewing and debugging the CLI
and retrieval stages, developing parts of the indexing, evaluation, and context
code. It also helped compare Recall@k with the
provided moulinette.
