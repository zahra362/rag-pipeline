# rag-pipeline

A small, dependency-free **retrieval-augmented generation (RAG)** pipeline in
pure Python. It indexes a folder of documents, retrieves the passages most
relevant to a question, and composes an answer whose sentences are cited
back to their source chunks.

No external LLM, API key, or model download is required: embeddings are
TF-IDF vectors computed with the standard library, and answering is
extractive by default. An optional hook lets you plug in any LLM callable
later without changing the retrieval code.

The bundled sample documents are short original notes on fairness in
recommender systems, so the demo runs out of the box.

## Architecture

```
documents ──► chunk ──► embed ──► index ──► retrieve ──► answer
              │          │          │           │            │
        overlapping   TF-IDF    in-memory   cosine      extractive
        word windows  vectors   vector      similarity  sentences
                                index       top-k       + citations
```

1. **Chunk** (`rag_pipeline/chunking.py`) — each document is split into
   overlapping word windows (default 60 words, 15 words of overlap) so a
   relevant passage is not cut in half at a boundary. Every chunk keeps its
   source name and position, which become its citation id, e.g.
   `fairness-stakeholders#1`.
2. **Embed** (`rag_pipeline/embeddings.py`) — a TF-IDF embedder fitted on
   the corpus. Terms appearing in few documents weigh more than terms
   appearing everywhere. Vectors are L2-normalized.
3. **Index** (`rag_pipeline/index.py`) — chunks and vectors are stored in
   memory and searched by cosine similarity.
4. **Retrieve** (`rag_pipeline/pipeline.py`) — the question is embedded the
   same way, the top-k chunks above a minimum score are returned, and the
   pipeline abstains when nothing is relevant enough.
5. **Answer** — by default, the sentences from the retrieved chunks that
   overlap most with the question are returned with inline citations like
   `[cold-start#0]`, so every claim traces to a source passage. If the
   documents cannot answer, the pipeline says so instead of guessing.

### Optional LLM hook

Pass any callable that takes `(question, contexts)` and returns a string:

```python
from rag_pipeline import RagPipeline

def my_llm(question: str, contexts: list[str]) -> str:
    ...  # call your model of choice with the retrieved contexts

pipeline = RagPipeline(llm=my_llm)
```

Retrieval and citations still come from the pipeline; only the final
wording is generated.

## How to run

Requires Python 3.10+. There are no dependencies to install.

```bash
# Demo with built-in questions over the sample documents
python -m rag_pipeline

# Ask your own question
python -m rag_pipeline "Why is cold start hard for new users?"

# Run the tests
python -m unittest discover -s tests -v
```

Example output:

```
Indexed 9 chunks from 3 documents.

Q: What does fairness mean for providers in a recommender system?
A: Provider fairness asks how exposure is distributed across providers,
   not only whether each user is satisfied. [fairness-stakeholders#1] ...
   Sources: fairness-stakeholders#1, ...
```

## Using your own documents

```python
from rag_pipeline import RagPipeline

pipeline = RagPipeline(chunk_size=80, overlap=20, top_k=4)
pipeline.add_documents({
    "handbook": open("handbook.md").read(),
    "faq": open("faq.md").read(),
})

answer = pipeline.query("How do refunds work?")
print(answer.text)
print(answer.citations)
```

## Limitations

- **Lexical retrieval.** TF-IDF matches shared words, not meaning.
  Synonyms and paraphrases can be missed. Dense neural embeddings would
  improve recall; the embedder is isolated in one module so it can be
  swapped.
- **Extractive answers.** Without the LLM hook, answers quote source
  sentences rather than synthesizing across documents. This is deliberate:
  it keeps answers grounded and verifiable.
- **In-memory index.** Everything is rebuilt on each run and search is a
  linear scan. Fine for demos and small corpora; a real deployment would
  persist vectors in a vector database.
- **Simple chunking.** Fixed word windows ignore headings and paragraph
  structure.
- **English tokenization.** Tokens are lowercase alphanumeric words with a
  small stopword list.

## Project layout

```
rag_pipeline/
  __init__.py     public API
  __main__.py     CLI demo
  chunking.py     overlapping word-window chunker
  embeddings.py   TF-IDF embedder (standard library only)
  index.py        in-memory cosine-similarity index
  pipeline.py     RagPipeline: retrieve + cited answer
data/sample_docs/ original sample notes on recommender fairness
tests/            unittest suite
```
