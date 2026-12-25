# RAG From Scratch

![tests](https://github.com/KingsleyTechie/rag-from-scratch/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)

Retrieval augmented generation built from the ground up in pure Python. No LangChain, no vector database, no embeddings API. Just readable code that shows exactly how "chat with your documents" works.

When you understand these 500 lines, every RAG framework stops being magic.

## Features

* **Loaders and chunking** with sentence overlap and section aware splitting
* **BM25** keyword retrieval implemented from the original formula
* **TF IDF** cosine retrieval with word bigrams
* **Hybrid retrieval** with reciprocal rank fusion
* **Two generators**
  * an offline extractive generator that quotes the best sentences with citations
  * an LLM generator that works with any OpenAI compatible endpoint (OpenAI, Groq, Together, Ollama) using only `urllib`
* **Evaluation** with recall@k and mean reciprocal rank
* Save and load the index, interactive chat in the terminal

## Quick start

```bash
git clone https://github.com/KingsleyTechie/rag-from-scratch.git
cd rag-from-scratch

python -m rag ask docs "How many leave days do staff get?"
python -m rag chat docs
```

Example:

```
> Can I work from home?
Office based staff may work remotely up to two days per week with approval from their line manager. [1]
Drivers and warehouse staff are not eligible for remote work because their roles require physical presence. [1]

Sources:
  [1] employee_handbook.md
```

The `docs/` folder contains a small handbook for a fictional logistics company. Point the command at any folder of `.md` or `.txt` files to use your own.

## Use a real LLM

```bash
# OpenAI
set LLM_API_KEY=sk-...
# or a local Ollama server
set LLM_BASE_URL=http://localhost:11434/v1
set LLM_MODEL=llama3.1

python -m rag ask docs "Summarise the refund policy" --llm
```

(On macOS or Linux use `export` instead of `set`.)

## Python API

```python
from rag import RAGPipeline, LLMGenerator, evaluate_retrieval

rag = RAGPipeline(retriever="hybrid", top_k=4).add_folder("docs")
print(rag.ask("What happens after two failed delivery attempts?"))

# with an LLM
rag.generator = LLMGenerator(model="gpt-4o-mini")

# measure retrieval quality
qa = [("How long do refunds take?", "customer_support.md")]
print(evaluate_retrieval(rag, qa, k=3))
```

## How it works

```
documents -> chunks -> index (BM25 + TF IDF)
question  -> retrieve top k chunks -> fuse rankings -> build prompt with citations -> answer
```

| File | What to read it for |
|---|---|
| `rag/text.py` | tokenising, stemming, sentence splitting, chunking |
| `rag/retrievers.py` | BM25 maths, cosine similarity, rank fusion |
| `rag/generators.py` | prompt construction and the extractive fallback |
| `rag/pipeline.py` | gluing it together, evaluation |

## Tests

```bash
pip install pytest
pytest -q
```

## Ideas for contributions

Dense embeddings with a small local model, PDF loading, re ranking, a Streamlit interface.

## License

MIT. If this made RAG click for you, please star the repo.
