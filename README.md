# rag-pipeline

A simple RAG pipeline in Python.

It can:
- load documents from the `data` folder
- split documents into smaller chunks
- create embeddings with Sentence Transformers
- store and search vectors with FAISS
- use Groq to summarize search results

## Setup

```bash
pip install -r requirenment.txt
```

Add your Groq API key in a `.env` file if you want to use the LLM part.

## Run

Load documents and create embeddings:

```bash
python src/embedding.py
```

Build and test the vector store:

```bash
python src/vectorstore.py
```

Run RAG search:

```bash
python src/search.py
```

## Project Structure

- `src/data_loader.py` loads files
- `src/embedding.py` creates chunks and embeddings
- `src/vectorstore.py` stores and searches vectors
- `src/search.py` runs RAG search with Groq
- `data/` contains sample files
