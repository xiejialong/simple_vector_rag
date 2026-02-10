# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A Chinese financial regulatory document RAG (Retrieval-Augmented Generation) system. It parses PDF and Excel documents from securities regulatory sources, chunks them structurally, stores vector embeddings in Elasticsearch, and performs hybrid retrieval returning top-10 most similar chunks.

## Running the Project

### Prerequisites
- Python 3
- Elasticsearch running on `localhost:9200` (with optional IK analyzer plugin for Chinese tokenization)
- wkhtmltopdf (only needed for the `html2pdf.py` utility)

### Install Dependencies
```bash
pip install elasticsearch sentence-transformers pymupdf4llm langchain-text-splitters pandas pdfkit
```

### Run
```bash
python test.py
```
This initializes the ES index, processes documents (or uses mock data if none configured), then enters an interactive query REPL. Type `q` to quit.

There are no automated tests, linting, or build steps.

## Architecture

All logic lives in `test.py` as a single-file pipeline:

1. **Document Parsing** — `parse_and_chunk_pdf()` uses `pymupdf4llm` to convert PDF visual layout to Markdown, then splits by header hierarchy (`#`, `##`, `###`) via `MarkdownHeaderTextSplitter`. Each chunk preserves its header breadcrumb as `【章节: H1 > H2 > H3】`. `parse_and_chunk_excel()` converts each row to `"col: val | col: val"` semantic text.

2. **Embedding** — `get_embedding()` uses `BAAI/bge-small-zh-v1.5` (512-dim, Chinese-optimized) via `SentenceTransformer` with normalized embeddings.

3. **Elasticsearch Index** — `init_es_index()` creates an index with a `dense_vector` field (512D, cosine similarity) and a `text` field (IK analyzer, falls back to `standard`). Schema fields: `content`, `vector`, `source`, `type`.

4. **Hybrid Search** — `hybrid_search()` has both a `script_score` query (BM25 + cosine) and a KNN query defined; currently uses the KNN path (`es_client.search` with `knn_body`).

## Key Configuration (hard-coded in test.py, lines 9-13)

| Constant | Value | Notes |
|----------|-------|-------|
| `ES_HOST` | `http://localhost:9200` | No auth configured |
| `INDEX_NAME` | `my_rag_knowledge_base` | |
| `MODEL_NAME` | `BAAI/bge-small-zh-v1.5` | 512-dim; change dims in mapping if switching models |
| `CHUNK_SIZE` | `500` | Declared but not actively used in splitting logic |

## Data

The `三所&投资者适当性&账户管理/` folder contains ~100+ read-only PDF/DOCX/XLSX regulatory documents from Shanghai, Shenzhen, and Beijing stock exchanges. This folder is read-only per project requirements.

## Conventions

- All user-facing output, comments, and document content are in Chinese.
- Chunk metadata always includes `source` (filename) and `type` (`pdf_chunk` or `excel_row`).
- The embedding model dimension (512) must match the `dims` value in the ES index mapping.
