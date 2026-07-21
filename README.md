# RAG Pipeline Comparison Engine

A Retrieval-Augmented Generation (RAG) system that benchmarks **3 chunking strategies** against **2 retrieval techniques**, producing **6 pipeline outputs** side-by-side for every query — so you can directly see which combination delivers the best answer.

## Architecture

```
User Query
    │
    ├── Fixed Chunking + Dense (FAISS) ──► Answer
    ├── Fixed Chunking + BM25 ────────────► Answer
    ├── Recursive Chunking + Dense ────────► Answer
    ├── Recursive Chunking + BM25 ─────────► Answer
    ├── Paragraph Chunking + Dense ────────► Answer
    └── Paragraph Chunking + BM25 ─────────► Answer
```

All 6 results are displayed simultaneously for direct comparison.

## Tech Stack

- **Python 3.11+**
- **FAISS** — Vector similarity search
- **BM25** — Sparse keyword retrieval
- **TF-IDF** — Dense encoding fallback
- **Groq API** — LLM answer generation (Llama 3.3 70B)
- **FastAPI** — Backend API server
- **Streamlit** — Interactive comparison UI
- **Vercel** — Deployment platform

## Features

- **3 Chunking Methods:** Fixed-size (500/50), Recursive (700/100), Paragraph-based
- **2 Retrieval Techniques:** Dense (FAISS + TF-IDF), Sparse (BM25)
- **6 simultaneous outputs** for one query, clearly labeled
- **Direct Answer synthesis** — Aggregates best chunks across all pipelines
- **Relevance detection** — Automatically filters off-topic queries
- **Performance metrics** — Retrieval time, generation time, similarity scores, chunk IDs
- **Persistent vector stores** — FAISS indexes saved locally, rebuilt only when needed
- **Professional dark-purple UI** with animated backgrounds and hover effects
- **Knowledge Base Explorer** — Browse raw chunks by method

## Project Structure

```
├── api/
│   └── index.py               # FastAPI backend + Vercel serverless function
├── static/
│   ├── index.html              # Web frontend
│   ├── styles.css              # Dark theme styles
│   └── script.js               # Client-side logic
├── rag-chatbot/
│   ├── app.py                  # Streamlit comparison UI
│   ├── chunking/
│   │   ├── fixed_chunk.py      # Fixed-size chunking (500 chars, 50 overlap)
│   │   ├── recursive_chunk.py  # Recursive chunking (700 chars, 100 overlap)
│   │   └── paragraph_chunk.py  # Paragraph-based chunking
│   ├── retrieval/
│   │   ├── dense.py            # FAISS + TF-IDF dense retrieval
│   │   └── bm25.py             # BM25 sparse retrieval
│   ├── utils/
│   │   ├── loader.py           # Document loading utility
│   │   └── helper.py           # LLM answer generation + formatting
│   └── data/
│       └── aiseason-document.txt
├── requirements.txt
├── vercel.json
└── README.md
```

## Quick Start

```bash
# Clone
git clone https://github.com/imranusmaneii/rag-pipeline-comparison.git
cd rag-pipeline-comparison

# Install
pip install -r requirements.txt

# Run Streamlit UI
cd rag-chatbot
streamlit run app.py

# Run FastAPI backend
uvicorn api.index:app --reload
```

## Chunking Comparison

| Method | Chunk Size | Overlap | Strategy |
|--------|-----------|---------|----------|
| Fixed Size | 500 chars | 50 chars | Sliding window |
| Recursive | 700 chars | 100 chars | Hierarchy-aware split |
| Paragraph | Variable | 0 | Semantic paragraph boundaries |

## Retrieval Comparison

| Technique | Type | Index | Speed |
|-----------|------|-------|-------|
| Dense | Semantic | FAISS IndexFlatL2 | Fast |
| BM25 | Keyword | rank-bm25 Okapi | Fast |

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENAI_API_KEY` | No | Groq API key for LLM answers. Falls back to TF-IDF extractive if not set. |

## License

Educational / Academic use — AI Season Task 3 submission.
