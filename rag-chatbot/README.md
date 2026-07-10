# AI Season RAG Chatbot

A complete Retrieval-Augmented Generation (RAG) chatbot that compares **3 chunking methods** × **2 retrieval techniques** = **6 pipelines** side by side for every query.

Built as part of AI Season Task 3 (Week 1, Session 3).

---

## Architecture

```
User Query
    │
    ├─► Fixed Chunk + Dense Retrieval ──► Answer
    ├─► Fixed Chunk + BM25 ─────────────► Answer
    ├─► Recursive Chunk + Dense ─────────► Answer
    ├─► Recursive Chunk + BM25 ──────────► Answer
    ├─► Paragraph Chunk + Dense ─────────► Answer
    └─► Paragraph Chunk + BM25 ──────────► Answer
```

All 6 results are displayed simultaneously for direct comparison.

---

## Features

- **3 Chunking Methods:** Fixed-size, Recursive, Paragraph-based
- **2 Retrieval Techniques:** Dense (FAISS + all-MiniLM-L6-v2), Sparse (BM25)
- **6 simultaneous outputs** for one query, clearly labeled
- **Professional Streamlit GUI** with sidebar, metrics, and expandable chunk viewers
- **Persistent vector stores** — FAISS indexes saved locally, rebuilt only when needed
- **Performance metrics** — retrieval time, generation time, similarity scores, chunk IDs
- **Auto-selecting LLM** — uses OpenAI if `OPENAI_API_KEY` is set, otherwise runs `google/flan-t5-base` locally
- **100% local** — no external services required (Pinecone not used)

---

## Folder Structure

```
rag-chatbot/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── data/
│   └── aiseason-document.txt # Knowledge base document
├── chunking/
│   ├── __init__.py
│   ├── fixed_chunk.py        # Fixed-size chunking (500 chars, 50 overlap)
│   ├── recursive_chunk.py    # Recursive chunking (700 chars, 100 overlap)
│   └── paragraph_chunk.py    # Paragraph-based chunking
├── retrieval/
│   ├── __init__.py
│   ├── dense.py              # FAISS + sentence-transformers
│   └── bm25.py               # BM25 sparse retrieval
├── vectorstores/
│   ├── fixed/                # Persisted indexes for fixed chunks
│   ├── recursive/            # Persisted indexes for recursive chunks
│   └── paragraph/            # Persisted indexes for paragraph chunks
├── utils/
│   ├── __init__.py
│   ├── loader.py             # Document loading utility
│   └── helper.py             # LLM answer generation + formatting
└── assets/
    └── logo.png              # (optional) Logo
```

---

## Installation

```bash
# 1. Clone or download this project
cd rag-chatbot

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Linux/macOS
venv\Scripts\activate      # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## How to Run

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## Configuration

| Variable | Description | Default |
|---|---|---|
| `OPENAI_API_KEY` | Set to use OpenAI GPT-3.5-turbo instead of local model | Not set (uses local `flan-t5-base`) |

---

## Chunking Methods

| Method | Chunk Size | Overlap | Splitter |
|---|---|---|---|
| Fixed Size | 500 chars | 50 chars | `RecursiveCharacterTextSplitter` with `[""]` separator |
| Recursive | 700 chars | 100 chars | `RecursiveCharacterTextSplitter` with `["\n\n","\n",". "," ",""]` |
| Paragraph | Variable | 0 | Split on blank lines |

---

## Retrieval Techniques

| Technique | Model | Index | Top-K |
|---|---|---|---|
| Dense | `all-MiniLM-L6-v2` (384d) | FAISS IndexFlatL2 | 3 |
| Sparse (BM25) | — | rank-bm25 Okapi | 3 |

---

## Dependencies

- Python 3.11+
- LangChain / langchain-text-splitters
- FAISS CPU
- sentence-transformers
- scikit-learn
- rank-bm25
- Streamlit
- PyTorch
- Transformers (HuggingFace)

---

## License

Educational / Academic use — AI Season Task 3 submission.
