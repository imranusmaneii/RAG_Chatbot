import os
import sys
import json
import pickle
import time
import re
from typing import List

import faiss
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "rag-chatbot", "data")
VECTOR_DIR = os.path.join(BASE_DIR, "rag-chatbot", "vectorstores")

AI_SEASON_KEYWORDS = [
    "ai season", "aiseason", "abdul rahman", "azam", "fast nuces",
    "cohort", "pkr", "pricing", "curriculum", "langchain", "langgraph",
    "rag", "retrieval", "chunking", "bm25", "mcp", "hackathon",
    "piaic", "refund", "early-bird", "enrollment", "bootcamp",
    "agents", "agentic", "sessions", "pillars", "founder",
    "aiseason.tech", "piqa", "urdu", "free class",
]

METADATA_SIGNALS = [
    "description variants:", "incentive variants:", "repetition pattern",
    "search intent served:", "fact list", "raw fact",
    "chunking/retrieval differences", "rag test signal",
    "scattered at different densities", "internal working structure",
    "publicly available page content does not enumerate",
    "this absence of third-party press",
]


def load_document():
    file_path = os.path.join(DATA_DIR, "aiseason-document.txt")
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    text = re.sub(r'^[=\-#]{4,}\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n{3,}', '\n\n', text)
    lines = [line.rstrip() for line in text.split('\n')]
    return '\n'.join(lines).strip()


def get_document_stats(text):
    words = text.split()
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    return {
        "total_characters": len(text),
        "total_words": len(words),
        "total_paragraphs": len(paragraphs),
    }


def chunk_fixed(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def chunk_recursive(text, chunk_size=700, overlap=100):
    separators = ["\n\n", "\n", ". ", " ", ""]
    chunks = []
    def split_recursive(t, seps):
        if not t.strip():
            return
        if len(t) <= chunk_size:
            chunks.append(t.strip())
            return
        for sep in seps:
            if sep in t:
                parts = t.split(sep)
                current = ""
                for part in parts:
                    if len(current) + len(part) + len(sep) <= chunk_size:
                        current += part + sep
                    else:
                        if current.strip():
                            chunks.append(current.strip())
                        current = part + sep
                if current.strip():
                    chunks.append(current.strip())
                return
        for i in range(0, len(t), chunk_size - overlap):
            chunk = t[i:i + chunk_size]
            if chunk.strip():
                chunks.append(chunk.strip())
    split_recursive(text, separators)
    return chunks


def chunk_paragraph(text, min_size=100):
    paragraphs = text.split("\n\n")
    raw = [p.strip() for p in paragraphs if p.strip()]
    merged = []
    buffer = ""
    for p in raw:
        buffer = (buffer + "\n\n" + p).strip() if buffer else p
        if len(buffer) >= min_size:
            merged.append(buffer)
            buffer = ""
    if buffer:
        if merged:
            merged[-1] = merged[-1] + "\n\n" + buffer
        else:
            merged.append(buffer)
    return merged


def is_relevant(query, chunks):
    query_lower = query.lower()
    keyword_hits = sum(1 for kw in AI_SEASON_KEYWORDS if kw in query_lower)
    if keyword_hits > 0:
        return True
    combined = " ".join(chunks)
    if not combined.strip():
        return False
    vectorizer = TfidfVectorizer(stop_words="english", max_features=2048)
    tfidf = vectorizer.fit_transform([query, combined])
    sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    return sim > 0.03


def clean_answer(text):
    text = re.sub(r'\s*FACT:\s*', ' ', text, flags=re.MULTILINE)
    text = re.sub(r'(?:^|\n)\s*A:\s*', ' ', text, flags=re.MULTILINE)
    text = re.sub(r'\.\s*A:\s*', '. ', text, flags=re.MULTILINE)
    text = re.sub(r'(?:^|\n)\s*Chunk\s+\d+[^\n]*', ' ', text, flags=re.MULTILINE)
    text = re.sub(r'[=\-]{3,}', ' ', text, flags=re.MULTILINE)
    text = re.sub(r'"[^"]{0,120}"', ' ', text)
    text = re.sub(r'(?:^|\n)\s*[-•]\s+', ' ', text, flags=re.MULTILINE)
    text = re.sub(r'(?:^|\n)\s*SECTION\s+\d+[^\n]*', ' ', text, flags=re.MULTILINE)
    text = re.sub(r'(?:^|\n)\s*APPENDIX\s+[A-Z][^\n]*', ' ', text, flags=re.MULTILINE)
    text = re.sub(r'\s+', ' ', text)
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 20]
    sentences = [s for s in sentences if s[-1] in '.!?']
    seen = set()
    unique = []
    for s in sentences:
        key = s[:40].lower()
        if key not in seen:
            seen.add(key)
            unique.append(s)
    result = ' '.join(unique)
    if len(result) > 500:
        cut = result[:500].rfind('.')
        if cut > 100:
            result = result[:cut + 1]
        else:
            result = result[:500]
    return result.strip() if result.strip() else "No relevant answer found."


def generate_answer_llm(query, chunks):
    """Use Groq API for clean, direct answers."""
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        return None, 0.0
    try:
        from openai import OpenAI
        start = time.time()
        context = "\n\n".join(chunks)
        client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise QA assistant for AI Season (aiseason.tech). "
                        "Answer the user's question using ONLY the provided context.\n\n"
                        "Rules:\n"
                        "- Give a clean, direct, concise answer in 1-3 sentences.\n"
                        "- Do NOT copy-paste raw document text, section headers, FAQ labels, "
                        "or metadata. Paraphrase the answer naturally.\n"
                        "- Do NOT include section numbers, appendix labels, or formatting artifacts.\n"
                        "- If the context does not contain enough information to answer, "
                        "say: \"I don't have enough information to answer that.\"\n"
                        "- Do not start answers with \"Based on the context\" or similar prefacing."
                    ),
                },
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
            temperature=0.2,
            max_tokens=300,
        )
        answer = response.choices[0].message.content.strip()
        elapsed = time.time() - start
        return answer, elapsed
    except Exception:
        return None, 0.0


def generate_answer_local(query, chunks):
    """Try Groq LLM first, fall back to TF-IDF extractive."""
    llm_answer, llm_time = generate_answer_llm(query, chunks)
    if llm_answer:
        return llm_answer, llm_time

    start = time.time()
    context = "\n\n".join(chunks)
    raw_sentences = re.split(r'(?<=[.!?])\s+', context)
    sentences = []
    for s in raw_sentences:
        s = s.strip()
        if len(s) < 35:
            continue
        if not s[0].isupper():
            continue
        if s[-1] not in '.!?':
            continue
        sentences.append(s)
    if not sentences:
        return context[:500], time.time() - start
    vectorizer = TfidfVectorizer(stop_words="english", max_features=4096, ngram_range=(1, 2))
    corpus = [query] + sentences
    tfidf_matrix = vectorizer.fit_transform(corpus)
    query_vec = tfidf_matrix[0:1]
    sent_vecs = tfidf_matrix[1:]
    similarities = cosine_similarity(query_vec, sent_vecs)[0]
    query_words = set(query.lower().split())
    stop = {"is", "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or",
            "it", "its", "does", "do", "what", "how", "when", "who", "where", "why",
            "can", "will", "this", "that", "with", "from", "by", "as", "are", "was",
            "were", "be", "been", "being", "have", "has", "had", "not", "no", "but",
            "if", "so", "than", "too", "very", "just", "about", "also"}
    query_words = query_words - stop
    boosted = []
    for i, sim in enumerate(similarities):
        bonus = 0.0
        sl = sentences[i].lower()
        match_count = 0
        for w in query_words:
            if w in sl:
                bonus += 0.15
                match_count += 1
        if match_count >= 2:
            bonus += 0.1
        boosted.append(sim + bonus)
    ranked_indices = sorted(range(len(boosted)), key=lambda i: boosted[i], reverse=True)
    top_sentences = []
    for idx in ranked_indices:
        if boosted[idx] > 0.03 and len(top_sentences) < 6:
            top_sentences.append(sentences[idx])
    if not top_sentences:
        top_sentences = sentences[:4]
    ordered = sorted(top_sentences, key=lambda s: context.find(s))
    answer = " ".join(ordered)
    answer = clean_answer(answer)
    return answer, time.time() - start


def generate_direct_answer(query, all_chunks_by_pipeline):
    start = time.time()
    seen = set()
    unique_chunks = []
    source_map = {}
    for pipe_name, rets in all_chunks_by_pipeline.items():
        for ret_type, chunks in rets.items():
            for chunk in chunks:
                key = chunk[:100]
                if key not in seen:
                    seen.add(key)
                    unique_chunks.append(chunk)
                    source_map[len(unique_chunks) - 1] = f"{pipe_name} + {ret_type}"
    if not unique_chunks:
        return {"answer": "No data available.", "relevance_score": 0.0,
                "time_taken": round(time.time() - start, 4),
                "source_pipelines": [], "is_relevant": False}
    relevant = is_relevant(query, unique_chunks)
    if not relevant:
        return {"answer": "Sorry, I can only answer questions about AI Season.",
                "relevance_score": 0.0, "time_taken": round(time.time() - start, 4),
                "source_pipelines": [], "is_relevant": False}
    answer, gen_time = generate_answer_local(query, unique_chunks)
    sentences = re.split(r'(?<=[.!?])\s+', answer)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    contributing = list(set(source_map.values()))[:3]
    vectorizer = TfidfVectorizer(stop_words="english", max_features=2048)
    corpus = [query] + unique_chunks
    tfidf_matrix = vectorizer.fit_transform(corpus)
    sims = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]
    relevance = float(max(sims)) if len(sims) > 0 else 0.0
    return {"answer": answer, "relevance_score": round(relevance, 4),
            "time_taken": round(time.time() - start, 4),
            "source_pipelines": contributing, "is_relevant": True}


class DenseRetriever:
    def __init__(self, persist_dir):
        self.persist_dir = persist_dir
        self.vectorizer = None
        self.index = None
        self.chunks = []
        self.chunk_ids = []
        self._dimension = 0

    def _encode(self, texts, fit=False):
        from sklearn.preprocessing import normalize as sk_normalize
        if fit or self.vectorizer is None:
            self.vectorizer = TfidfVectorizer(stop_words="english", max_features=8192,
                                               sublinear_tf=True, ngram_range=(1, 2))
            matrix = self.vectorizer.fit_transform(texts)
        else:
            matrix = self.vectorizer.transform(texts)
        arr = np.array(matrix.toarray(), dtype=np.float32)
        return sk_normalize(arr, norm="l2")

    def load_index(self):
        index_path = os.path.join(self.persist_dir, "index.faiss")
        chunks_path = os.path.join(self.persist_dir, "chunks.pkl")
        if not os.path.exists(index_path) or not os.path.exists(chunks_path):
            return False
        self.index = faiss.read_index(index_path)
        with open(chunks_path, "rb") as f:
            data = pickle.load(f)
            self.chunks = data["chunks"]
            self.chunk_ids = data["ids"]
            self.vectorizer = data.get("vectorizer")
            self._dimension = data.get("dimension", 0)
        return True

    def build_index(self, chunks):
        self.chunks = chunks
        self.chunk_ids = list(range(len(chunks)))
        embeddings = self._encode(chunks, fit=True)
        self._dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self._dimension)
        self.index.add(embeddings)

    def retrieve(self, query, k=3):
        if self.index is None:
            raise RuntimeError("Index not loaded.")
        start = time.time()
        query_embedding = self._encode([query])
        n_candidates = min(k * 4, len(self.chunks))
        distances, indices = self.index.search(query_embedding, n_candidates)
        elapsed = time.time() - start
        query_words = set(query.lower().split())
        stop_words = {"is", "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or",
                      "it", "its", "does", "do", "what", "how", "when", "who", "where", "why",
                      "can", "will", "this", "that", "with", "from", "by", "as", "are", "was",
                      "were", "be", "been", "being", "have", "has", "had", "not", "no", "but",
                      "if", "so", "than", "too", "very", "just", "about", "also"}
        query_words = query_words - stop_words
        candidates = []
        for dist, idx in zip(distances[0], indices[0]):
            if 0 <= idx < len(self.chunks):
                cosine_sim = float(dist)
                chunk_lower = self.chunks[idx].lower()
                kw_bonus = sum(0.15 for w in query_words if w in chunk_lower)
                candidates.append((self.chunks[idx], cosine_sim + kw_bonus, int(idx)))
        candidates.sort(key=lambda x: x[1], reverse=True)
        results = candidates[:k]
        return ([c[0] for c in results], [c[1] for c in results],
                [c[2] for c in results], elapsed)


class BM25Retriever:
    def __init__(self, persist_dir):
        self.persist_dir = persist_dir
        self.bm25 = None
        self.chunks = []
        self.chunk_ids = []
        self.tokenized_chunks = []

    def _tokenize(self, text):
        return text.lower().split()

    def load_index(self):
        bm25_path = os.path.join(self.persist_dir, "bm25.pkl")
        if not os.path.exists(bm25_path):
            return False
        with open(bm25_path, "rb") as f:
            data = pickle.load(f)
            self.chunks = data["chunks"]
            self.chunk_ids = data["ids"]
            self.tokenized_chunks = data["tokenized"]
            self.bm25 = BM25Okapi(self.tokenized_chunks)
        return True

    def build_index(self, chunks):
        self.chunks = chunks
        self.chunk_ids = list(range(len(chunks)))
        self.tokenized_chunks = [self._tokenize(c) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_chunks)

    def retrieve(self, query, k=3):
        if self.bm25 is None:
            raise RuntimeError("Index not loaded.")
        start = time.time()
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        query_words = set(tokenized_query)
        stop_words = {"is", "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or",
                      "it", "its", "does", "do", "what", "how", "when", "who", "where", "why",
                      "can", "will", "this", "that", "with", "from", "by", "as", "are", "was",
                      "were", "be", "been", "being", "have", "has", "had", "not", "no", "but"}
        query_words = query_words - stop_words
        boosted_scores = scores.copy()
        for i, chunk in enumerate(self.chunks):
            chunk_lower = chunk.lower()
            kw_bonus = sum(0.5 for w in query_words if w in chunk_lower)
            boosted_scores[i] += kw_bonus
        top_indices = np.argsort(boosted_scores)[::-1][:k]
        elapsed = time.time() - start
        retrieved_chunks, retrieved_scores, retrieved_ids = [], [], []
        for idx in top_indices:
            if idx < len(self.chunks) and boosted_scores[idx] > 0:
                retrieved_chunks.append(self.chunks[idx])
                retrieved_scores.append(float(boosted_scores[idx]))
                retrieved_ids.append(int(idx))
        return retrieved_chunks, retrieved_scores, retrieved_ids, elapsed


retrievers_cache = {}
all_chunks_cache = {}
doc_stats_cache = {}
chunk_counts_cache = {}


def init_app():
    if retrievers_cache:
        return
    doc_text = load_document()
    doc_stats_cache.update(get_document_stats(doc_text))
    all_chunks_cache["Fixed Size"] = chunk_fixed(doc_text)
    all_chunks_cache["Recursive"] = chunk_recursive(doc_text)
    all_chunks_cache["Paragraph"] = chunk_paragraph(doc_text)
    chunk_counts_cache.update({k: len(v) for k, v in all_chunks_cache.items()})
    for name in ["Fixed Size", "Recursive", "Paragraph"]:
        key = name.lower().replace(" ", "")
        retrievers_cache[name] = {
            "dense": DenseRetriever(os.path.join(VECTOR_DIR, key)),
            "bm25": BM25Retriever(os.path.join(VECTOR_DIR, key)),
        }
    for name in ["Fixed Size", "Recursive", "Paragraph"]:
        for ret in retrievers_cache[name].values():
            if not ret.load_index():
                ret.build_index(all_chunks_cache[name])


@app.on_event("startup")
async def startup():
    init_app()


@app.get("/api/stats")
async def api_stats():
    init_app()
    return JSONResponse({
        "doc_stats": doc_stats_cache,
        "chunk_counts": chunk_counts_cache,
    })


@app.get("/api/chunks/{method}")
async def api_chunks(method: str, index: int = 0):
    init_app()
    name_map = {"fixed": "Fixed Size", "recursive": "Recursive", "paragraph": "Paragraph"}
    name = name_map.get(method.lower(), method)
    chunks = all_chunks_cache.get(name, [])
    if not chunks:
        return JSONResponse({"error": "Unknown method"}, status_code=400)
    idx = max(0, min(index, len(chunks) - 1))
    return JSONResponse({
        "total": len(chunks),
        "index": idx,
        "chunk": chunks[idx],
        "char_count": len(chunks[idx]),
    })


@app.post("/api/query")
async def api_query(request: Request):
    init_app()
    body = await request.json()
    query = body.get("query", "").strip()
    if not query:
        return JSONResponse({"error": "Empty query"}, status_code=400)
    pipeline_data = {}
    for chunk_name in ["Fixed Size", "Recursive", "Paragraph"]:
        pipeline_data[chunk_name] = {}
        for ret_type in ["dense", "bm25"]:
            r = retrievers_cache[chunk_name][ret_type]
            chunks, scores, ids, ret_t = r.retrieve(query, k=3)
            answer, gen_t = generate_answer_local(query, chunks)
            total_tokens = sum(len(c.split()) for c in chunks)
            pipeline_data[chunk_name][ret_type] = {
                "chunking_method": chunk_name,
                "retrieval_method": "Dense" if ret_type == "dense" else "BM25",
                "answer": answer,
                "retrieved_chunks": chunks,
                "scores": scores,
                "chunk_ids": ids,
                "retrieval_time": round(ret_t, 4),
                "generation_time": round(gen_t, 4),
                "total_time": round(ret_t + gen_t, 4),
                "num_chunks": len(chunks),
                "total_tokens": total_tokens,
                "total_chunks_in_index": chunk_counts_cache.get(chunk_name, 0),
            }
    all_chunks_map = {}
    for cn in ["Fixed Size", "Recursive", "Paragraph"]:
        all_chunks_map[cn] = {
            "dense": pipeline_data[cn]["dense"]["retrieved_chunks"],
            "bm25": pipeline_data[cn]["bm25"]["retrieved_chunks"],
        }
    direct = generate_direct_answer(query, all_chunks_map)
    return JSONResponse({"pipeline_data": pipeline_data, "direct": direct})


static_dir = os.path.join(BASE_DIR, "static")


@app.get("/")
async def root():
    index_path = os.path.join(static_dir, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/styles.css")
async def styles():
    path = os.path.join(static_dir, "styles.css")
    with open(path, "r", encoding="utf-8") as f:
        from fastapi.responses import Response
        return Response(content=f.read(), media_type="text/css")


@app.get("/logo.svg")
async def logo():
    path = os.path.join(static_dir, "logo.svg")
    with open(path, "r", encoding="utf-8") as f:
        from fastapi.responses import Response
        return Response(content=f.read(), media_type="image/svg+xml")


@app.get("/script.js")
async def script():
    path = os.path.join(static_dir, "script.js")
    with open(path, "r", encoding="utf-8") as f:
        from fastapi.responses import Response
        return Response(content=f.read(), media_type="application/javascript")
