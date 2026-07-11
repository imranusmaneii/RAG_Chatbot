"""
Helper utility module.

Provides answer generation using OpenAI (if key available) or
a local extractive TF-IDF based approach.
"""

import os
import re
import time
from typing import List
from dotenv import load_dotenv

load_dotenv()

AI_SEASON_KEYWORDS = [
    "ai season", "aiseason", "abdul rahman", "azam", "fast nuces",
    "cohort", "pkr", "pricing", "curriculum", "langchain", "langgraph",
    "rag", "retrieval", "chunking", "bm25", "mcp", "hackathon",
    "piaic", "refund", "early-bird", "enrollment", "bootcamp",
    "agents", "agentic", "sessions", "pillars", "founder",
    "aiseason.tech", "piqa", "urdu", "free class",
]

# Words that signal metadata / analysis text (not real content)
METADATA_SIGNALS = [
    "description variants:", "incentive variants:", "repetition pattern",
    "search intent served:", "fact list", "raw fact",
    "chunking/retrieval differences", "rag test signal",
    "scattered at different densities", "internal working structure",
    "publicly available page content does not enumerate",
    "this absence of third-party press",
]


def _build_context(chunks: List[str]) -> str:
    return "\n\n".join(chunks)


def _is_relevant(query: str, chunks: List[str]) -> bool:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    query_lower = query.lower()
    keyword_hits = sum(1 for kw in AI_SEASON_KEYWORDS if kw in query_lower)
    if keyword_hits > 0:
        return True

    combined = " ".join(chunks)
    if not combined.strip():
        return False

    vectorizer = TfidfVectorizer(stop_words="english", max_features=2048)
    corpus = [query] + [combined]
    tfidf_matrix = vectorizer.fit_transform(corpus)
    sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return sim > 0.03


def _is_metadata_line(s: str) -> bool:
    """Check if a sentence is metadata / analysis rather than real content."""
    sl = s.lower()
    for signal in METADATA_SIGNALS:
        if signal in sl:
            return True
    # Lines that are mostly punctuation, numbers, or formatting
    if re.match(r'^[\d\s.\-/()=:,]+$', s):
        return True
    return False


def _clean_answer(text: str) -> str:
    """Clean up answer text for readability — strip document artifacts."""
    # Remove FACT: prefixes
    text = re.sub(r'\s*FACT:\s*', ' ', text, flags=re.MULTILINE)
    # Remove A: and Q: prefixes
    text = re.sub(r'(?:^|\n)\s*A:\s*', ' ', text, flags=re.MULTILINE)
    text = re.sub(r'\.\s*A:\s*', '. ', text, flags=re.MULTILINE)
    text = re.sub(r'(?:^|\n)\s*Q:\s*[^\n]+\n?', '', text, flags=re.MULTILINE)
    text = re.sub(r'\s*Q:\s+(?=[A-Z])', ' ', text)
    # Remove section/appendix headers
    text = re.sub(r'(?:^|\n)\s*SECTION\s+\d+[^\n]*', ' ', text, flags=re.MULTILINE)
    text = re.sub(r'(?:^|\n)\s*APPENDIX\s+[A-Z][^\n]*', ' ', text, flags=re.MULTILINE)
    text = re.sub(r'(?:^|\n)\s*\d+\.\d+\s+/[\w\-]+[^\n]*', '', text, flags=re.MULTILINE)
    text = re.sub(r'(?:^|\n)\s*Search intent served:[^\n]*', '', text, flags=re.MULTILINE)
    text = re.sub(r'(?:^|\n)\s*Role:[^\n]*', '', text, flags=re.MULTILINE)
    # Remove Chunk N headers
    text = re.sub(r'(?:^|\n)\s*Chunk\s+\d+[^\n]*', ' ', text, flags=re.MULTILINE)
    # Remove sample test query blocks
    text = re.sub(r'SAMPLE TEST QUERIES.*?(?=(?:SECTION|$))', ' ', text, flags=re.DOTALL | re.IGNORECASE)
    # Remove description variant blocks
    text = re.sub(r'[A-Z][a-z]+\s+description\s+variants:.*?(?=(?:[A-Z][a-z]+\s+|$))', ' ', text, flags=re.DOTALL)
    text = re.sub(r'Refund\s+incentive\s+variants:.*?(?=$)', ' ', text, flags=re.DOTALL)
    # Remove === and --- separators
    text = re.sub(r'[=\-]{3,}', ' ', text, flags=re.MULTILINE)
    # Remove quoted fragments
    text = re.sub(r'"[^"]{0,120}"', ' ', text)
    # Remove bullet points
    text = re.sub(r'(?:^|\n)\s*[-•]\s+', ' ', text, flags=re.MULTILINE)
    # Remove lines that are just formatting (e.g. "1.1 Program Format")
    text = re.sub(r'(?:^|\n)\s*\d+\.\d+\s+[A-Z][^\n]*\n?', ' ', text, flags=re.MULTILINE)
    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text)
    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 20]
    # Filter: must end with proper sentence punctuation
    sentences = [s for s in sentences if s[-1] in '.!?']
    # Filter out metadata-like sentences
    sentences = [s for s in sentences if not _is_metadata_line(s)]
    # Remove duplicate-ish sentences
    seen = set()
    unique = []
    for s in sentences:
        key = s[:40].lower()
        if key not in seen:
            seen.add(key)
            unique.append(s)
    # Limit to ~500 chars for a clean, concise answer
    result = ' '.join(unique)
    if len(result) > 500:
        cut = result[:500].rfind('.')
        if cut > 100:
            result = result[:cut + 1]
        else:
            result = result[:500]
    return result.strip() if result.strip() else "No relevant answer found."


def generate_answer_local(query: str, chunks: List[str]) -> tuple:
    """
    Extractive answer generation: keyword boost + TF-IDF scoring.
    Returns (answer, time_taken).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    start = time.time()
    context = _build_context(chunks)

    # Split into sentences
    raw_sentences = re.split(r'(?<=[.!?])\s+', context)

    # Filter: valid sentences only
    sentences = []
    for s in raw_sentences:
        s = s.strip()
        if len(s) < 35:
            continue
        if not s[0].isupper():
            continue
        if s[-1] not in '.!?':
            continue
        if _is_metadata_line(s):
            continue
        # Skip lines starting with formatting artifacts
        if re.match(r'^(Chunk\s+\d|SECTION\s|APPENDIX\s|\d+\.\d+\s+/)', s):
            continue
        sentences.append(s)

    if not sentences:
        sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 25]

    if not sentences:
        return context[:500], time.time() - start

    # TF-IDF scoring
    vectorizer = TfidfVectorizer(stop_words="english", max_features=4096, ngram_range=(1, 2))
    corpus = [query] + sentences
    tfidf_matrix = vectorizer.fit_transform(corpus)

    query_vec = tfidf_matrix[0:1]
    sent_vecs = tfidf_matrix[1:]
    similarities = cosine_similarity(query_vec, sent_vecs)[0]

    # Keyword boost: sentences containing query words get a bonus
    query_words = set(query.lower().split())
    # Remove stop words from query words
    stop = {"is", "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or", "it", "its", "does", "do", "what", "how", "when", "who", "where", "why", "can", "will", "this", "that", "with", "from", "by", "as", "are", "was", "were", "be", "been", "being", "have", "has", "had", "not", "no", "but", "if", "so", "than", "too", "very", "just", "about", "also"}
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
        # Extra boost for sentences matching multiple query words
        if match_count >= 2:
            bonus += 0.1
        boosted.append(sim + bonus)

    ranked_indices = sorted(range(len(boosted)), key=lambda i: boosted[i], reverse=True)

    # Collect top sentences
    top_sentences = []
    for idx in ranked_indices:
        if boosted[idx] > 0.03 and len(top_sentences) < 6:
            top_sentences.append(sentences[idx])

    if not top_sentences:
        top_sentences = sentences[:4]

    # Re-order by document position
    ordered = sorted(top_sentences, key=lambda s: context.find(s))
    answer = " ".join(ordered)
    answer = _clean_answer(answer)

    # Post-validation: if answer doesn't contain any query keywords, try harder
    query_words_check = set(query.lower().split()) - {"is", "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or", "it", "its", "does", "do", "what", "how", "when", "who", "where", "why", "can", "will", "this", "that", "with", "from", "by", "as"}
    answer_lower = answer.lower()
    if not any(w in answer_lower for w in query_words_check if len(w) > 2):
        # Answer is off-topic — find chunks that DO contain the keywords
        relevant_chunks = []
        for chunk in chunks:
            cl = chunk.lower()
            if any(w in cl for w in query_words_check if len(w) > 2):
                relevant_chunks.append(chunk)
        if relevant_chunks:
            context2 = "\n\n".join(relevant_chunks)
            sents2 = re.split(r'(?<=[.!?])\s+', context2)
            sents2 = [s.strip() for s in sents2 if len(s.strip()) > 35 and s.strip()[0].isupper() and s.strip()[-1] in '.!?']
            if sents2:
                from sklearn.feature_extraction.text import TfidfVectorizer as TV2
                from sklearn.metrics.pairwise import cosine_similarity as CS2
                vec2 = TV2(stop_words="english", max_features=4096, ngram_range=(1, 2))
                corp2 = [query] + sents2
                tf2 = vec2.fit_transform(corp2)
                sims2 = CS2(tf2[0:1], tf2[1:])[0]
                ranked2 = sims2.argsort()[::-1]
                top2 = [sents2[i] for i in ranked2 if sims2[i] > 0.02][:4]
                if top2:
                    ordered2 = sorted(top2, key=lambda s: context2.find(s))
                    candidate = " ".join(ordered2)
                    candidate = _clean_answer(candidate)
                    if len(candidate) > len(answer):
                        answer = candidate

    elapsed = time.time() - start
    return answer, elapsed


def generate_answer_openai(query: str, chunks: List[str], api_key: str) -> tuple:
    from openai import OpenAI

    start = time.time()
    context = _build_context(chunks)
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )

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
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            },
        ],
        temperature=0.2,
        max_tokens=300,
    )

    answer = response.choices[0].message.content.strip()
    elapsed = time.time() - start
    return answer, elapsed


def generate_answer(query: str, chunks: List[str]) -> tuple:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if api_key:
        try:
            return generate_answer_openai(query, chunks, api_key)
        except Exception:
            pass
    return generate_answer_local(query, chunks)


def generate_direct_answer(query: str, all_chunks_by_pipeline: dict) -> dict:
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

    relevant = _is_relevant(query, unique_chunks)

    if not relevant:
        elapsed = time.time() - start
        return {
            "answer": "Sorry, I can only answer questions about AI Season. Your question appears to be unrelated to the AI Season knowledge base.",
            "relevance_score": 0.0,
            "time_taken": round(elapsed, 4),
            "source_pipelines": [],
            "is_relevant": False,
        }

    answer, gen_time = generate_answer(query, unique_chunks)

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vectorizer = TfidfVectorizer(stop_words="english", max_features=2048)

    contributing = list(set(source_map.values()))[:3]

    corpus = [query] + unique_chunks
    tfidf_matrix = vectorizer.fit_transform(corpus)
    sims = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]
    relevance = float(max(sims)) if len(sims) > 0 else 0.0

    elapsed = time.time() - start
    return {
        "answer": answer,
        "relevance_score": round(relevance, 4),
        "time_taken": round(elapsed, 4),
        "source_pipelines": contributing,
        "is_relevant": True,
    }


def format_results(
    chunking_method: str,
    retrieval_method: str,
    answer: str,
    chunks: List[str],
    scores: List[float],
    chunk_ids: List[int],
    retrieval_time: float,
    generation_time: float,
    total_chunks_in_index: int = 0,
) -> dict:
    """Format results for display with token/chunk stats."""
    total_tokens_retrieved = sum(len(c.split()) for c in chunks)
    return {
        "chunking_method": chunking_method,
        "retrieval_method": retrieval_method,
        "answer": answer,
        "retrieved_chunks": chunks,
        "scores": scores,
        "chunk_ids": chunk_ids,
        "retrieval_time": round(retrieval_time, 4),
        "generation_time": round(generation_time, 4),
        "total_time": round(retrieval_time + generation_time, 4),
        "num_chunks": len(chunks),
        "total_tokens": total_tokens_retrieved,
        "total_chunks_in_index": total_chunks_in_index,
    }
