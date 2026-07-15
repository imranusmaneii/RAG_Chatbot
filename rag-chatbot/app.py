"""
AI Season RAG Chatbot — 3-Column Comparison Layout
Dark purple theme. 3 chunking  × 2 retrieval = 6 pipelines.
"""

import sys
import os
from dotenv import load_dotenv 

load_dotenv()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

from chunking.fixed_chunk import FixedChunker
from chunking.recursive_chunk import RecursiveChunkerD
from chunking.paragraph_chunk import ParagraphChunker
from retrieval.dense import DenseRetriever
from retrieval.bm25 import BM25Retriever
from utils.loader import load_document, get_document_stats
from utils.helper import generate_answer, generate_direct_answer, format_results

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Season RAG Comparison",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Base ─────────────────────────────────────────────────────────────── */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background: #0A0A0A !important;
    color: #FFFFFF !important;
    font-family: 'Inter', -apple-system, sans-serif !important;
}
html, body, [class*="css"] { background: #0A0A0A !important; }

/* ── Animated Background ─────────────────────────────────────────────── */
[data-testid="stAppViewContainer"] {
    position: relative;
    overflow: hidden;
}
[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background:
        radial-gradient(ellipse 600px 600px at 20% 20%, rgba(109,40,217,0.08) 0%, transparent 70%),
        radial-gradient(ellipse 500px 500px at 80% 30%, rgba(59,130,246,0.06) 0%, transparent 70%),
        radial-gradient(ellipse 400px 400px at 50% 80%, rgba(16,185,129,0.04) 0%, transparent 70%);
    animation: bgDrift 20s ease-in-out infinite alternate;
    pointer-events: none;
    z-index: 0;
}
@keyframes bgDrift {
    0%   { transform: translate(0, 0) rotate(0deg); }
    33%  { transform: translate(3%, -2%) rotate(1deg); }
    66%  { transform: translate(-2%, 3%) rotate(-1deg); }
    100% { transform: translate(1%, 1%) rotate(0.5deg); }
}
.bg-orb {
    position: fixed;
    border-radius: 50%;
    filter: blur(80px);
    pointer-events: none;
    z-index: 0;
    animation: orbFloat 12s ease-in-out infinite alternate;
}
.bg-orb-1 {
    width: 400px; height: 400px;
    top: 10%; left: 5%;
    background: rgba(109,40,217,0.07);
    animation-duration: 15s;
}
.bg-orb-2 {
    width: 350px; height: 350px;
    top: 50%; right: 5%;
    background: rgba(59,130,246,0.06);
    animation-duration: 18s;
    animation-delay: -5s;
}
.bg-orb-3 {
    width: 300px; height: 300px;
    bottom: 10%; left: 40%;
    background: rgba(139,92,246,0.05);
    animation-duration: 20s;
    animation-delay: -10s;
}
@keyframes orbFloat {
    0%   { transform: translate(0, 0) scale(1); opacity: 0.6; }
    50%  { transform: translate(30px, -20px) scale(1.1); opacity: 1; }
    100% { transform: translate(-20px, 30px) scale(0.95); opacity: 0.7; }
}
.hero::after {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background:
        radial-gradient(circle 2px at 10% 30%, rgba(167,139,250,0.3) 0%, transparent 100%),
        radial-gradient(circle 1.5px at 30% 70%, rgba(109,40,217,0.25) 0%, transparent 100%),
        radial-gradient(circle 2px at 50% 20%, rgba(59,130,246,0.2) 0%, transparent 100%),
        radial-gradient(circle 1px at 70% 60%, rgba(16,185,129,0.2) 0%, transparent 100%),
        radial-gradient(circle 1.5px at 90% 40%, rgba(139,92,246,0.25) 0%, transparent 100%),
        radial-gradient(circle 1px at 20% 80%, rgba(109,40,217,0.15) 0%, transparent 100%),
        radial-gradient(circle 2px at 80% 85%, rgba(59,130,246,0.2) 0%, transparent 100%);
    animation: sparkle 4s ease-in-out infinite alternate;
    pointer-events: none;
    z-index: 0;
}
@keyframes sparkle {
    0%   { opacity: 0.4; }
    50%  { opacity: 0.9; }
    100% { opacity: 0.5; }
}
.hero-title .acc {
    background: linear-gradient(135deg, #7C3AED, #A78BFA, #60A5FA);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: shimmer 3s ease-in-out infinite;
    background-size: 200% 200%;
}
@keyframes shimmer {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
.pipeline-card { position: relative; z-index: 1; }
.direct-card { position: relative; z-index: 1; }
.explore-card { position: relative; z-index: 1; }
.section-label { position: relative; z-index: 1; }
.row-label { position: relative; z-index: 1; }
.empty { position: relative; z-index: 1; }

/* ── Sidebar ──────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] { background: #080808 !important; border-right: 1px solid #1A1A1A !important; }
section[data-testid="stSidebar"] * { color: #A1A1AA !important; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #FFFFFF !important; }
section[data-testid="stSidebar"] hr { border-color: #1A1A1A !important; }
section[data-testid="stSidebar"] .stSuccess { background: rgba(109,40,217,0.1) !important; border: 1px solid rgba(109,40,217,0.25) !important; border-radius: 8px !important; }
section[data-testid="stSidebar"] .stSuccess * { color: #A78BFA !important; }
section[data-testid="stSidebar"] .stButton > button { background: transparent !important; border: 1px solid #1A1A1A !important; border-radius: 8px !important; color: #71717A !important; font-size: 0.8rem !important; width: 100% !important; text-align: left !important; transition: all 0.2s !important; }
section[data-testid="stSidebar"] .stButton > button:hover { border-color: #6D28D9 !important; color: #FFF !important; background: rgba(109,40,217,0.06) !important; }

/* ── Header ───────────────────────────────────────────────────────────── */
.hero { text-align: center; padding: 2.5rem 2rem 1.5rem; position: relative; }
.hero::before { content: ''; position: absolute; top: 40%; left: 50%; transform: translate(-50%,-50%); width: 700px; height: 400px; background: radial-gradient(ellipse, rgba(109,40,217,0.07) 0%, transparent 70%); pointer-events: none; }
.hero-title { font-size: 2.8rem; font-weight: 800; color: #FFFFFF; letter-spacing: -1.5px; margin: 0; position: relative; z-index: 1; }
.hero-title .acc {
    background: linear-gradient(135deg, #7C3AED, #A78BFA, #60A5FA);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    background-size: 200% 200%;
    animation: shimmer 3s ease-in-out infinite;
}
.hero-sub { font-size: 1rem; color: #71717A; margin-top: 0.6rem; position: relative; z-index: 1; }
.badges { display: flex; justify-content: center; gap: 0.5rem; margin-top: 1rem; flex-wrap: wrap; position: relative; z-index: 1; }
.badge { display: inline-flex; align-items: center; gap: 0.3rem; background: #111; border: 1px solid #1E1E1E; border-radius: 20px; padding: 0.3rem 0.8rem; font-size: 0.72rem; color: #71717A; font-weight: 500; transition: all 0.2s; }
.badge:hover { border-color: #6D28D9; color: #A78BFA; box-shadow: 0 0 20px rgba(109,40,217,0.1); }

/* ── Input ────────────────────────────────────────────────────────────── */
.stTextInput > div > div > input { background: #111 !important; border: 1px solid #1E1E1E !important; border-radius: 14px !important; color: #FFF !important; font-size: 0.95rem !important; height: 50px !important; padding-left: 1rem !important; }
.stTextInput > div > div > input:focus { border-color: #6D28D9 !important; box-shadow: 0 0 0 3px rgba(109,40,217,0.1) !important; }
.stTextInput > div > div > input::placeholder { color: #3F3F46 !important; }
.stTextInput > label { display: none !important; }
.stButton > button { background: linear-gradient(135deg, #6D28D9, #7C3AED) !important; color: #FFF !important; border: none !important; border-radius: 14px !important; font-weight: 600 !important; font-size: 0.9rem !important; height: 50px !important; box-shadow: 0 4px 20px rgba(109,40,217,0.2) !important; transition: all 0.25s !important; }
.stButton > button:hover { box-shadow: 0 4px 30px rgba(109,40,217,0.35) !important; transform: translateY(-1px) !important; }

/* ── Output Cards — Float on hover ────────────────────────────────────── */
.pipeline-card {
    background: #111;
    border: 1px solid #1E1E1E;
    border-radius: 14px;
    padding: 1.1rem;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    cursor: default;
}
.pipeline-card:hover {
    transform: translateY(-4px);
    border-color: rgba(109,40,217,0.35);
    box-shadow: 0 8px 30px rgba(109,40,217,0.12), 0 2px 8px rgba(0,0,0,0.3);
}
.card-header { display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.7rem; }
.card-icon { width: 30px; height: 30px; border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 0.75rem; font-weight: 700; color: #FFF; flex-shrink: 0; }
.card-icon.fx { background: rgba(109,40,217,0.2); }
.card-icon.rc { background: rgba(59,130,246,0.2); }
.card-icon.pg { background: rgba(16,185,129,0.2); }
.card-title { font-size: 0.88rem; font-weight: 700; color: #FFF; }
.card-chunks { font-size: 0.68rem; color: #52525B; }

/* ── Answer Box (inside card) ─────────────────────────────────────────── */
.answer-box {
    background: rgba(109,40,217,0.06);
    border: 1px solid rgba(109,40,217,0.15);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.5rem;
    min-height: 50px;
}
.answer-label { font-size: 0.65rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 0.4rem; display: flex; align-items: center; gap: 0.4rem; }
.answer-label.dense { color: #60A5FA; }
.answer-label.bm25 { color: #34D399; }
.answer-text { font-size: 0.82rem; color: #D4D4D8; line-height: 1.75; white-space: pre-line; }
.answer-meta { display: flex; gap: 0.6rem; margin-top: 0.5rem; padding-top: 0.4rem; border-top: 1px solid rgba(109,40,217,0.08); flex-wrap: wrap; }
.answer-meta span { font-size: 0.65rem; color: #52525B; background: rgba(255,255,255,0.03); padding: 0.15rem 0.45rem; border-radius: 4px; }
.answer-meta span strong { color: #71717A; }

/* ── Stats row inside card ────────────────────────────────────────────── */
.card-stats {
    display: flex; gap: 0.5rem; margin-top: 0.5rem; flex-wrap: wrap;
}
.card-stat {
    background: rgba(255,255,255,0.03);
    border: 1px solid #1E1E1E;
    border-radius: 6px;
    padding: 0.3rem 0.6rem;
    text-align: center;
    flex: 1;
    min-width: 60px;
}
.card-stat-val { font-size: 0.85rem; font-weight: 700; color: #A78BFA; }
.card-stat-lbl { font-size: 0.58rem; color: #52525B; text-transform: uppercase; letter-spacing: 0.5px; margin-top: 0.1rem; }

/* ── Expander — Hamburger lines instead of arrow ─────────────────────── */
[data-testid="stExpander"] { background: transparent !important; border: 1px solid #1E1E1E !important; border-radius: 8px !important; }
[data-testid="stExpander"] summary { color: #52525B !important; font-size: 0.72rem !important; padding: 0.3rem 0.5rem !important; }
[data-testid="stExpander"] [data-testid="stExpanderContent"] { background: transparent !important; }
[data-testid="stExpander"] summary svg {
    display: none !important;
}
[data-testid="stExpander"] summary::after {
    content: '';
    display: inline-block;
    width: 14px;
    height: 10px;
    background:
        linear-gradient(to right, #52525B, #52525B) top    / 14px 1.5px no-repeat,
        linear-gradient(to right, #52525B, #52525B) center  / 14px 1.5px no-repeat,
        linear-gradient(to right, #52525B, #52525B) bottom  / 14px 1.5px no-repeat;
    margin-left: 6px;
    vertical-align: middle;
    transition: transform 0.25s ease;
    flex-shrink: 0;
}
[data-testid="stExpander"][data-open="true"] summary::after,
[data-testid="stExpander"]:has(> div[style*="display: block"]) summary::after {
    transform: rotate(90deg);
}

/* ── Section label ────────────────────────────────────────────────────── */
.section-label { font-size: 0.68rem; font-weight: 600; text-transform: uppercase; letter-spacing: 2px; color: #6D28D9; text-align: center; margin: 1.5rem 0 0.8rem; }

/* ── Row label ────────────────────────────────────────────────────────── */
.row-label { font-size: 0.75rem; font-weight: 600; color: #52525B; margin-bottom: 0.6rem; padding-left: 0.3rem; }

/* ── Empty state ──────────────────────────────────────────────────────── */
.empty { text-align: center; padding: 4rem 2rem; position: relative; }
.empty::before { content: ''; position: absolute; top: 50%; left: 50%; transform: translate(-50%,-50%); width: 500px; height: 350px; background: radial-gradient(ellipse, rgba(109,40,217,0.04) 0%, transparent 70%); pointer-events: none; }
.empty-icon { font-size: 2.5rem; margin-bottom: 0.8rem; opacity: 0.4; position: relative; z-index: 1; }
.empty-title { font-size: 1.2rem; font-weight: 600; color: #FFF; margin-bottom: 0.4rem; position: relative; z-index: 1; }
.empty-sub { font-size: 0.85rem; color: #3F3F46; position: relative; z-index: 1; }

/* ── Loading ──────────────────────────────────────────────────────────── */
.loading { text-align: center; padding: 3rem; }
.loading-title { font-size: 1rem; font-weight: 600; color: #FFF; margin-bottom: 1rem; }
.loading-step { font-size: 0.82rem; margin: 0.25rem 0; animation: fadeIn 0.3s ease forwards; }
.loading-step.active { color: #A78BFA; }
.loading-step.done { color: #6D28D9; }
.loading-step.pending { color: #27272A; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

/* ── Direct Answer Card ───────────────────────────────────────────────── */
.direct-card { background: linear-gradient(135deg, rgba(109,40,217,0.08), rgba(59,130,246,0.05)); border: 1px solid rgba(109,40,217,0.2); border-radius: 14px; padding: 1.3rem 1.5rem; margin-bottom: 0.5rem; transition: all 0.3s; }
.direct-card:hover { border-color: rgba(109,40,217,0.35); box-shadow: 0 4px 25px rgba(109,40,217,0.08); }
.direct-card.direct-offtopic { background: rgba(17,17,17,0.6); border-color: #1E1E1E; }
.direct-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.5rem; }
.direct-badge { display: inline-flex; align-items: center; gap: 0.4rem; background: rgba(109,40,217,0.15); border: 1px solid rgba(109,40,217,0.25); border-radius: 8px; padding: 0.3rem 0.8rem; font-size: 0.78rem; color: #A78BFA; font-weight: 600; }
.direct-meta { font-size: 0.72rem; color: #52525B; }
.direct-answer { font-size: 0.9rem; color: #E4E4E7; line-height: 1.85; white-space: pre-line; padding: 0 0.2rem; }
.direct-sources { margin-top: 0.6rem; padding-top: 0.5rem; border-top: 1px solid rgba(109,40,217,0.1); font-size: 0.7rem; color: #52525B; }

/* ── Explore Tab ──────────────────────────────────────────────────────── */
.explore-card {
    background: #111;
    border: 1px solid #1E1E1E;
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    transition: all 0.3s;
}
.explore-card:hover { border-color: rgba(109,40,217,0.25); }
.explore-title { font-size: 0.85rem; font-weight: 700; color: #FFF; margin-bottom: 0.6rem; display: flex; align-items: center; gap: 0.5rem; }
.explore-row { display: flex; justify-content: space-between; padding: 0.35rem 0; border-bottom: 1px solid rgba(255,255,255,0.03); font-size: 0.8rem; }
.explore-row:last-child { border-bottom: none; }
.explore-key { color: #52525B; }
.explore-val { color: #A1A1AA; font-weight: 500; }
.explore-val.highlight { color: #A78BFA; font-weight: 600; }

/* ── Footer ───────────────────────────────────────────────────────────── */
.footer { text-align: center; padding: 1.5rem 0 0.5rem; border-top: 1px solid #1A1A1A; margin-top: 2rem; }
.footer-text { font-size: 0.7rem; color: #27272A; letter-spacing: 0.5px; }

/* ── Global ───────────────────────────────────────────────────────────── */
h1,h2,h3,h4,h5,h6,p,span,div { color: #FFF; }
hr { border-color: #1A1A1A !important; }
.stSpinner > div { border-top-color: #7C3AED !important; }
.stAlert { background: #111 !important; border: 1px solid #1E1E1E !important; border-radius: 10px !important; }
.stTabs [data-baseweb="tab-list"] { gap: 0; border-bottom: 1px solid #1E1E1E; }
.stTabs [data-baseweb="tab"] { color: #52525B !important; font-size: 0.85rem !important; font-weight: 600 !important; }
.stTabs [aria-selected="true"] { color: #A78BFA !important; border-bottom-color: #6D28D9 !important; }
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #0A0A0A; }
::-webkit-scrollbar-thumb { background: #27272A; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #3F3F46; }
.chunk-divider { border-top: 1px solid #1A1A1A; margin: 0.3rem 0; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────────────────────
def render_sidebar(doc_stats: dict, chunk_counts: dict) -> None:
    with st.sidebar:
        st.markdown("## ✦ AI Season RAG")
        st.markdown("<p style='font-size:0.75rem;color:#3F3F46;margin-top:-0.3rem;'>Comparison Engine</p>", unsafe_allow_html=True)
        st.markdown("---")

        st.markdown("### Knowledge Base")
        st.markdown(
            "<div style='background:rgba(109,40,217,0.1);border:1px solid rgba(109,40,217,0.25);"
            "border-radius:8px;padding:0.4rem 0.8rem;font-size:0.82rem;color:#A78BFA;"
            "font-weight:600;display:inline-block;'>● Loaded</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div style='font-size:0.8rem;line-height:2;color:#A1A1AA;'>"
            f"<span style='color:#52525B;'>FILE</span> aiseason-document.txt<br>"
            f"<span style='color:#52525B;'>WORDS</span> {doc_stats['total_words']:,}<br>"
            f"<span style='color:#52525B;'>CHARS</span> {doc_stats['total_characters']:,}<br>"
            f"<span style='color:#52525B;'>SECTIONS</span> {doc_stats['total_paragraphs']:,}</div>",
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown("### Chunk Counts")
        for m, c in chunk_counts.items():
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;font-size:0.8rem;margin:0.2rem 0;'>"
                f"<span style='color:#52525B;'>{m}</span>"
                f"<span style='color:#A1A1AA;'>{c}</span></div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("### Config")
        st.markdown(
            "<div style='font-size:0.8rem;line-height:2;color:#A1A1AA;'>"
            "<span style='color:#52525B;'>DENSE</span> FAISS + TF-IDF<br>"
            "<span style='color:#52525B;'>SPARSE</span> BM25<br>"
            "<span style='color:#52525B;'>TOP-K</span> 3</div>",
            unsafe_allow_html=True,
        )

        st.markdown("---")
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if api_key:
            st.markdown("<span style='color:#A78BFA;font-size:0.8rem;'>● OpenAI GPT-3.5</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span style='color:#71717A;font-size:0.8rem;'>● Extractive TF-IDF</span>", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### Sample Queries")
        st.markdown(
            "<div style='font-size:0.72rem;color:#52525B;margin-bottom:0.5rem;'>"
            "Try asking about AI Season</div>",
            unsafe_allow_html=True,
        )
        for q in ["Who founded AI Season?", "How much does it cost?", "What are the curriculum pillars?", "When does Cohort 01 start?", "How does it compare to PIAIC?", "What is the refund incentive?"]:
            if st.button(q, key=f"s_{q[:15]}"):
                st.session_state["query"] = q
                st.session_state["run_query"] = True
                st.rerun()


def render_explore_tab(all_chunks, doc_text, doc_stats):
    """Render the Explore tab with KB details and chunk samples."""
    st.markdown('<div class="section-label">Knowledge Base Explorer</div>', unsafe_allow_html=True)

    # KB overview cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""
        <div class="explore-card">
            <div class="explore-title">📄 Document</div>
            <div class="explore-row"><span class="explore-key">File</span><span class="explore-val">aiseason-document.txt</span></div>
            <div class="explore-row"><span class="explore-key">Words</span><span class="explore-val highlight">{:,}</span></div>
            <div class="explore-row"><span class="explore-key">Characters</span><span class="explore-val highlight">{:,}</span></div>
            <div class="explore-row"><span class="explore-key">Paragraphs</span><span class="explore-val">{:,}</span></div>
        </div>
        """.format(doc_stats['total_words'], doc_stats['total_characters'], doc_stats['total_paragraphs']), unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="explore-card">
            <div class="explore-title" style="color:#7C3AED;">🔧 Fixed Size</div>
            <div class="explore-row"><span class="explore-key">Chunks</span><span class="explore-val highlight">{}</span></div>
            <div class="explore-row"><span class="explore-key">Avg Size</span><span class="explore-val">~500 chars</span></div>
            <div class="explore-row"><span class="explore-key">Overlap</span><span class="explore-val">50 chars</span></div>
            <div class="explore-row"><span class="explore-key">Type</span><span class="explore-val">Fixed sliding window</span></div>
        </div>
        """.format(len(all_chunks["Fixed Size"])), unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="explore-card">
            <div class="explore-title" style="color:#3B82F6;">🔄 Recursive</div>
            <div class="explore-row"><span class="explore-key">Chunks</span><span class="explore-val highlight">{}</span></div>
            <div class="explore-row"><span class="explore-key">Max Size</span><span class="explore-val">700 chars</span></div>
            <div class="explore-row"><span class="explore-key">Overlap</span><span class="explore-val">100 chars</span></div>
            <div class="explore-row"><span class="explore-key">Type</span><span class="explore-val">Hierarchy-aware split</span></div>
        </div>
        """.format(len(all_chunks["Recursive"])), unsafe_allow_html=True)
    with c4:
        st.markdown("""
        <div class="explore-card">
            <div class="explore-title" style="color:#10B981;">📄 Paragraph</div>
            <div class="explore-row"><span class="explore-key">Chunks</span><span class="explore-val highlight">{}</span></div>
            <div class="explore-row"><span class="explore-key">Min Size</span><span class="explore-val">100 chars</span></div>
            <div class="explore-row"><span class="explore-key">Split</span><span class="explore-val">Blank lines</span></div>
            <div class="explore-row"><span class="explore-key">Type</span><span class="explore-val">Semantic paragraphs</span></div>
        </div>
        """.format(len(all_chunks["Paragraph"])), unsafe_allow_html=True)

    st.markdown("")

    # Chunk sample explorer
    st.markdown('<div class="section-label">Chunk Samples by Method</div>', unsafe_allow_html=True)
    tab_fixed, tab_recursive, tab_para = st.tabs(["Fixed Size", "Recursive", "Paragraph"])

    with tab_fixed:
        chunks = all_chunks["Fixed Size"]
        st.markdown(f"<div style='font-size:0.78rem;color:#52525B;margin-bottom:0.5rem;'>{len(chunks)} total chunks · Sliding window (500/50)</div>", unsafe_allow_html=True)
        selected = st.selectbox("Select chunk", range(len(chunks)), format_func=lambda i: f"Chunk {i} ({len(chunks[i])} chars)", key="exp_fixed")
        st.markdown(f"<div style='background:#080808;border:1px solid #1E1E1E;border-radius:10px;padding:1rem;font-size:0.82rem;color:#A1A1AA;line-height:1.7;white-space:pre-wrap;word-break:break-word;'>{chunks[selected][:1500]}</div>", unsafe_allow_html=True)

    with tab_recursive:
        chunks = all_chunks["Recursive"]
        st.markdown(f"<div style='font-size:0.78rem;color:#52525B;margin-bottom:0.5rem;'>{len(chunks)} total chunks · Recursive hierarchy (700/100)</div>", unsafe_allow_html=True)
        selected = st.selectbox("Select chunk", range(len(chunks)), format_func=lambda i: f"Chunk {i} ({len(chunks[i])} chars)", key="exp_rec")
        st.markdown(f"<div style='background:#080808;border:1px solid #1E1E1E;border-radius:10px;padding:1rem;font-size:0.82rem;color:#A1A1AA;line-height:1.7;white-space:pre-wrap;word-break:break-word;'>{chunks[selected][:1500]}</div>", unsafe_allow_html=True)

    with tab_para:
        chunks = all_chunks["Paragraph"]
        st.markdown(f"<div style='font-size:0.78rem;color:#52525B;margin-bottom:0.5rem;'>{len(chunks)} total chunks · Paragraph split (min 100 chars)</div>", unsafe_allow_html=True)
        selected = st.selectbox("Select chunk", range(len(chunks)), format_func=lambda i: f"Chunk {i} ({len(chunks[i])} chars)", key="exp_para")
        st.markdown(f"<div style='background:#080808;border:1px solid #1E1E1E;border-radius:10px;padding:1rem;font-size:0.82rem;color:#A1A1AA;line-height:1.7;white-space:pre-wrap;word-break:break-word;'>{chunks[selected][:1500]}</div>", unsafe_allow_html=True)


# ── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    # Hero
    st.markdown("""
    <div class="bg-orb bg-orb-1"></div>
    <div class="bg-orb bg-orb-2"></div>
    <div class="bg-orb bg-orb-3"></div>
    <div class="hero">
        <div class="hero-title">✦ <span class="acc">AI Season</span> RAG Comparison</div>
        <div class="hero-sub">Compare three chunking strategies with two retrieval techniques and analyze how different RAG pipelines influence response quality.</div>
        <div class="badges">
            <span class="badge">◆ Python</span>
            <span class="badge">◆ LangChain</span>
            <span class="badge">◆ FAISS</span>
            <span class="badge">◆ BM25</span>
            <span class="badge">◆ Streamlit</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Load
    @st.cache_data(show_spinner=False)
    def load_kb():
        doc = load_document()
        return doc, get_document_stats(doc)

    doc_text, doc_stats = load_kb()

    @st.cache_data(show_spinner=False)
    def build_chunks():
        return {
            "Fixed Size": FixedChunker().chunk(doc_text),
            "Recursive": RecursiveChunker().chunk(doc_text),
            "Paragraph": ParagraphChunker().chunk(doc_text),
        }

    all_chunks = build_chunks()
    chunk_counts = {k: len(v) for k, v in all_chunks.items()}

    # Retrievers
    base_dir = os.path.dirname(os.path.abspath(__file__))
    retrievers = {}
    for name in ["Fixed Size", "Recursive", "Paragraph"]:
        key = name.lower().replace(" ", "")
        retrievers[name] = {
            "dense": DenseRetriever(os.path.join(base_dir, "vectorstores", key)),
            "bm25": BM25Retriever(os.path.join(base_dir, "vectorstores", key)),
        }

    with st.spinner("Loading indexes..."):
        for name, chunks in all_chunks.items():
            for ret in retrievers[name].values():
                if not ret.load_index():
                    ret.build_index(chunks)

    render_sidebar(doc_stats, chunk_counts)

    # ── Tabs ─────────────────────────────────────────────────────────────
    tab_query, tab_explore = st.tabs(["✦ Query", "🔍 Explore"])

    with tab_explore:
        render_explore_tab(all_chunks, doc_text, doc_stats)

    with tab_query:
        # ── Input ────────────────────────────────────────────────────────
        query_val = st.session_state.get("query", "")

        def run_query():
            st.session_state["run_query"] = True

        col1, col2 = st.columns([5, 1])
        with col1:
            query = st.text_input(
                "q",
                value=query_val,
                placeholder="What is AI Season?",
                label_visibility="collapsed",
                on_change=run_query,
            )
        with col2:
            clicked = st.button("✦ Ask", use_container_width=True)

        # Determine if we should run
        should_run = clicked or st.session_state.get("run_query", False)
        if should_run and query.strip():
            st.session_state["run_query"] = False
            st.markdown("---")

            loading_ph = st.empty()
            loading_ph.markdown("""
            <div class="loading">
                <div class="loading-title">Analyzing RAG Pipelines...</div>
                <div class="loading-step done">✓ Loading knowledge base</div><br>
                <div class="loading-step active">⟳ Testing retrieval strategies</div><br>
                <div class="loading-step pending">○ Comparing vector databases</div><br>
                <div class="loading-step pending">○ Evaluating response quality</div>
            </div>
            """, unsafe_allow_html=True)

            # Run all 6 pipelines
            pipeline_data = {}
            for chunk_name in ["Fixed Size", "Recursive", "Paragraph"]:
                pipeline_data[chunk_name] = {}
                for ret_type in ["dense", "bm25"]:
                    r = retrievers[chunk_name][ret_type]
                    chunks, scores, ids, ret_t = r.retrieve(query, k=3)
                    answer, gen_t = generate_answer(query, chunks)
                    total_tokens = sum(len(c.split()) for c in chunks)
                    pipeline_data[chunk_name][ret_type] = format_results(
                        chunking_method=chunk_name,
                        retrieval_method="Dense" if ret_type == "dense" else "BM25",
                        answer=answer, chunks=chunks, scores=scores,
                        chunk_ids=ids, retrieval_time=ret_t, generation_time=gen_t,
                        total_chunks_in_index=chunk_counts[chunk_name],
                    )

            loading_ph.empty()

            # ── Direct Answer ────────────────────────────────────────────
            all_chunks_map = {}
            for cn in ["Fixed Size", "Recursive", "Paragraph"]:
                all_chunks_map[cn] = {
                    "dense": pipeline_data[cn]["dense"]["retrieved_chunks"],
                    "bm25": pipeline_data[cn]["bm25"]["retrieved_chunks"],
                }
            direct = generate_direct_answer(query, all_chunks_map)

            if direct["is_relevant"]:
                sources = ", ".join(direct["source_pipelines"][:4])
                st.markdown(f"""
                <div class="direct-card">
                    <div class="direct-header">
                        <span class="direct-badge">✦ Direct Answer</span>
                        <span class="direct-meta">Relevance: {direct['relevance_score']:.2f} · {direct['time_taken']:.3f}s</span>
                    </div>
                    <div class="direct-answer">{direct['answer']}</div>
                    <div class="direct-sources">Sources: {sources}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="direct-card direct-offtopic">
                    <div class="direct-header">
                        <span class="direct-badge">✦ Direct Answer</span>
                    </div>
                    <div class="direct-answer" style="color:#A1A1AA;">{direct['answer']}</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown('<div class="section-label">Pipeline Comparison</div>', unsafe_allow_html=True)

            # ── Helper: render a pipeline card ────────────────────────────
            def render_card(r, icon_cls, icon_letter, name, label_cls, label_icon):
                st.markdown(f"""
                <div class="pipeline-card">
                    <div class="card-header">
                        <div class="card-icon {icon_cls}">{icon_letter}</div>
                        <div><div class="card-title">{name}</div><div class="card-chunks">{r['total_chunks_in_index']} chunks in index</div></div>
                    </div>
                    <div class="answer-box">
                        <div class="answer-label {label_cls}">{label_icon} {r['retrieval_method']} Retrieval</div>
                        <div class="answer-text">{r['answer']}</div>
                        <div class="answer-meta">
                            <span><strong>Chunks</strong> {r['num_chunks']}</span>
                            <span><strong>Tokens</strong> {r['total_tokens']}</span>
                            <span><strong>Index</strong> {r['total_chunks_in_index']}</span>
                            <span><strong>Retrieve</strong> {r['retrieval_time']:.3f}s</span>
                            <span><strong>Generate</strong> {r['generation_time']:.3f}s</span>
                            <span><strong>Total</strong> {r['total_time']:.3f}s</span>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # ── Row 1: Dense Retrieval (3 columns) ──────────────────────
            st.markdown("<div class='row-label'>⚡ Dense Retrieval (FAISS + TF-IDF)</div>", unsafe_allow_html=True)
            cols_d = st.columns(3)
            col_styles = [("Fixed Size", "fx", "FX"), ("Recursive", "rc", "RC"), ("Paragraph", "pg", "PG")]

            for idx, (name, icon_cls, icon_letter) in enumerate(col_styles):
                with cols_d[idx]:
                    r = pipeline_data[name]["dense"]
                    render_card(r, icon_cls, icon_letter, name, "dense", "⚡")
                    with st.expander(f"Chunks · {len(r['retrieved_chunks'])}", expanded=False):
                        for i, (ch, sc, ci) in enumerate(zip(r["retrieved_chunks"], r["scores"], r["chunk_ids"])):
                            chunk_text = ch[:500].replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
                            st.markdown(
                                f"<div style='margin-bottom:0.6rem;'>"
                                f"<span style='color:#6D28D9;font-size:0.72rem;font-weight:600;'>CHUNK {ci}</span>"
                                f"<span style='color:#27272A;margin:0 0.4rem;'>│</span>"
                                f"<span style='color:#3F3F46;font-size:0.72rem;'>{sc:.4f}</span>"
                                f"<div style='background:#080808;border:1px solid #1A1A1A;border-radius:8px;padding:0.6rem 0.8rem;margin-top:0.3rem;font-size:0.8rem;color:#A1A1AA;line-height:1.65;width:100%;overflow-x:auto;white-space:pre-wrap;word-break:break-word;'>{chunk_text}</div>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                            if i < len(r["retrieved_chunks"]) - 1:
                                st.markdown("<div class='chunk-divider'></div>", unsafe_allow_html=True)

            # ── Row 2: BM25 Retrieval (3 columns) ──────────────────────
            st.markdown("<div class='row-label' style='margin-top:1rem;'>🔍 BM25 Sparse Retrieval</div>", unsafe_allow_html=True)
            cols_b = st.columns(3)

            for idx, (name, icon_cls, icon_letter) in enumerate(col_styles):
                with cols_b[idx]:
                    r = pipeline_data[name]["bm25"]
                    render_card(r, icon_cls, icon_letter, name, "bm25", "🔍")
                    with st.expander(f"Chunks · {len(r['retrieved_chunks'])}", expanded=False):
                        for i, (ch, sc, ci) in enumerate(zip(r["retrieved_chunks"], r["scores"], r["chunk_ids"])):
                            chunk_text = ch[:500].replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
                            st.markdown(
                                f"<div style='margin-bottom:0.6rem;'>"
                                f"<span style='color:#6D28D9;font-size:0.72rem;font-weight:600;'>CHUNK {ci}</span>"
                                f"<span style='color:#27272A;margin:0 0.4rem;'>│</span>"
                                f"<span style='color:#3F3F46;font-size:0.72rem;'>{sc:.4f}</span>"
                                f"<div style='background:#080808;border:1px solid #1A1A1A;border-radius:8px;padding:0.6rem 0.8rem;margin-top:0.3rem;font-size:0.8rem;color:#A1A1AA;line-height:1.65;width:100%;overflow-x:auto;white-space:pre-wrap;word-break:break-word;'>{chunk_text}</div>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                            if i < len(r["retrieved_chunks"]) - 1:
                                st.markdown("<div class='chunk-divider'></div>", unsafe_allow_html=True)

        elif not query.strip() and not should_run:
            st.markdown("""
            <div class="empty">
                <div class="empty-icon">✦</div>
                <div class="empty-title">Compare 6 RAG Pipelines</div>
                <div class="empty-sub">Ask a question to see how different chunking and retrieval strategies answer it.</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        <div class="footer-text">Python · LangChain · FAISS · BM25 · TF-IDF · Streamlit</div>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
