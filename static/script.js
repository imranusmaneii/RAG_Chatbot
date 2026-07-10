/* ── Sidebar Toggle ────────────────────────────────────────────────────── */
const sidebar = document.getElementById('sidebar');
const sidebarOverlay = document.getElementById('sidebarOverlay');
const sidebarToggle = document.getElementById('sidebarToggle');

sidebarToggle.addEventListener('click', () => {
    sidebar.classList.toggle('open');
    sidebarOverlay.classList.toggle('open');
});
sidebarOverlay.addEventListener('click', () => {
    sidebar.classList.remove('open');
    sidebarOverlay.classList.remove('open');
});

/* ── Tabs ──────────────────────────────────────────────────────────────── */
let aboutLoaded = false;
document.querySelectorAll('.tab').forEach(tab => {
    tab.addEventListener('click', () => {
        document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(tc => tc.style.display = 'none');
        tab.classList.add('active');
        document.getElementById('tab-' + tab.dataset.tab).style.display = 'block';
        if (tab.dataset.tab === 'explore') loadExplore();
        if (tab.dataset.tab === 'about' && !aboutLoaded) loadAbout();
    });
});

/* ── Load Stats ────────────────────────────────────────────────────────── */
let statsLoaded = false;
async function loadStats() {
    if (statsLoaded) return;
    try {
        const res = await fetch('/api/stats');
        const data = await res.json();
        const ds = data.doc_stats;
        document.getElementById('sbWords').textContent = ds.total_words.toLocaleString();
        document.getElementById('sbChars').textContent = ds.total_characters.toLocaleString();
        document.getElementById('sbSections').textContent = ds.total_paragraphs.toLocaleString();

        const ccDiv = document.getElementById('sbChunks');
        for (const [name, count] of Object.entries(data.chunk_counts)) {
            ccDiv.innerHTML += `<div class="sb-row"><span class="sb-key">${name}</span><span class="sb-val">${count}</span></div>`;
        }
        statsLoaded = true;
    } catch (e) {
        console.error('Stats load failed', e);
    }
}
loadStats();

/* ── Query ─────────────────────────────────────────────────────────────── */
const queryInput = document.getElementById('queryInput');
const askBtn = document.getElementById('askBtn');
const resultsDiv = document.getElementById('results');
const emptyState = document.getElementById('emptyState');

queryInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        runQuery();
    }
});

function setQ(text) {
    queryInput.value = text;
    queryInput.focus();
    // Switch to query tab
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(tc => tc.style.display = 'none');
    document.querySelector('[data-tab="query"]').classList.add('active');
    document.getElementById('tab-query').style.display = 'block';
}

function escapeHtml(text) {
    const d = document.createElement('div');
    d.textContent = text;
    return d.innerHTML;
}

async function runQuery() {
    const query = queryInput.value.trim();
    if (!query) return;

    emptyState.style.display = 'none';
    resultsDiv.innerHTML = '';
    askBtn.disabled = true;

    // Show loading
    resultsDiv.innerHTML = `
    <div class="loading">
        <div class="loading-title">Analyzing RAG Pipelines...</div>
        <div class="loading-step done">✓ Loading knowledge base</div><br>
        <div class="loading-step active">⟳ Testing retrieval strategies</div><br>
        <div class="loading-step pending">○ Comparing vector databases</div><br>
        <div class="loading-step pending">○ Evaluating response quality</div>
    </div>`;

    try {
        const res = await fetch('/api/query', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query }),
        });
        const data = await res.json();
        resultsDiv.innerHTML = '';

        if (data.error) {
            resultsDiv.innerHTML = `<div style="padding:1rem;color:#f87171;">${escapeHtml(data.error)}</div>`;
            askBtn.disabled = false;
            return;
        }

        renderDirectAnswer(data.direct);
        renderPipelineComparison(data.pipeline_data);
    } catch (e) {
        resultsDiv.innerHTML = `<div style="padding:1rem;color:#f87171;">Failed to reach server. Please try again.</div>`;
    }
    askBtn.disabled = false;
}

function renderDirectAnswer(direct) {
    const sources = (direct.source_pipelines || []).join(', ');
    const card = document.createElement('div');
    if (direct.is_relevant) {
        card.className = 'direct-card';
        card.innerHTML = `
        <div class="direct-header">
            <span class="direct-badge">✦ Direct Answer</span>
            <span class="direct-meta">Relevance: ${direct.relevance_score.toFixed(2)} · ${direct.time_taken.toFixed(3)}s</span>
        </div>
        <div class="direct-answer">${escapeHtml(direct.answer)}</div>
        <div class="direct-sources">Sources: ${escapeHtml(sources)}</div>`;
    } else {
        card.className = 'direct-card direct-offtopic';
        card.innerHTML = `
        <div class="direct-header">
            <span class="direct-badge">✦ Direct Answer</span>
        </div>
        <div class="direct-answer" style="color:#A1A1AA;">${escapeHtml(direct.answer)}</div>`;
    }
    resultsDiv.appendChild(card);
}

function renderPipelineComparison(pipelineData) {
    resultsDiv.innerHTML += `<div class="section-label">Pipeline Comparison</div>`;

    // Dense row
    const denseLabel = document.createElement('div');
    denseLabel.className = 'row-label';
    denseLabel.innerHTML = '⚡ Dense Retrieval (FAISS + TF-IDF)';
    resultsDiv.appendChild(denseLabel);

    const denseGrid = document.createElement('div');
    denseGrid.className = 'pipeline-grid';
    const colStyles = [
        { name: 'Fixed Size', cls: 'fx', letter: 'FX' },
        { name: 'Recursive', cls: 'rc', letter: 'RC' },
        { name: 'Paragraph', cls: 'pg', letter: 'PG' },
    ];
    for (const cs of colStyles) {
        denseGrid.appendChild(makePipelineCard(pipelineData[cs.name]['dense'], cs));
    }
    resultsDiv.appendChild(denseGrid);

    // BM25 row
    const bm25Label = document.createElement('div');
    bm25Label.className = 'row-label';
    bm25Label.style.marginTop = '1rem';
    bm25Label.innerHTML = '🔍 BM25 Sparse Retrieval';
    resultsDiv.appendChild(bm25Label);

    const bm25Grid = document.createElement('div');
    bm25Grid.className = 'pipeline-grid';
    for (const cs of colStyles) {
        bm25Grid.appendChild(makePipelineCard(pipelineData[cs.name]['bm25'], cs));
    }
    resultsDiv.appendChild(bm25Grid);
}

function makePipelineCard(r, cs) {
    const card = document.createElement('div');
    card.className = 'pipeline-card';
    const labelCls = r.retrieval_method === 'Dense' ? 'dense' : 'bm25';
    const labelIcon = r.retrieval_method === 'Dense' ? '⚡' : '🔍';

    const chunksId = 'ch_' + Math.random().toString(36).slice(2, 9);

    let chunksHtml = '';
    if (r.retrieved_chunks && r.retrieved_chunks.length > 0) {
        r.retrieved_chunks.forEach((ch, i) => {
            const chunkText = escapeHtml(ch.slice(0, 500));
            if (i > 0) chunksHtml += `<div class="chunk-divider"></div>`;
            chunksHtml += `
            <div class="chunk-item">
                <div class="chunk-item-header">
                    <span class="chunk-ci">CHUNK ${r.chunk_ids[i]}</span>
                    <span class="chunk-sep">│</span>
                    <span class="chunk-sc">${r.scores[i].toFixed(4)}</span>
                </div>
                <div class="chunk-content">${chunkText}${ch.length > 500 ? '...' : ''}</div>
            </div>`;
        });
    }

    card.innerHTML = `
    <div class="card-header">
        <div class="card-icon ${cs.cls}">${cs.letter}</div>
        <div>
            <div class="card-title">${escapeHtml(cs.name)}</div>
            <div class="card-chunks">${r.total_chunks_in_index} chunks in index</div>
        </div>
    </div>
    <div class="answer-box">
        <div class="answer-label ${labelCls}">${labelIcon} ${r.retrieval_method} Retrieval</div>
        <div class="answer-text">${escapeHtml(r.answer)}</div>
        <div class="answer-meta">
            <span><strong>Chunks</strong> ${r.num_chunks}</span>
            <span><strong>Tokens</strong> ${r.total_tokens}</span>
            <span><strong>Index</strong> ${r.total_chunks_in_index}</span>
            <span><strong>Retrieve</strong> ${r.retrieval_time.toFixed(3)}s</span>
            <span><strong>Generate</strong> ${r.generation_time.toFixed(3)}s</span>
            <span><strong>Total</strong> ${r.total_time.toFixed(3)}s</span>
        </div>
    </div>
    <div class="chunk-expander" id="${chunksId}">
        <div class="chunk-expander-header" onclick="document.getElementById('${chunksId}').classList.toggle('open')">
            <span class="hamburger-icon"></span>
            Chunks · ${r.num_chunks}
        </div>
        <div class="chunk-expander-body">${chunksHtml}</div>
    </div>`;
    return card;
}

/* ── Explore Tab ───────────────────────────────────────────────────────── */
let exploreData = null;
let exploreChunks = {};

async function loadExplore() {
    if (exploreData) return;
    try {
        const res = await fetch('/api/stats');
        exploreData = await res.json();

        // Load chunk samples for each method
        for (const method of ['fixed', 'recursive', 'paragraph']) {
            const r = await fetch(`/api/chunks/${method}?index=0`);
            exploreChunks[method] = await r.json();
        }

        renderExploreOverview();
        renderExploreChunks('fixed');
    } catch (e) {
        console.error('Explore load failed', e);
    }
}

function renderExploreOverview() {
    if (!exploreData) return;
    const ds = exploreData.doc_stats;
    const cc = exploreData.chunk_counts;
    document.getElementById('exploreOverview').innerHTML = `
    <div class="explore-card">
        <div class="explore-title">📄 Document</div>
        <div class="explore-row"><span class="explore-key">File</span><span class="explore-val">aiseason-document.txt</span></div>
        <div class="explore-row"><span class="explore-key">Words</span><span class="explore-val highlight">${ds.total_words.toLocaleString()}</span></div>
        <div class="explore-row"><span class="explore-key">Characters</span><span class="explore-val highlight">${ds.total_characters.toLocaleString()}</span></div>
        <div class="explore-row"><span class="explore-key">Paragraphs</span><span class="explore-val">${ds.total_paragraphs.toLocaleString()}</span></div>
    </div>
    <div class="explore-card">
        <div class="explore-title" style="color:#7C3AED;">🔧 Fixed Size</div>
        <div class="explore-row"><span class="explore-key">Chunks</span><span class="explore-val highlight">${cc['Fixed Size']}</span></div>
        <div class="explore-row"><span class="explore-key">Avg Size</span><span class="explore-val">~500 chars</span></div>
        <div class="explore-row"><span class="explore-key">Overlap</span><span class="explore-val">50 chars</span></div>
        <div class="explore-row"><span class="explore-key">Type</span><span class="explore-val">Fixed sliding window</span></div>
    </div>
    <div class="explore-card">
        <div class="explore-title" style="color:#3B82F6;">🔄 Recursive</div>
        <div class="explore-row"><span class="explore-key">Chunks</span><span class="explore-val highlight">${cc['Recursive']}</span></div>
        <div class="explore-row"><span class="explore-key">Max Size</span><span class="explore-val">700 chars</span></div>
        <div class="explore-row"><span class="explore-key">Overlap</span><span class="explore-val">100 chars</span></div>
        <div class="explore-row"><span class="explore-key">Type</span><span class="explore-val">Hierarchy-aware split</span></div>
    </div>
    <div class="explore-card">
        <div class="explore-title" style="color:#10B981;">📄 Paragraph</div>
        <div class="explore-row"><span class="explore-key">Chunks</span><span class="explore-val highlight">${cc['Paragraph']}</span></div>
        <div class="explore-row"><span class="explore-key">Min Size</span><span class="explore-val">100 chars</span></div>
        <div class="explore-row"><span class="explore-key">Split</span><span class="explore-val">Blank lines</span></div>
        <div class="explore-row"><span class="explore-key">Type</span><span class="explore-val">Semantic paragraphs</span></div>
    </div>`;
}

function showExploreTab(method, btn) {
    document.querySelectorAll('.explore-tab').forEach(t => t.classList.remove('active'));
    btn.classList.add('active');
    renderExploreChunks(method);
}

let currentExploreMethod = {};
async function renderExploreChunks(method) {
    const info = exploreChunks[method];
    if (!info) return;
    const area = document.getElementById('exploreChunkArea');
    const total = info.total;
    const descs = {
        fixed: `${total} total chunks · Sliding window (500/50)`,
        recursive: `${total} total chunks · Recursive hierarchy (700/100)`,
        paragraph: `${total} total chunks · Paragraph split (min 100 chars)`,
    };
    currentExploreMethod[method] = currentExploreMethod[method] || 0;

    let options = '';
    for (let i = 0; i < total; i++) {
        options += `<option value="${i}" ${i === currentExploreMethod[method] ? 'selected' : ''}>Chunk ${i}</option>`;
    }

    area.innerHTML = `
    <div class="explore-meta">${descs[method]}</div>
    <select class="explore-select" id="exploreSelect_${method}" onchange="onExploreSelect('${method}', this.value)">${options}</select>
    <div class="explore-chunk-view" id="exploreView_${method}">${escapeHtml(info.chunk)}</div>`;
}

async function onExploreSelect(method, idx) {
    currentExploreMethod[method] = parseInt(idx);
    const area = document.getElementById('exploreView_' + method);
    area.textContent = 'Loading...';
    try {
        const res = await fetch(`/api/chunks/${method}?index=${idx}`);
        const data = await res.json();
        area.textContent = data.chunk;
    } catch (e) {
        area.textContent = 'Error loading chunk.';
    }
}

/* ── About Tab ───────────────────────────────────────────────────────── */
function loadAbout() {
    aboutLoaded = true;
    document.getElementById('tab-about').innerHTML = `
    <div class="about-page">
        <div class="section-label">📖 About This Project</div>
        <p class="about-intro">A comprehensive guide covering AI, LLMs, RAG, and everything you need to know about this project and the AI Season Bootcamp.</p>

        <div class="about-section">
            <h2 class="about-h2">1. What is AI (Artificial Intelligence)?</h2>
            <div class="about-card">
                <p>Artificial Intelligence (AI) is the simulation of human intelligence by computer systems. It includes the ability to learn, reason, perceive, infer, and make decisions — tasks that traditionally require human cognition.</p>
                <div class="about-sub">Key branches of AI:</div>
                <ul class="about-list">
                    <li><strong>Machine Learning (ML):</strong> Systems that learn patterns from data without being explicitly programmed.</li>
                    <li><strong>Deep Learning:</strong> A subset of ML using neural networks with many layers (e.g., GPT, BERT).</li>
                    <li><strong>Natural Language Processing (NLP):</strong> AI that understands, interprets, and generates human language.</li>
                    <li><strong>Computer Vision:</strong> AI that interprets images and video.</li>
                </ul>
            </div>
        </div>

        <div class="about-section">
            <h2 class="about-h2">2. What are LLMs (Large Language Models)?</h2>
            <div class="about-card">
                <p>A Large Language Model (LLM) is a type of AI model trained on massive amounts of text data to understand and generate human language. Examples include GPT-4, Claude, Llama, and Mistral.</p>
                <div class="about-sub">How LLMs work:</div>
                <ul class="about-list">
                    <li>Trained on billions of words from books, websites, and code.</li>
                    <li>Learn statistical patterns of language (next-token prediction).</li>
                    <li>Can generate text, answer questions, translate, summarize, and write code.</li>
                    <li><strong>Limitation:</strong> They only know what was in their training data — they can't access real-time or private information without help. That's where RAG comes in.</li>
                </ul>
            </div>
        </div>

        <div class="about-section">
            <h2 class="about-h2">3. What is RAG (Retrieval-Augmented Generation)?</h2>
            <div class="about-card">
                <p>RAG is a technique that improves LLM responses by first <strong>retrieving</strong> relevant documents from an external knowledge base, then <strong>augmenting</strong> the LLM's prompt with those documents so it can generate answers grounded in real facts.</p>
                <div class="about-sub">RAG Pipeline (3 steps):</div>
                <ol class="about-list">
                    <li><strong>Chunking:</strong> Split the source document into smaller pieces (chunks) that can be individually retrieved.</li>
                    <li><strong>Retrieval:</strong> When a user asks a question, search the chunks to find the most relevant ones.</li>
                    <li><strong>Generation:</strong> Feed the retrieved chunks + the user's question into an LLM to produce a grounded answer.</li>
                </ol>
                <div class="about-sub">Why RAG matters:</div>
                <ul class="about-list">
                    <li>Answers are based on your actual data, not just the LLM's training data.</li>
                    <li>Reduces hallucinations (made-up facts).</li>
                    <li>Works with private/internal documents that the LLM has never seen.</li>
                    <li>No need to retrain the model — just update the knowledge base.</li>
                </ul>
            </div>
        </div>

        <div class="about-section">
            <h2 class="about-h2">4. What is Chunking?</h2>
            <div class="about-card">
                <p>Chunking is the process of splitting a long document into smaller pieces ("chunks") so each piece can be embedded, indexed, and retrieved independently.</p>
                <div class="about-sub">Three chunking strategies compared in this project:</div>
                <div class="about-method-grid">
                    <div class="about-method">
                        <div class="about-method-title" style="color:#7C3AED;">Fixed Size Chunking</div>
                        <p>Splits text into chunks of a fixed number of characters (e.g., 500) with an overlap (e.g., 50) between consecutive chunks.</p>
                        <div class="about-pros">✓ Simple, predictable chunk sizes<br>✗ May split mid-sentence or mid-paragraph</div>
                    </div>
                    <div class="about-method">
                        <div class="about-method-title" style="color:#3B82F6;">Recursive Chunking</div>
                        <p>Recursively splits using a hierarchy of separators (paragraphs → sentences → words) up to a max size, preserving natural boundaries.</p>
                        <div class="about-pros">✓ Respects document structure<br>✗ Variable chunk sizes</div>
                    </div>
                    <div class="about-method">
                        <div class="about-method-title" style="color:#10B981;">Paragraph Chunking</div>
                        <p>Splits on blank lines (paragraph boundaries), then merges small consecutive paragraphs until a minimum size is reached.</p>
                        <div class="about-pros">✓ Semantically coherent chunks<br>✗ May create very large chunks for long paragraphs</div>
                    </div>
                </div>
            </div>
        </div>

        <div class="about-section">
            <h2 class="about-h2">5. What are Retrieval Techniques?</h2>
            <div class="about-card">
                <p>Retrieval techniques determine how the system finds the most relevant chunks for a given query.</p>
                <div class="about-method-grid">
                    <div class="about-method">
                        <div class="about-method-title" style="color:#60A5FA;">⚡ Dense Retrieval (FAISS + TF-IDF)</div>
                        <p>Converts query and chunks into numerical vectors, then finds chunks closest to the query using cosine similarity. Uses FAISS for fast nearest-neighbor search.</p>
                        <div class="about-pros">✓ Understands semantic meaning<br>✓ Handles synonyms and paraphrases<br>✗ Requires vector embeddings</div>
                    </div>
                    <div class="about-method">
                        <div class="about-method-title" style="color:#34D399;">🔍 Sparse Retrieval (BM25)</div>
                        <p>Ranks chunks by keyword overlap and term-frequency statistics. Classic information retrieval — no embeddings needed.</p>
                        <div class="about-pros">✓ Fast, no model required<br>✓ Exact keyword matching<br>✗ Misses synonyms and paraphrases</div>
                    </div>
                </div>
                <div class="about-sub" style="margin-top:1rem;">This project compares 3 chunking × 2 retrieval = <strong>6 pipelines</strong> side by side.</div>
            </div>
        </div>

        <div class="about-section">
            <h2 class="about-h2">6. About AI Season</h2>
            <div class="about-card">
                <p><strong>AI Season</strong> (aiseason.tech) is a live, online AI Agents bootcamp — Pakistan-focused in pricing, open worldwide.</p>
                <div class="about-key-facts">
                    <div class="about-kv"><span class="about-k">Founder</span><span class="about-v">Abdul Rahman Azam (FAST NUCES alumnus)</span></div>
                    <div class="about-kv"><span class="about-k">Duration</span><span class="about-v">6 weeks, 18 live sessions (3/week)</span></div>
                    <div class="about-kv"><span class="about-k">Price</span><span class="about-v">PKR 2,250 early-bird / PKR 3,000 standard</span></div>
                    <div class="about-kv"><span class="about-k">Cohort 01</span><span class="about-v">1 July – 12 August 2026</span></div>
                    <div class="about-kv"><span class="about-k">Language</span><span class="about-v">English (Urdu accessibility page exists)</span></div>
                    <div class="about-kv"><span class="about-k">Refund</span><span class="about-v">Top 3 students per cohort get full refund</span></div>
                    <div class="about-kv"><span class="about-k">Competitor</span><span class="about-v">PIAIC (Presidential Initiative for AI)</span></div>
                    <div class="about-kv"><span class="about-k">Capstone</span><span class="about-v">Hackathon</span></div>
                </div>
            </div>
        </div>

        <div class="about-section">
            <h2 class="about-h2">7. Curriculum — 5 Pillars</h2>
            <div class="about-card">
                <ol class="about-list">
                    <li><strong>AI Agents Fundamentals</strong> — planning, tool use, memory</li>
                    <li><strong>LangChain & LangGraph</strong> — building and orchestrating agents</li>
                    <li><strong>Retrieval-Augmented Generation (RAG)</strong> — grounding LLMs with external data</li>
                    <li><strong>Agent Evaluation & Observability</strong> — testing, tracing, logging</li>
                    <li><strong>Production Deployment</strong> — shipping agents to real environments</li>
                </ol>
                <div class="about-sub" style="margin-top:0.8rem;">6-Week Schedule (inferred):</div>
                <ul class="about-list">
                    <li><strong>Week 1:</strong> Foundations — agentic AI concepts, first agent, RAG chatbot (this task!)</li>
                    <li><strong>Week 2:</strong> LangChain deep dive — chains, tools, memory</li>
                    <li><strong>Week 3:</strong> LangGraph deep dive — stateful graphs, multi-agent workflows</li>
                    <li><strong>Week 4:</strong> RAG in depth — advanced chunking, hybrid retrieval, re-ranking</li>
                    <li><strong>Week 5:</strong> Agent evaluation & observability — test harnesses, MCP integration</li>
                    <li><strong>Week 6:</strong> Production deployment & hackathon capstone</li>
                </ul>
            </div>
        </div>

        <div class="about-section">
            <h2 class="about-h2">8. Technical Glossary</h2>
            <div class="about-card">
                <div class="about-glossary">
                    <div class="about-kv"><span class="about-k">AI Agent</span><span class="about-v">A system built around an LLM that can plan, use tools, retain memory, and act semi-autonomously toward a goal.</span></div>
                    <div class="about-kv"><span class="about-k">Agentic AI</span><span class="about-v">The umbrella concept for any AI system exhibiting agent-like behavior (planning, tool use, memory, autonomy).</span></div>
                    <div class="about-kv"><span class="about-k">LangChain</span><span class="about-v">Open-source framework providing building blocks (chains, prompts, tools, memory) for LLM applications.</span></div>
                    <div class="about-kv"><span class="about-k">LangGraph</span><span class="about-v">Framework for orchestrating stateful, multi-step agent workflows using graphs with explicit state, branching, and loops.</span></div>
                    <div class="about-kv"><span class="about-k">RAG</span><span class="about-v">Retrieval-Augmented Generation — grounding LLM output by retrieving relevant external documents first.</span></div>
                    <div class="about-kv"><span class="about-k">FAISS</span><span class="about-v">Facebook AI Similarity Search — library for fast vector similarity search used in dense retrieval.</span></div>
                    <div class="about-kv"><span class="about-k">BM25</span><span class="about-v">Best Matching 25 — classic sparse retrieval algorithm ranking documents by keyword relevance.</span></div>
                    <div class="about-kv"><span class="about-k">TF-IDF</span><span class="about-v">Term Frequency–Inverse Document Frequency — numerical statistic reflecting how important a word is to a document in a collection.</span></div>
                    <div class="about-kv"><span class="about-k">MCP</span><span class="about-v">Model Context Protocol — open standard for connecting AI models/agents to external tools and data sources.</span></div>
                    <div class="about-kv"><span class="about-k">Embedding</span><span class="about-v">A numerical vector representation of text that captures its semantic meaning.</span></div>
                    <div class="about-kv"><span class="about-k">Cosine Similarity</span><span class="about-v">Measure of how similar two vectors are, ranging from 0 (unrelated) to 1 (identical meaning).</span></div>
                    <div class="about-kv"><span class="about-k">Hallucination</span><span class="about-v">When an LLM generates plausible-sounding but factually incorrect information.</span></div>
                </div>
            </div>
        </div>

        <div class="about-section">
            <h2 class="about-h2">9. Why This Project Exists</h2>
            <div class="about-card">
                <p>This RAG Chatbot is <strong>Task 3</strong> of AI Season's Week 1, Session 3. It's deliberately assigned early so students build hands-on retrieval intuition before the deeper RAG content in Week 4.</p>
                <p style="margin-top:0.8rem;">The task requires building a chatbot that compares <strong>3 chunking strategies × 2 retrieval methods = 6 pipelines</strong> side by side, using the AI Season knowledge base document as its source. This lets you visibly see how different RAG configurations produce different answers for the same question.</p>
            </div>
        </div>

        <div class="about-section">
            <h2 class="about-h2">10. Key Facts Quick Reference</h2>
            <div class="about-card">
                <div class="about-key-facts">
                    <div class="about-kv"><span class="about-k">Website</span><span class="about-v">aiseason.tech</span></div>
                    <div class="about-kv"><span class="about-k">Founder</span><span class="about-v">Abdul Rahman Azam</span></div>
                    <div class="about-kv"><span class="about-k">University</span><span class="about-v">FAST NUCES (ACM AI Chapter, Karachi)</span></div>
                    <div class="about-kv"><span class="about-k">Mentoring since</span><span class="about-v">April 2021</span></div>
                    <div class="about-kv"><span class="about-k">Format</span><span class="about-v">100% live online, English</span></div>
                    <div class="about-kv"><span class="about-k">Sessions</span><span class="about-v">18 live sessions across 6 weeks</span></div>
                    <div class="about-kv"><span class="about-k">Standard Price</span><span class="about-v">PKR 3,000</span></div>
                    <div class="about-kv"><span class="about-k">Early-Bird Price</span><span class="about-v">PKR 2,250 (25% off)</span></div>
                    <div class="about-kv"><span class="about-k">Same price globally?</span><span class="about-v">Yes — Pakistani and international students pay the same</span></div>
                    <div class="about-kv"><span class="about-k">Refund Policy</span><span class="about-v">Top 3 students per cohort get full refund</span></div>
                    <div class="about-kv"><span class="about-k">Free Trial</span><span class="about-v">Yes — /free-class page</span></div>
                    <div class="about-kv"><span class="about-k">Frameworks</span><span class="about-v">LangChain, LangGraph, MCP</span></div>
                    <div class="about-kv"><span class="about-k">Beginner Friendly?</span><span class="about-v">Yes — explicitly stated</span></div>
                    <div class="about-kv"><span class="about-k">Hackathon</span><span class="about-v">Yes — flagship capstone event</span></div>
                    <div class="about-kv"><span class="about-k">Team Size</span><span class="about-v">1 (single-founder-led)</span></div>
                </div>
            </div>
        </div>
    </div>`;
}
