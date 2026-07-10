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
document.querySelectorAll('.tab').forEach(tab => {
    tab.addEventListener('click', () => {
        document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(tc => tc.style.display = 'none');
        tab.classList.add('active');
        document.getElementById('tab-' + tab.dataset.tab).style.display = 'block';
        if (tab.dataset.tab === 'explore') loadExplore();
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
