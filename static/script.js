/* ── Sparkle particles ── */
const canvas = document.getElementById('sparkles');
const ctx = canvas.getContext('2d');
let particles = [];
function resizeCanvas() {
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;
}
window.addEventListener('resize', resizeCanvas);
resizeCanvas();

class Particle {
  constructor() {
    this.reset();
  }
  reset() {
    this.x = Math.random() * canvas.width;
    this.y = Math.random() * canvas.height;
    this.size = Math.random() * 2 + 0.5;
    this.speedX = (Math.random() - 0.5) * 0.3;
    this.speedY = -Math.random() * 0.4 - 0.1;
    this.opacity = Math.random() * 0.5 + 0.1;
    this.life = 0;
    this.maxLife = Math.random() * 200 + 100;
  }
  update() {
    this.x += this.speedX;
    this.y += this.speedY;
    this.life++;
    if (this.life > this.maxLife || this.y < -10) this.reset();
  }
  draw() {
    const progress = this.life / this.maxLife;
    const alpha = this.opacity * (1 - progress);
    ctx.beginPath();
    ctx.arc(this.x, this.y, this.size, 0, Math.PI * 2);
    ctx.fillStyle = `rgba(167, 139, 250, ${alpha})`;
    ctx.fill();
  }
}
for (let i = 0; i < 40; i++) particles.push(new Particle());
function animateSparkles() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  particles.forEach(p => { p.update(); p.draw(); });
  requestAnimationFrame(animateSparkles);
}
animateSparkles();

/* ── Sidebar toggle ── */
const sidebar = document.getElementById('sidebar');
const overlay = document.getElementById('overlay');
const openBtn = document.getElementById('sidebarOpen');
const closeBtn = document.getElementById('sidebarClose');

function toggleSidebar() {
  sidebar.classList.toggle('open');
  overlay.classList.toggle('open');
}
openBtn.addEventListener('click', toggleSidebar);
closeBtn.addEventListener('click', toggleSidebar);
overlay.addEventListener('click', toggleSidebar);

/* ── Load stats on startup ── */
async function loadStats() {
  try {
    const res = await fetch('/api/stats');
    const data = await res.json();
    const ds = data.doc_stats;
    document.getElementById('statWords').textContent = ds.total_words.toLocaleString();
    document.getElementById('statParagraphs').textContent = ds.total_paragraphs.toLocaleString();
    document.getElementById('statChars').textContent = ds.total_characters.toLocaleString();

    const ccDiv = document.getElementById('chunkCounts');
    for (const [name, count] of Object.entries(data.chunk_counts)) {
      const row = document.createElement('div');
      row.className = 'chunk-row';
      row.innerHTML = `<span class="chunk-name">${name}</span><span class="chunk-num">${count}</span>`;
      ccDiv.appendChild(row);
    }

    const badge = document.createElement('div');
    badge.className = 'loaded-badge';
    badge.textContent = '\u2713 All indexes loaded';
    ccDiv.appendChild(badge);
  } catch (e) {
    console.error('Stats load failed', e);
  }
}
loadStats();

/* ── Query ── */
const chatContainer = document.getElementById('chatContainer');
const queryInput = document.getElementById('queryInput');
const sendBtn = document.getElementById('sendBtn');

function setQuery(text) {
  queryInput.value = text;
  queryInput.focus();
}

queryInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    runQuery();
  }
});

function appendQueryBubble(text) {
  const div = document.createElement('div');
  div.className = 'query-msg';
  div.innerHTML = `<div class="query-bubble">${escapeHtml(text)}</div>`;
  chatContainer.appendChild(div);
}

function appendLoading() {
  const div = document.createElement('div');
  div.className = 'loading-msg';
  div.id = 'loadingIndicator';
  div.innerHTML = `
    <div class="loading-avatar">AI</div>
    <div class="spinner-dots"><span></span><span></span><span></span></div>
  `;
  chatContainer.appendChild(div);
  chatContainer.scrollTop = chatContainer.scrollHeight;
}

function removeLoading() {
  const el = document.getElementById('loadingIndicator');
  if (el) el.remove();
}

function escapeHtml(text) {
  const d = document.createElement('div');
  d.textContent = text;
  return d.innerHTML;
}

function toggleChunks(id) {
  const el = document.getElementById(id);
  if (el) el.classList.toggle('open');
}

async function runQuery() {
  const query = queryInput.value.trim();
  if (!query) return;

  // Remove welcome card
  const welcome = chatContainer.querySelector('.welcome-card');
  if (welcome) welcome.remove();

  appendQueryBubble(query);
  appendLoading();
  queryInput.value = '';
  sendBtn.disabled = true;

  try {
    const res = await fetch('/api/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query }),
    });
    const data = await res.json();
    removeLoading();

    if (data.error) {
      appendError(data.error);
      return;
    }

    appendDirectAnswer(data.direct);
    appendPipelineGrid(data.pipeline_data);
  } catch (e) {
    removeLoading();
    appendError('Failed to reach server. Please try again.');
  }
  sendBtn.disabled = false;
}

function appendError(msg) {
  const div = document.createElement('div');
  div.style.cssText = 'padding:12px 18px;background:rgba(248,113,113,0.1);border:1px solid rgba(248,113,113,0.3);border-radius:12px;color:#f87171;font-size:14px;max-width:70%;';
  div.textContent = msg;
  chatContainer.appendChild(div);
}

function appendDirectAnswer(direct) {
  const div = document.createElement('div');
  div.className = 'direct-answer';

  const srcTags = (direct.source_pipelines || [])
    .map(s => `<span class="src-tag">${escapeHtml(s)}</span>`).join('');

  div.innerHTML = `
    <div class="direct-header">
      <span class="pipe-tag">Combined Answer</span>
      <div class="direct-meta">
        <span>${direct.time_taken}s</span>
        <span>Score: ${direct.relevance_score}</span>
      </div>
    </div>
    <div class="direct-body">
      <div class="answer">${escapeHtml(direct.answer)}</div>
    </div>
    <div class="direct-sources">Sources: ${srcTags || '<span class="src-tag">none</span>'}</div>
  `;
  chatContainer.appendChild(div);
  chatContainer.scrollTop = chatContainer.scrollHeight;
}

function appendPipelineGrid(pipelineData) {
  const grid = document.createElement('div');
  grid.className = 'pipelines-grid';

  for (const [chunkName, methods] of Object.entries(pipelineData)) {
    for (const [retType, result] of Object.entries(methods)) {
      const card = document.createElement('div');
      card.className = 'pipeline-card';

      const chunksId = 'chunks-' + Math.random().toString(36).slice(2, 9);
      const chunkItems = result.retrieved_chunks
        .map((c, i) => `<div class="chunk-item"><span class="chunk-label">Chunk ${result.chunk_ids[i]} (${c.length} chars)</span>${escapeHtml(c.slice(0, 300))}${c.length > 300 ? '...' : ''}</div>`)
        .join('');

      card.innerHTML = `
        <div class="pipeline-header">
          <span class="pipe-name">${escapeHtml(chunkName)}</span>
          <span class="pipe-method ${retType}">${result.retrieval_method}</span>
        </div>
        <div class="pipeline-body">
          <div class="answer">${escapeHtml(result.answer)}</div>
          <div class="pipeline-meta">
            <span>Retrieval: ${result.retrieval_time}s</span>
            <span>Generation: ${result.generation_time}s</span>
            <span>Chunks: ${result.num_chunks}</span>
            <span>Tokens: ${result.total_tokens}</span>
          </div>
        </div>
        <div class="pipeline-chunks">
          <button class="chunks-toggle" onclick="toggleChunks('${chunksId}')">
            &#9776; Retrieved Chunks
          </button>
          <div class="chunks-list" id="${chunksId}">${chunkItems}</div>
        </div>
      `;
      grid.appendChild(card);
    }
  }
  chatContainer.appendChild(grid);
  chatContainer.scrollTop = chatContainer.scrollHeight;
}
