// wiki-search browser demo.
// Keyword search: my Rust BM25 compiled to WebAssembly.
// Vector search: bge-small embeds the question in the page (transformers.js),
// then Rust/WASM scores all passages exactly.
// Hybrid: reciprocal rank fusion (k = 60), the same method as the full benchmark.

import init, { Engine } from './pkg/wiki_search_wasm.js';

const PREFIX = 'Represent this sentence for searching relevant passages: '; // bge's query instruction
const TOP = 5, POOL = 50, RRF_K = 60, DIM = 384;

const $ = (id) => document.getElementById(id);
let engine, passages, questions, embed = null;
let current = null; // gold passage ids when a real NQ question is shown
const tally = { n: 0, bm25: 0, dense: 0, hybrid: 0 };

async function boot() {
  const t0 = performance.now();
  const [, pText, qJson, vBuf] = await Promise.all([
    init(),
    fetch('data/passages.json').then((r) => r.text()),
    fetch('data/questions.json').then((r) => r.json()),
    fetch('data/vectors.i8').then((r) => r.arrayBuffer()),
  ]);
  passages = JSON.parse(pText);
  questions = qJson;
  const t1 = performance.now();
  engine = new Engine(pText);
  engine.set_vectors(new Uint8Array(vBuf), DIM);
  const built = performance.now() - t1;
  $('stats').textContent =
    `${engine.num_docs().toLocaleString()} passages · ${engine.num_terms().toLocaleString()} terms indexed in ${built.toFixed(0)} ms by Rust/WASM · ready in ${((performance.now() - t0) / 1000).toFixed(1)} s`;
  loadModel();
}

async function loadModel() {
  try {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2');
    const extractor = await pipeline('feature-extraction', 'Xenova/bge-small-en-v1.5', { dtype: 'q8' });
    embed = async (text) => {
      const out = await extractor(PREFIX + text, { pooling: 'cls', normalize: true });
      return Float32Array.from(out.data);
    };
    $('model').hidden = true;
    if ($('q').value.trim()) run($('q').value.trim());
  } catch (e) {
    $('model').textContent = 'The embedding model could not load in this browser, so only keyword search is shown.';
  }
}

const pairs = (flat) => {
  const out = [];
  for (let i = 0; i < flat.length; i += 2) out.push({ doc: flat[i], score: flat[i + 1] });
  return out;
};

function rrf(...lists) {
  const fused = new Map();
  for (const list of lists) list.forEach((h, rank) => fused.set(h.doc, (fused.get(h.doc) || 0) + 1 / (RRF_K + rank + 1)));
  return [...fused].map(([doc, score]) => ({ doc, score })).sort((a, b) => b.score - a.score);
}

const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

function render(listId, hits, terms) {
  const ol = $(listId);
  ol.replaceChildren();
  if (!hits.length) { ol.innerHTML = '<li class="empty">No matches.</li>'; return false; }
  let found = false;
  for (const h of hits.slice(0, TOP)) {
    const p = passages[h.doc];
    const gold = current && current.includes(p.id);
    found ||= gold;
    let text = esc(p.x.length > 260 ? p.x.slice(0, 260) + '…' : p.x);
    if (terms.length) text = text.replace(new RegExp(`\\b(${terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})`, 'gi'), '<mark>$1</mark>');
    const li = document.createElement('li');
    if (gold) li.className = 'gold';
    li.innerHTML = `<p class="t"><a href="https://en.wikipedia.org/wiki/${encodeURIComponent((p.t || '').replace(/ /g, '_'))}" target="_blank" rel="noopener">${esc(p.t || '(untitled)')}</a>${gold ? '<span class="ok">right answer</span>' : ''}</p><p class="x">${text}</p><p class="meta">score ${h.score.toFixed(h.score < 1 ? 3 : 2)}</p>`;
    ol.append(li);
  }
  return found;
}

async function run(query) {
  if (!engine || !query) return;
  const terms = query.toLowerCase().split(/[^a-z0-9]+/).filter((w) => w.length > 3);

  let t = performance.now();
  const kw = pairs(engine.bm25(query, POOL));
  $('ms-bm25').textContent = `${(performance.now() - t).toFixed(1)} ms`;
  const fBm = render('r-bm25', kw, terms);

  let fDense = false, fHyb = false;
  if (embed) {
    t = performance.now();
    const qv = await embed(query);
    const te = performance.now();
    const vec = pairs(engine.dense(qv, POOL));
    const ts = performance.now();
    $('ms-dense').textContent = `${(te - t).toFixed(0)} ms embed + ${(ts - te).toFixed(1)} ms search`;
    fDense = render('r-dense', vec, []);
    t = performance.now();
    const hyb = rrf(kw, vec);
    $('ms-hybrid').textContent = `${(performance.now() - t).toFixed(1)} ms fuse`;
    fHyb = render('r-hybrid', hyb, terms);
  } else {
    $('r-dense').replaceChildren(); $('r-hybrid').replaceChildren();
  }

  if (current && embed) {
    tally.n++; tally.bm25 += fBm; tally.dense += fDense; tally.hybrid += fHyb;
    $('board').hidden = false;
    $('n').textContent = tally.n;
    for (const k of ['bm25', 'dense', 'hybrid']) $(`s-${k}`).textContent = `${tally[k]}/${tally.n}`;
  }
}

// sample chips: these are real benchmark questions, so they get the ✓ check too
document.querySelectorAll('#chips button[data-q]').forEach((btn) => btn.addEventListener('click', () => {
  const q = btn.dataset.q;
  const hit = questions && questions.find((x) => x.q === q);
  $('q').value = q;
  current = hit ? hit.gold : null;
  run(q);
}));

$('form').addEventListener('submit', (e) => { e.preventDefault(); current = null; run($('q').value.trim()); });
$('try').addEventListener('click', () => {
  const q = questions[Math.floor(Math.random() * questions.length)];
  $('q').value = q.q;
  current = q.gold;
  run(q.q);
});

boot();
