"""Self-contained zero-CDN interactive HTML debugger for ragxray."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .models import ComparisonMatrix, EvalReport

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ragxray — Retrieval Debugger &amp; Visualizer</title>
<style>
  :root {
    --bg: #0c0f14;
    --surface: #131822;
    --surface-2: #1a2130;
    --border: #263044;
    --text: #eef2f8;
    --muted: #93a1b8;
    --accent: #38bdf8;
    --accent-2: #a78bfa;
    --hit: #22c55e;
    --hit-bg: rgba(34, 197, 94, 0.14);
    --warn: #f59e0b;
    --warn-bg: rgba(245, 158, 11, 0.15);
    --miss: #ef4444;
    --miss-bg: rgba(239, 68, 68, 0.15);
    --split: #f97316;
    --split-bg: rgba(249, 115, 22, 0.15);
    --vocab: #c084fc;
    --vocab-bg: rgba(192, 132, 252, 0.15);
    --buried: #38bdf8;
    --buried-bg: rgba(56, 189, 248, 0.15);
    --mark-full: rgba(34, 197, 94, 0.30);
    --mark-part: rgba(245, 158, 11, 0.28);
    --shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
    --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  html[data-theme="light"] {
    --bg: #f4f6fa;
    --surface: #ffffff;
    --surface-2: #eef2f7;
    --border: #d5dce6;
    --text: #111827;
    --muted: #526074;
    --accent: #0284c7;
    --accent-2: #6d28d9;
    --hit: #15803d;
    --hit-bg: rgba(22, 163, 74, 0.12);
    --warn: #b45309;
    --warn-bg: rgba(217, 119, 6, 0.12);
    --miss: #b91c1c;
    --miss-bg: rgba(220, 38, 38, 0.10);
    --split: #c2410c;
    --split-bg: rgba(234, 88, 12, 0.12);
    --vocab: #7e22ce;
    --vocab-bg: rgba(147, 51, 234, 0.10);
    --buried: #0369a1;
    --buried-bg: rgba(2, 132, 199, 0.10);
    --mark-full: rgba(34, 197, 94, 0.28);
    --mark-part: rgba(245, 158, 11, 0.28);
    --shadow: 0 6px 20px rgba(15, 23, 42, 0.08);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.5;
  }
  .container {
    max-width: 1320px;
    margin: 0 auto;
    padding: 24px 20px 64px;
  }
  header.topbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 22px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .logo {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    color: #fff;
    font-family: var(--mono);
    font-weight: 800;
    display: grid;
    place-items: center;
    font-size: 16px;
    letter-spacing: -0.05em;
  }
  .brand h1 {
    margin: 0;
    font-size: 22px;
    letter-spacing: -0.02em;
  }
  .brand .sub {
    color: var(--muted);
    font-size: 13px;
  }
  .top-actions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  button, select, input[type="search"] {
    font-family: var(--sans);
    font-size: 13px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    padding: 8px 12px;
  }
  button {
    cursor: pointer;
    font-weight: 600;
    transition: border-color 0.15s ease, transform 0.1s ease, background 0.15s ease;
  }
  button:hover { border-color: var(--accent); }
  button.active {
    background: var(--accent);
    color: #04131c;
    border-color: var(--accent);
  }
  html[data-theme="light"] button.active { color: #ffffff; }
  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: var(--shadow);
    margin-bottom: 18px;
  }
  .panel-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    margin-bottom: 14px;
  }
  .panel-header h2 {
    margin: 0;
    font-size: 15px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }
  .kpi {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
  }
  .kpi .label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--muted);
    font-weight: 700;
  }
  .kpi .val {
    font-family: var(--mono);
    font-size: 26px;
    font-weight: 800;
    margin-top: 4px;
  }
  .kpi .hint {
    font-size: 12px;
    color: var(--muted);
    margin-top: 2px;
  }
  .charts-grid {
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 18px;
  }
  @media (max-width: 980px) {
    .charts-grid { grid-template-columns: 1fr; }
  }
  .svg-wrap {
    width: 100%;
    overflow-x: auto;
  }
  svg.chart text {
    fill: var(--text);
    font-family: var(--sans);
  }
  svg.chart .axis-label {
    fill: var(--muted);
    font-size: 11px;
  }
  svg.chart .hm-cell {
    cursor: pointer;
    transition: opacity 0.15s ease;
  }
  svg.chart .hm-cell:hover { opacity: 0.85; stroke: var(--accent); stroke-width: 2; }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    margin-bottom: 14px;
  }
  .btn-group {
    display: inline-flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text);
    cursor: pointer;
  }
  .chip.active {
    border-color: var(--accent);
    box-shadow: 0 0 0 1px var(--accent) inset;
  }
  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 700;
    font-family: var(--mono);
    text-transform: uppercase;
    letter-spacing: 0.03em;
    white-space: nowrap;
  }
  .badge-hit { color: var(--hit); background: var(--hit-bg); }
  .badge-missing_doc { color: var(--miss); background: var(--miss-bg); }
  .badge-chunk_boundary_split { color: var(--split); background: var(--split-bg); }
  .badge-rank_buried { color: var(--buried); background: var(--buried-bg); }
  .badge-vocab_mismatch { color: var(--vocab); background: var(--vocab-bg); }
  .badge-wrong_top_hit { color: var(--warn); background: var(--warn-bg); }
  .badge-neutral { color: var(--muted); background: var(--surface-2); }
  .q-list {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  details.q-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }
  details.q-card[open] {
    border-color: var(--accent);
  }
  details.q-card > summary {
    list-style: none;
    cursor: pointer;
    padding: 14px 16px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
  }
  details.q-card > summary::-webkit-details-marker { display: none; }
  .q-title {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    min-width: 0;
    flex: 1 1 420px;
  }
  .q-id {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
    font-weight: 700;
  }
  .q-text {
    font-weight: 600;
    font-size: 14px;
  }
  .q-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
  }
  .q-body {
    border-top: 1px solid var(--border);
    padding: 16px;
    background: var(--surface-2);
  }
  .diag-box {
    border-left: 3px solid var(--accent);
    background: var(--surface);
    padding: 10px 14px;
    border-radius: 0 8px 8px 0;
    margin-bottom: 14px;
    font-size: 13px;
  }
  .diag-box.miss { border-left-color: var(--miss); }
  .diag-box.hit { border-left-color: var(--hit); }
  .doc-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 8px;
  }
  .chunk-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    margin-top: 10px;
  }
  .chunk-card.rel {
    border-color: var(--hit);
  }
  .chunk-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
    font-size: 12px;
  }
  .chunk-loc {
    font-family: var(--mono);
    color: var(--accent);
    font-weight: 700;
  }
  .score-bars {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 8px;
    margin-bottom: 10px;
  }
  .sbar {
    font-family: var(--mono);
    font-size: 11px;
  }
  .sbar-top {
    display: flex;
    justify-content: space-between;
    color: var(--muted);
    margin-bottom: 3px;
  }
  .sbar-track {
    height: 7px;
    border-radius: 999px;
    background: var(--surface-2);
    overflow: hidden;
  }
  .sbar-fill {
    height: 100%;
    border-radius: 999px;
  }
  pre.chunk-text {
    margin: 0;
    padding: 10px 12px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    font-family: var(--mono);
    font-size: 12px;
    line-height: 1.55;
    white-space: pre-wrap;
    word-break: break-word;
    max-height: 260px;
    overflow-y: auto;
  }
  mark.span-full {
    background: var(--mark-full);
    color: inherit;
    border-bottom: 2px solid var(--hit);
    border-radius: 3px;
    padding: 0 2px;
  }
  mark.span-part {
    background: var(--mark-part);
    color: inherit;
    border-bottom: 2px dashed var(--warn);
    border-radius: 3px;
    padding: 0 2px;
  }
  .empty {
    padding: 28px;
    text-align: center;
    color: var(--muted);
    border: 1px dashed var(--border);
    border-radius: 12px;
  }
  footer {
    margin-top: 28px;
    font-size: 12px;
    color: var(--muted);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px;
  }
</style>
</head>
<body>
<div class="container">
  <header class="topbar">
    <div class="brand">
      <div class="logo">RX</div>
      <div>
        <h1>ragxray <span style="font-weight:400;color:var(--muted);font-size:15px;">Retrieval Debugger</span></h1>
        <div class="sub" id="subtitle"></div>
      </div>
    </div>
    <div class="top-actions">
      <label style="font-size:12px;color:var(--muted);" for="runSelect">Config:</label>
      <select id="runSelect" aria-label="Select configuration"></select>
      <label style="font-size:12px;color:var(--muted);" for="metricSelect">Heatmap:</label>
      <select id="metricSelect" aria-label="Select heatmap metric">
        <option value="ndcg">NDCG@K</option>
        <option value="mrr">MRR</option>
        <option value="recall">Recall@K</option>
        <option value="precision">Precision@K</option>
        <option value="hit_rate">Hit Rate@K</option>
      </select>
      <button id="copySummaryBtn" type="button">Copy MD Summary</button>
      <button id="themeToggle" type="button">Light Mode</button>
    </div>
  </header>

  <section class="kpi-grid" id="kpiGrid"></section>

  <section class="charts-grid">
    <div class="panel">
      <div class="panel-header">
        <h2>Chunker &times; Retriever Comparison Matrix</h2>
        <span style="font-size:12px;color:var(--muted);">Click any cell to inspect that configuration</span>
      </div>
      <div class="svg-wrap" id="heatmapWrap"></div>
    </div>
    <div class="panel">
      <div class="panel-header">
        <h2>Metric Comparison Across Top Runs</h2>
        <span style="font-size:12px;color:var(--muted);" id="barMeta"></span>
      </div>
      <div class="svg-wrap" id="barChartWrap"></div>
    </div>
  </section>

  <section class="panel">
    <div class="panel-header">
      <h2>Per-Question Retrieval Inspector</h2>
      <span style="font-size:12px;color:var(--muted);" id="shownCount"></span>
    </div>
    <div class="toolbar">
      <div class="btn-group" id="statusFilters">
        <button type="button" data-status="all" class="active">All</button>
        <button type="button" data-status="hit">Hits</button>
        <button type="button" data-status="miss">Misses</button>
      </div>
      <input id="searchBox" type="search" placeholder="Search question, doc ID, or chunk text..." style="flex:1 1 240px;max-width:380px;" />
      <button id="expandAllBtn" type="button">Expand All</button>
      <button id="collapseAllBtn" type="button">Collapse All</button>
    </div>
    <div class="btn-group" id="causeChips" style="margin-bottom:14px;"></div>
    <div class="q-list" id="questionList"></div>
  </section>

  <footer>
    <span>Generated by <strong>ragxray</strong> &mdash; zero-CDN self-contained retrieval debugger</span>
    <span id="genMeta"></span>
  </footer>
</div>

<script>
const REPORT = __RAGXRAY_DATA__;

const CAUSE_LABELS = {
  hit: "Hit",
  missing_doc: "Missing Doc",
  chunk_boundary_split: "Boundary Split",
  rank_buried: "Rank Buried",
  vocab_mismatch: "Vocab Mismatch",
  wrong_top_hit: "Wrong Top Hit"
};

const METRIC_LABELS = {
  ndcg: "NDCG@K",
  mrr: "MRR",
  recall: "Recall@K",
  precision: "Precision@K",
  hit_rate: "Hit Rate@K"
};

let state = {
  runIndex: 0,
  metric: "ndcg",
  statusFilter: "all",
  causeFilter: "all",
  search: ""
};

function initRunIndex() {
  const idx = REPORT.runs.findIndex(r => r.config.short_key === REPORT.best_config_key);
  state.runIndex = idx >= 0 ? idx : 0;
}

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmt(val) {
  return Number(val || 0).toFixed(3);
}

function pct(val) {
  return (Number(val || 0) * 100).toFixed(1) + "%";
}

function heatColor(v) {
  const clamped = Math.max(0, Math.min(1, Number(v || 0)));
  const r = Math.round(225 - clamped * 185);
  const g = Math.round(62 + clamped * 140);
  const b = Math.round(75 + clamped * 35);
  return `rgb(${r}, ${g}, ${b})`;
}

function highlightSpans(text, matchedSpans, partialSpans) {
  let out = esc(text);
  const applyHighlight = (spans, cls) => {
    const sorted = [...new Set(spans || [])].filter(s => s && s.trim().length > 2)
      .sort((a, b) => b.length - a.length);
    for (const span of sorted) {
      const escapedSpan = esc(span.trim()).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const pattern = escapedSpan.replace(/\s+/g, "\\s+");
      try {
        const re = new RegExp(`(${pattern})`, "gi");
        out = out.replace(re, (m) => `<mark class="${cls}">${m}</mark>`);
      } catch (_err) {
        // Skip invalid regex fallback safely
      }
    }
  };
  applyHighlight(matchedSpans, "span-full");
  if ((!matchedSpans || matchedSpans.length === 0) && partialSpans && partialSpans.length > 0) {
    // Highlight individual informative terms from partial spans when full span split across chunks
    const tokens = new Set();
    for (const sp of partialSpans) {
      for (const w of String(sp).split(/[^A-Za-z0-9_-]+/)) {
        if (w.length >= 4) tokens.add(w);
      }
    }
    const sortedToks = [...tokens].sort((a, b) => b.length - a.length).slice(0, 12);
    for (const tok of sortedToks) {
      const safeTok = esc(tok).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      try {
        const re = new RegExp(`\\b(${safeTok})\\b`, "gi");
        out = out.replace(re, `<mark class="span-part">$1</mark>`);
      } catch (_err) {}
    }
  }
  return out;
}

function currentRun() {
  return REPORT.runs[state.runIndex] || REPORT.runs[0];
}

function populateSelect() {
  const sel = document.getElementById("runSelect");
  sel.innerHTML = "";
  REPORT.runs.forEach((run, i) => {
    const opt = document.createElement("option");
    opt.value = String(i);
    const star = run.config.short_key === REPORT.best_config_key ? "★ " : "";
    opt.textContent = `${star}${run.config.label} (NDCG ${fmt(run.metrics.ndcg)})`;
    sel.appendChild(opt);
  });
  sel.value = String(state.runIndex);
}

function renderKPIs() {
  const run = currentRun();
  const k = REPORT.top_k;
  const hitCount = run.cause_counts.hit || 0;
  const missCount = run.question_count - hitCount;
  const cards = [
    { label: `NDCG@${k}`, val: fmt(run.metrics.ndcg), hint: "Ranking quality (ideal = 1.000)" },
    { label: "MRR", val: fmt(run.metrics.mrr), hint: "Mean Reciprocal Rank" },
    { label: `Recall@${k}`, val: pct(run.metrics.recall), hint: "Expected docs surfaced" },
    { label: `Precision@${k}`, val: pct(run.metrics.precision), hint: "Relevant fraction in top-K" },
    { label: `Hit Rate@${k}`, val: pct(run.metrics.hit_rate), hint: `${hitCount} clean hits / ${missCount} flagged` },
    { label: "Chunks", val: String(run.chunk_count), hint: `${run.corpus_size} docs · avg ${run.avg_chunk_chars} chars` }
  ];
  document.getElementById("kpiGrid").innerHTML = cards.map(c => `
    <div class="kpi">
      <div class="label">${esc(c.label)}</div>
      <div class="val">${esc(c.val)}</div>
      <div class="hint">${esc(c.hint)}</div>
    </div>
  `).join("");
}

function renderHeatmap() {
  const wrap = document.getElementById("heatmapWrap");
  const rows = [];
  const rowKeys = new Set();
  const cols = [];
  const colKeys = new Set();

  REPORT.runs.forEach((run) => {
    const rk = `${run.config.chunker} (sz=${run.config.chunk_size})`;
    const ck = run.config.retriever.toUpperCase();
    if (!rowKeys.has(rk)) { rowKeys.add(rk); rows.push(rk); }
    if (!colKeys.has(ck)) { colKeys.add(ck); cols.push(ck); }
  });

  const cellW = 112;
  const cellH = 38;
  const leftPad = 175;
  const topPad = 36;
  const rightPad = 20;
  const bottomPad = 20;
  const width = leftPad + cols.length * cellW + rightPad;
  const height = topPad + rows.length * cellH + bottomPad;

  const metric = state.metric;
  let svg = `<svg class="chart" viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;">`;
  cols.forEach((col, ci) => {
    const x = leftPad + ci * cellW + cellW / 2;
    svg += `<text x="${x}" y="22" text-anchor="middle" font-size="12" font-weight="700">${esc(col)}</text>`;
  });

  rows.forEach((rowLabel, ri) => {
    const y = topPad + ri * cellH;
    svg += `<text x="${leftPad - 12}" y="${y + cellH / 2 + 4}" text-anchor="end" class="axis-label" font-weight="600">${esc(rowLabel)}</text>`;
    cols.forEach((colLabel, ci) => {
      const idx = REPORT.runs.findIndex(
        r => `${r.config.chunker} (sz=${r.config.chunk_size})` === rowLabel && r.config.retriever.toUpperCase() === colLabel
      );
      if (idx < 0) return;
      const run = REPORT.runs[idx];
      const val = run.metrics[metric] || 0;
      const x = leftPad + ci * cellW;
      const selected = idx === state.runIndex;
      const stroke = selected ? "var(--accent)" : "var(--bg)";
      const sw = selected ? 3 : 2;
      svg += `
        <g class="hm-cell" data-run-idx="${idx}">
          <rect x="${x + 2}" y="${y + 2}" width="${cellW - 4}" height="${cellH - 4}" rx="7"
                fill="${heatColor(val)}" stroke="${stroke}" stroke-width="${sw}" />
          <text x="${x + cellW / 2}" y="${y + cellH / 2 + 5}" text-anchor="middle"
                font-family="var(--mono)" font-size="12" font-weight="800" fill="#0b1220">${fmt(val)}</text>
        </g>`;
    });
  });
  svg += `</svg>`;
  wrap.innerHTML = svg;

  wrap.querySelectorAll(".hm-cell").forEach(el => {
    el.addEventListener("click", () => {
      state.runIndex = Number(el.getAttribute("data-run-idx"));
      document.getElementById("runSelect").value = String(state.runIndex);
      renderAll();
    });
  });
}

function renderBarChart() {
  const wrap = document.getElementById("barChartWrap");
  const sorted = [...REPORT.runs]
    .map((r, i) => ({ run: r, idx: i }))
    .sort((a, b) => (b.run.metrics.ndcg || 0) - (a.run.metrics.ndcg || 0))
    .slice(0, 6);

  document.getElementById("barMeta").textContent = `Top ${sorted.length} configs by NDCG@${REPORT.top_k}`;

  const metrics = [
    { key: "ndcg", label: "NDCG", color: "#38bdf8" },
    { key: "mrr", label: "MRR", color: "#a78bfa" },
    { key: "recall", label: "Recall", color: "#22c55e" }
  ];

  const width = 490;
  const rowH = 44;
  const topPad = 30;
  const leftPad = 160;
  const rightPad = 56;
  const plotW = width - leftPad - rightPad;
  const height = topPad + sorted.length * rowH + 14;

  let svg = `<svg class="chart" viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;">`;
  metrics.forEach((m, mi) => {
    const lx = leftPad + mi * 84;
    svg += `<rect x="${lx}" y="6" width="10" height="10" rx="2" fill="${m.color}" />`;
    svg += `<text x="${lx + 14}" y="15" font-size="11" class="axis-label">${m.label}</text>`;
  });

  sorted.forEach(({ run, idx }, ri) => {
    const y = topPad + ri * rowH;
    const isSel = idx === state.runIndex;
    const label = `${run.config.chunker}/${run.config.retriever}/${run.config.chunk_size}`;
    svg += `<text x="${leftPad - 8}" y="${y + 20}" text-anchor="end" font-size="11" font-family="var(--mono)" font-weight="${isSel ? 800 : 500}" fill="${isSel ? 'var(--accent)' : 'var(--muted)'}">${esc(label)}</text>`;
    metrics.forEach((m, mi) => {
      const val = Math.max(0, Math.min(1, run.metrics[m.key] || 0));
      const bw = Math.max(2, val * plotW);
      const by = y + 4 + mi * 10;
      svg += `<rect x="${leftPad}" y="${by}" width="${plotW}" height="8" rx="3" fill="var(--surface-2)" />`;
      svg += `<rect x="${leftPad}" y="${by}" width="${bw.toFixed(1)}" height="8" rx="3" fill="${m.color}" />`;
    });
    svg += `<text x="${leftPad + plotW + 6}" y="${y + 20}" font-family="var(--mono)" font-size="11" font-weight="700">${fmt(run.metrics.ndcg)}</text>`;
  });

  svg += `</svg>`;
  wrap.innerHTML = svg;
}

function renderCauseChips() {
  const run = currentRun();
  const causes = ["all", "hit", "missing_doc", "chunk_boundary_split", "rank_buried", "vocab_mismatch", "wrong_top_hit"];
  const wrap = document.getElementById("causeChips");
  wrap.innerHTML = causes.map(c => {
    const count = c === "all" ? run.question_count : (run.cause_counts[c] || 0);
    const active = state.causeFilter === c ? "active" : "";
    const label = c === "all" ? "All Causes" : CAUSE_LABELS[c];
    return `<button type="button" class="chip ${active}" data-cause="${c}">${esc(label)} <span style="opacity:0.75;font-family:var(--mono);">(${count})</span></button>`;
  }).join("");

  wrap.querySelectorAll("button").forEach(btn => {
    btn.addEventListener("click", () => {
      state.causeFilter = btn.getAttribute("data-cause");
      renderCauseChips();
      renderQuestions();
    });
  });
}

function renderQuestions() {
  const run = currentRun();
  const qTerm = state.search.trim().toLowerCase();

  const filtered = run.questions.filter(qe => {
    if (state.statusFilter === "hit" && !qe.hit) return false;
    if (state.statusFilter === "miss" && qe.hit) return false;
    if (state.causeFilter !== "all" && qe.diagnosis !== state.causeFilter) return false;
    if (qTerm) {
      const hay = [
        qe.question.qid,
        qe.question.question,
        qe.question.category,
        qe.diagnosis,
        qe.question.expected_docs.join(" "),
        qe.retrieved.map(r => r.doc_id + " " + r.text).join(" ")
      ].join(" ").toLowerCase();
      if (!hay.includes(qTerm)) return false;
    }
    return true;
  });

  document.getElementById("shownCount").textContent = `Showing ${filtered.length} of ${run.question_count} questions`;

  const list = document.getElementById("questionList");
  if (!filtered.length) {
    list.innerHTML = `<div class="empty">No questions match the current filters.</div>`;
    return;
  }

  list.innerHTML = filtered.map(qe => {
    const q = qe.question;
    const maxBm25 = Math.max(0.001, ...qe.retrieved.map(r => r.bm25_score || 0));
    const maxTfidf = Math.max(0.001, ...qe.retrieved.map(r => r.tfidf_score || 0));
    const maxRrf = Math.max(0.001, ...qe.retrieved.map(r => r.rrf_score || 0));
    const hasDense = qe.retrieved.some(r => (r.dense_score || 0) > 0);
    const maxDense = Math.max(0.001, ...qe.retrieved.map(r => r.dense_score || 0));

    const expectedPills = q.expected_docs.map(doc => {
      const found = qe.matched_doc_ids.includes(doc);
      const cls = found ? "badge-hit" : "badge-missing_doc";
      return `<span class="badge ${cls}">${found ? "FOUND" : "MISS"}: ${esc(doc)}</span>`;
    }).join(" ");

    const chunkHtml = qe.retrieved.map(sc => {
      const bm25Pct = Math.min(100, (sc.bm25_score / maxBm25) * 100).toFixed(1);
      const tfidfPct = Math.min(100, (sc.tfidf_score / maxTfidf) * 100).toFixed(1);
      const rrfPct = Math.min(100, (sc.rrf_score / maxRrf) * 100).toFixed(1);
      const denseBar = hasDense ? `
        <div class="sbar">
          <div class="sbar-top"><span>Dense</span><span>${Number(sc.dense_score || 0).toFixed(4)}</span></div>
          <div class="sbar-track"><div class="sbar-fill" style="width:${Math.min(100, (sc.dense_score / maxDense) * 100).toFixed(1)}%;background:#f59e0b;"></div></div>
        </div>` : "";
      const relBadge = sc.is_relevant_doc
        ? `<span class="badge badge-hit">RELEVANT DOC</span>`
        : `<span class="badge badge-neutral">distractor</span>`;
      const spanBadge = sc.matched_spans.length
        ? `<span class="badge badge-hit">${sc.matched_spans.length} span match</span>`
        : (sc.partial_span_hits.length ? `<span class="badge badge-wrong_top_hit">${sc.partial_span_hits.length} partial span</span>` : "");
      const heading = sc.heading ? `<span style="color:var(--muted);"> · § ${esc(sc.heading)}</span>` : "";

      return `
        <div class="chunk-card ${sc.is_relevant_doc ? "rel" : ""}">
          <div class="chunk-head">
            <div>
              <span class="chunk-loc">#${sc.rank} ${esc(sc.doc_id)}</span>
              <span style="color:var(--muted);font-family:var(--mono);"> [L${sc.start_line}-${sc.end_line}]</span>
              ${heading}
            </div>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">${relBadge}${spanBadge}</div>
          </div>
          <div class="score-bars">
            <div class="sbar">
              <div class="sbar-top"><span>BM25</span><span>${Number(sc.bm25_score || 0).toFixed(3)}</span></div>
              <div class="sbar-track"><div class="sbar-fill" style="width:${bm25Pct}%;background:#38bdf8;"></div></div>
            </div>
            <div class="sbar">
              <div class="sbar-top"><span>TF-IDF</span><span>${Number(sc.tfidf_score || 0).toFixed(3)}</span></div>
              <div class="sbar-track"><div class="sbar-fill" style="width:${tfidfPct}%;background:#a78bfa;"></div></div>
            </div>
            <div class="sbar">
              <div class="sbar-top"><span>RRF</span><span>${Number(sc.rrf_score || 0).toFixed(4)}</span></div>
              <div class="sbar-track"><div class="sbar-fill" style="width:${rrfPct}%;background:#22c55e;"></div></div>
            </div>
            ${denseBar}
          </div>
          <pre class="chunk-text">${highlightSpans(sc.text, sc.matched_spans, sc.partial_span_hits)}</pre>
        </div>`;
    }).join("");

    const rankTxt = qe.first_relevant_rank ? `#${qe.first_relevant_rank}` : (qe.best_rank_overall ? `outside (best #${qe.best_rank_overall})` : "unranked");
    return `
      <details class="q-card">
        <summary>
          <div class="q-title">
            <span class="badge badge-${esc(qe.diagnosis)}">${esc(CAUSE_LABELS[qe.diagnosis] || qe.diagnosis)}</span>
            <span class="q-id">${esc(q.qid)}</span>
            <span class="q-text">${esc(q.question)}</span>
          </div>
          <div class="q-meta">
            <span class="badge badge-neutral">${esc(q.category)}</span>
            <span>rank:${esc(rankTxt)}</span>
            <span>NDCG:${fmt(qe.metrics.ndcg)}</span>
            <span>R:${pct(qe.metrics.recall)}</span>
          </div>
        </summary>
        <div class="q-body">
          <div class="diag-box ${qe.hit ? "hit" : "miss"}">
            <div><strong>Diagnosis:</strong> ${esc(qe.diagnosis_detail)}</div>
            <div style="margin-top:4px;color:var(--muted);"><strong>Action hint:</strong> ${esc(qe.diagnosis_hint)} · Term overlap: <strong>${pct(qe.lexicon_overlap)}</strong></div>
            <div class="doc-pills">${expectedPills}</div>
          </div>
          ${q.expected_spans && q.expected_spans.length ? `<div style="font-size:12px;color:var(--muted);margin-bottom:6px;"><strong>Ground-truth spans:</strong> ${q.expected_spans.map(s => `<code style="background:var(--bg);padding:2px 6px;border-radius:4px;border:1px solid var(--border);margin-right:4px;">${esc(s)}</code>`).join(" ")}</div>` : ""}
          ${chunkHtml || `<div class="empty">No chunks retrieved.</div>`}
        </div>
      </details>`;
  }).join("");
}

function buildMarkdownSummary() {
  const run = currentRun();
  const lines = [
    `## ragxray Summary — ${REPORT.corpus_name}`,
    ``,
    `- **Active Config**: \`${run.config.label}\` (${run.chunk_count} chunks, avg ${run.avg_chunk_chars} chars)`,
    `- **Best Config**: \`${REPORT.best_config_key}\``,
    `- **Metrics @ K=${REPORT.top_k}**: NDCG=${fmt(run.metrics.ndcg)} | MRR=${fmt(run.metrics.mrr)} | Recall=${pct(run.metrics.recall)} | Precision=${pct(run.metrics.precision)} | Hit Rate=${pct(run.metrics.hit_rate)}`,
    ``,
    `| Cause | Count |`,
    `| --- | ---: |`,
    ...Object.entries(run.cause_counts).map(([k, v]) => `| ${CAUSE_LABELS[k] || k} | ${v} |`)
  ];
  return lines.join("\n");
}

function renderAll() {
  renderKPIs();
  renderHeatmap();
  renderBarChart();
  renderCauseChips();
  renderQuestions();
}

initRunIndex();
document.getElementById("subtitle").textContent = `Corpus: ${REPORT.corpus_name} · ${REPORT.runs.length} config(s) · top-K=${REPORT.top_k}`;
document.getElementById("genMeta").textContent = `Generated ${REPORT.generated_at}`;
populateSelect();
renderAll();

document.getElementById("runSelect").addEventListener("change", (e) => {
  state.runIndex = Number(e.target.value);
  renderAll();
});
document.getElementById("metricSelect").addEventListener("change", (e) => {
  state.metric = e.target.value;
  renderHeatmap();
});
document.getElementById("statusFilters").querySelectorAll("button").forEach(btn => {
  btn.addEventListener("click", () => {
    document.getElementById("statusFilters").querySelectorAll("button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.statusFilter = btn.getAttribute("data-status");
    renderQuestions();
  });
});
document.getElementById("searchBox").addEventListener("input", (e) => {
  state.search = e.target.value;
  renderQuestions();
});
document.getElementById("expandAllBtn").addEventListener("click", () => {
  document.querySelectorAll("details.q-card").forEach(d => d.open = true);
});
document.getElementById("collapseAllBtn").addEventListener("click", () => {
  document.querySelectorAll("details.q-card").forEach(d => d.open = false);
});
document.getElementById("themeToggle").addEventListener("click", (e) => {
  const html = document.documentElement;
  const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
  html.setAttribute("data-theme", next);
  e.target.textContent = next === "dark" ? "Light Mode" : "Dark Mode";
});
document.getElementById("copySummaryBtn").addEventListener("click", async (e) => {
  const text = buildMarkdownSummary();
  try {
    await navigator.clipboard.writeText(text);
    const old = e.target.textContent;
    e.target.textContent = "Copied!";
    setTimeout(() => e.target.textContent = old, 1400);
  } catch (_err) {
    prompt("Copy Markdown Summary:", text);
  }
});
</script>
</body>
</html>
"""


def _safe_json_for_script(payload: dict[str, object]) -> str:
    """Serialize JSON safely for inline ``<script>`` tags (prevent ``</script>`` breaks)."""
    dumped = json.dumps(payload, ensure_ascii=False)
    return dumped.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def render_html_report(data: ComparisonMatrix | EvalReport, *, corpus_name: str | None = None) -> str:
    """Render a self-contained zero-CDN interactive HTML debugger string."""
    if isinstance(data, EvalReport):
        payload: dict[str, object] = {
            "corpus_name": corpus_name or "corpus",
            "top_k": data.config.top_k,
            "best_config_key": data.config.short_key,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "runs": [data.to_dict()],
        }
    else:
        payload = data.to_dict()
        if corpus_name:
            payload["corpus_name"] = corpus_name
        payload["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    json_blob = _safe_json_for_script(payload)
    return _HTML_TEMPLATE.replace("__RAGXRAY_DATA__", json_blob)


def write_html_report(
    data: ComparisonMatrix | EvalReport,
    output_path: str | Path,
    *,
    corpus_name: str | None = None,
) -> Path:
    """Write the interactive HTML debugger to ``output_path``."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html = render_html_report(data, corpus_name=corpus_name)
    out.write_text(html, encoding="utf-8")
    return out
