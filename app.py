from flask import Flask, render_template_string, jsonify
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime

app = Flask(__name__)

TICKERS = ['QBTS','QUBT','RGTI','CWAN','ENVX','IBIT','EZBC','EOSE','PLTR','NVDA',
           'LUMN','SNOW','DG','DLTR','UTEN','DIS','FITB','MLGO','AMPX','CABA',
           'IREN','HUMA','MSOX','ONDS','VTGN']

def calc_rsi(closes, period=14):
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    avg_gain = np.mean(gains[-period:])
    avg_loss = np.mean(losses[-period:])
    if avg_loss == 0:
        return 100
    rs = avg_gain / avg_loss
    return round(100 - (100 / (1 + rs)), 1)

def analyze_ticker(ticker):
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="3mo")
        if len(hist) < 20:
            return None
        closes = hist['Close'].values
        volumes = hist['Volume'].values

        price = closes[-1]
        prev = closes[-2]
        change = ((price - prev) / prev) * 100

        vol_today = volumes[-1]
        avg_vol = np.mean(volumes[-20:])
        vol_ratio = vol_today / avg_vol if avg_vol > 0 else 1

        rsi = calc_rsi(closes)

        sma20 = np.mean(closes[-20:])
        above_sma = price > sma20
        sma_gap = ((price - sma20) / sma20) * 100

        mom5 = ((closes[-1] - closes[-6]) / closes[-6]) * 100 if len(closes) >= 6 else 0
        mom20 = ((closes[-1] - closes[-21]) / closes[-21]) * 100 if len(closes) >= 21 else 0

        # Scoring
        score = 0
        if 50 <= rsi <= 70: score += 30
        elif 70 < rsi <= 80: score += 15
        elif 40 <= rsi < 50: score += 10

        if vol_ratio >= 2: score += 25
        elif vol_ratio >= 1.5: score += 18
        elif vol_ratio >= 1.2: score += 10
        elif vol_ratio >= 0.8: score += 5

        if above_sma: score += 20

        if mom5 > 5: score += 25
        elif mom5 > 2: score += 18
        elif mom5 > 0: score += 10
        elif mom5 > -2: score += 3

        if change > 2: score += 10
        elif change > 0.5: score += 5
        elif change < -2: score -= 5

        score = min(100, max(0, round(score)))

        if score >= 70: signal, sig_class = "Strong", "strong"
        elif score >= 50: signal, sig_class = "Moderate", "moderate"
        elif score >= 30: signal, sig_class = "Watch", "watch"
        else: signal, sig_class = "Weak", "weak"

        return {
            "ticker": ticker,
            "price": float(round(price, 2)),
            "change": float(round(change, 2)),
            "mom5": float(round(mom5, 1)),
            "mom20": float(round(mom20, 1)),
            "rsi": float(rsi),
            "vol_ratio": float(round(vol_ratio, 1)),
            "above_sma": bool(above_sma),
            "sma_gap": float(round(sma_gap, 1)),
            "score": int(score),
            "signal": signal,
            "sig_class": sig_class
        }
    except Exception as e:
        return None

HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Momentum Scanner</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'SF Mono', 'Fira Code', monospace; background: #0d0f12; color: #e0e4ec; min-height: 100vh; padding: 2rem; }
  h1 { font-size: 13px; letter-spacing: 0.12em; text-transform: uppercase; color: #5a6478; margin-bottom: 4px; }
  #status { font-size: 12px; color: #3d4558; margin-bottom: 1.5rem; }
  .controls { display: flex; gap: 8px; margin-bottom: 1.25rem; flex-wrap: wrap; align-items: center; }
  .controls label { font-size: 11px; color: #5a6478; text-transform: uppercase; letter-spacing: 0.06em; }
  select, button { font-size: 12px; font-family: inherit; padding: 6px 12px; border-radius: 4px; border: 1px solid #1e2330; background: #141720; color: #c0c8d8; cursor: pointer; }
  button:hover { background: #1e2330; }
  button.active { border-color: #378ADD; color: #85B7EB; }
  #refresh { padding: 6px 16px; border-color: #1D9E75; color: #5DCAA5; }
  #refresh:hover { background: #0a2018; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th { font-size: 10px; color: #3d4558; text-transform: uppercase; letter-spacing: 0.08em; padding: 6px 10px; text-align: right; border-bottom: 1px solid #1a1e28; cursor: pointer; white-space: nowrap; }
  th:first-child { text-align: left; }
  th:hover { color: #8892a4; }
  td { padding: 8px 10px; text-align: right; border-bottom: 1px solid #141720; font-variant-numeric: tabular-nums; white-space: nowrap; }
  td:first-child { text-align: left; font-weight: 600; color: #c8d0e0; }
  tr:hover td { background: #141720; }
  .up { color: #1D9E75; }
  .dn { color: #D85A30; }
  .neutral { color: #5a6478; }
  .score-wrap { display: inline-flex; align-items: center; gap: 8px; }
  .bar-track { width: 52px; height: 3px; background: #1a1e28; border-radius: 2px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 2px; }
  .score-num { font-size: 13px; font-weight: 600; min-width: 28px; }
  .signal { display: inline-block; font-size: 10px; padding: 2px 7px; border-radius: 3px; font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase; }
  .strong { background: #04342C; color: #5DCAA5; }
  .moderate { background: #042C53; color: #85B7EB; }
  .watch { background: #412402; color: #EF9F27; }
  .weak { background: #501313; color: #F09595; }
  .rank { color: #2a3040; font-size: 11px; margin-right: 6px; }
  .loading { text-align: center; padding: 3rem; color: #3d4558; font-size: 13px; }
  .sma-up { color: #1D9E75; }
  .sma-dn { color: #D85A30; }
</style>
</head>
<body>
<h1>Momentum Scanner</h1>
<div id="status">Loading...</div>
<div class="controls">
  <label>Sort:</label>
  <button class="active" onclick="setSort('score',this)">Score</button>
  <button onclick="setSort('change',this)">Day %</button>
  <button onclick="setSort('mom5',this)">5d Mom</button>
  <button onclick="setSort('vol_ratio',this)">Volume</button>
  <button onclick="setSort('rsi',this)">RSI</button>
  <label style="margin-left:12px">Filter:</label>
  <select id="filter" onchange="render()">
    <option value="all">All signals</option>
    <option value="strong">Strong</option>
    <option value="moderate">Moderate</option>
    <option value="watch">Watch</option>
    <option value="weak">Weak</option>
  </select>
  <button id="refresh" onclick="loadData()" style="margin-left:auto">↻ Refresh</button>
  <button id="export-btn" onclick="exportPDF()" style="border-color:#7F77DD;color:#AFA9EC;">⬇ Export Top 3</button>
</div>
<div id="table-wrap"><div class="loading">Fetching live market data...</div></div>

<script>
let data = [];
let sortKey = 'score';

function scoreColor(s) {
  if (s >= 70) return '#1D9E75';
  if (s >= 50) return '#378ADD';
  if (s >= 30) return '#BA7517';
  return '#D85A30';
}

function setSort(key, el) {
  sortKey = key;
  document.querySelectorAll('.controls button:not(#refresh)').forEach(b => b.classList.remove('active'));
  el.classList.add('active');
  render();
}

function render() {
  const filter = document.getElementById('filter').value;
  let d = data.filter(x => filter === 'all' || x.sig_class === filter);
  d.sort((a,b) => b[sortKey] - a[sortKey]);

  if (!d.length) {
    document.getElementById('table-wrap').innerHTML = '<div class="loading">No stocks match this filter.</div>';
    return;
  }

  const rows = d.map((s, i) => `<tr>
    <td><span class="rank">${i+1}</span>${s.ticker}</td>
    <td>$${s.price.toFixed(2)}</td>
    <td class="${s.change >= 0 ? 'up' : 'dn'}">${s.change >= 0 ? '+' : ''}${s.change.toFixed(2)}%</td>
    <td class="${s.mom5 >= 0 ? 'up' : 'dn'}">${s.mom5 >= 0 ? '+' : ''}${s.mom5.toFixed(1)}%</td>
    <td class="${s.mom20 >= 0 ? 'up' : 'dn'}">${s.mom20 >= 0 ? '+' : ''}${s.mom20.toFixed(1)}%</td>
    <td class="${s.rsi >= 50 && s.rsi <= 70 ? 'up' : s.rsi > 70 ? 'dn' : 'neutral'}">${s.rsi}</td>
    <td class="${s.vol_ratio >= 1.5 ? 'up' : s.vol_ratio < 0.8 ? 'dn' : 'neutral'}">${s.vol_ratio}x</td>
    <td class="${s.above_sma ? 'sma-up' : 'sma-dn'}">${s.above_sma ? '+' : ''}${s.sma_gap.toFixed(1)}%</td>
    <td>
      <div class="score-wrap">
        <div class="bar-track"><div class="bar-fill" style="width:${s.score}%;background:${scoreColor(s.score)}"></div></div>
        <span class="score-num" style="color:${scoreColor(s.score)}">${s.score}</span>
      </div>
    </td>
    <td><span class="signal ${s.sig_class}">${s.signal}</span></td>
  </tr>`).join('');

  document.getElementById('table-wrap').innerHTML = `<table>
    <thead><tr>
      <th onclick="setSort('ticker',this)">Ticker</th>
      <th>Price</th>
      <th onclick="setSort('change',this)">Day %</th>
      <th onclick="setSort('mom5',this)">5d Mom</th>
      <th onclick="setSort('mom20',this)">20d Mom</th>
      <th onclick="setSort('rsi',this)">RSI</th>
      <th onclick="setSort('vol_ratio',this)">Vol Ratio</th>
      <th onclick="setSort('sma_gap',this)">vs SMA20</th>
      <th onclick="setSort('score',this)">Score</th>
      <th>Signal</th>
    </tr></thead>
    <tbody>${rows}</tbody>
  </table>`;
}

function signalLabel(s) {
  if (s >= 70) return 'STRONG';
  if (s >= 50) return 'MODERATE';
  if (s >= 30) return 'WATCH';
  return 'WEAK';
}

function momentumSummary(d) {
  const parts = [];
  if (d.mom5 > 3) parts.push(`up ${d.mom5.toFixed(1)}% in 5 days`);
  else if (d.mom5 < -3) parts.push(`down ${Math.abs(d.mom5).toFixed(1)}% in 5 days`);
  if (d.rsi >= 50 && d.rsi <= 70) parts.push(`RSI in momentum sweet spot (${d.rsi})`);
  else if (d.rsi > 70) parts.push(`RSI overbought at ${d.rsi} — watch for pullback`);
  else parts.push(`RSI at ${d.rsi}`);
  if (d.vol_ratio >= 1.5) parts.push(`volume running ${d.vol_ratio}x above average`);
  if (d.above_sma) parts.push(`trading above 20-day SMA`);
  else parts.push(`below 20-day SMA`);
  return parts.join(', ') + '.';
}

function exportPDF() {
  const top3 = [...data].sort((a,b) => b.score - a.score).slice(0, 3);
  if (!top3.length) { alert('No data loaded yet — hit Refresh first.'); return; }

  const now = new Date();
  const dateStr = now.toLocaleDateString('en-US', {weekday:'long', year:'numeric', month:'long', day:'numeric'});
  const timeStr = now.toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});

  const cards = top3.map((d, i) => `
    <div style="border:1px solid #ddd;border-radius:8px;padding:20px 24px;margin-bottom:20px;page-break-inside:avoid;">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:14px;">
        <div>
          <span style="font-size:11px;color:#888;font-weight:600;letter-spacing:0.08em;">RANK #${i+1}</span>
          <div style="font-size:28px;font-weight:700;font-family:monospace;color:#111;margin-top:2px;">${d.ticker}</div>
          <div style="font-size:14px;color:#444;margin-top:2px;">$${d.price.toFixed(2)} &nbsp;
            <span style="color:${d.change >= 0 ? '#1a8a5a' : '#c0392b'};font-weight:600;">
              ${d.change >= 0 ? '+' : ''}${d.change.toFixed(2)}% today
            </span>
          </div>
        </div>
        <div style="text-align:right;">
          <div style="font-size:36px;font-weight:700;color:${d.score >= 70 ? '#1a8a5a' : d.score >= 50 ? '#2471a3' : '#ca6f1e'};">${d.score}</div>
          <div style="font-size:10px;color:#888;letter-spacing:0.06em;">MOMENTUM SCORE</div>
          <div style="margin-top:4px;display:inline-block;font-size:10px;font-weight:700;padding:3px 10px;border-radius:4px;letter-spacing:0.06em;
            background:${d.score >= 70 ? '#d5f5e3' : d.score >= 50 ? '#d6eaf8' : '#fdebd0'};
            color:${d.score >= 70 ? '#1a5c38' : d.score >= 50 ? '#1a4a6e' : '#784212'};">
            ${signalLabel(d.score)}
          </div>
        </div>
      </div>
      <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:14px;">
        <div style="background:#f8f9fa;border-radius:6px;padding:10px;text-align:center;">
          <div style="font-size:10px;color:#888;margin-bottom:4px;">RSI</div>
          <div style="font-size:18px;font-weight:700;color:${d.rsi >= 50 && d.rsi <= 70 ? '#1a8a5a' : d.rsi > 70 ? '#c0392b' : '#888'};">${d.rsi}</div>
        </div>
        <div style="background:#f8f9fa;border-radius:6px;padding:10px;text-align:center;">
          <div style="font-size:10px;color:#888;margin-bottom:4px;">5d Mom</div>
          <div style="font-size:18px;font-weight:700;color:${d.mom5 >= 0 ? '#1a8a5a' : '#c0392b'};">${d.mom5 >= 0 ? '+' : ''}${d.mom5.toFixed(1)}%</div>
        </div>
        <div style="background:#f8f9fa;border-radius:6px;padding:10px;text-align:center;">
          <div style="font-size:10px;color:#888;margin-bottom:4px;">Vol Ratio</div>
          <div style="font-size:18px;font-weight:700;color:${d.vol_ratio >= 1.5 ? '#1a8a5a' : '#888'};">${d.vol_ratio}x</div>
        </div>
        <div style="background:#f8f9fa;border-radius:6px;padding:10px;text-align:center;">
          <div style="font-size:10px;color:#888;margin-bottom:4px;">vs SMA20</div>
          <div style="font-size:18px;font-weight:700;color:${d.above_sma ? '#1a8a5a' : '#c0392b'};">${d.above_sma ? '+' : ''}${d.sma_gap.toFixed(1)}%</div>
        </div>
      </div>
      <div style="font-size:12px;color:#555;line-height:1.6;border-top:1px solid #eee;padding-top:12px;">
        <strong>Signal:</strong> ${momentumSummary(d)}
      </div>
    </div>
  `).join('');

  const html = `<!DOCTYPE html><html><head><meta charset="UTF-8">
  <style>
    body { font-family: -apple-system, sans-serif; max-width: 680px; margin: 0 auto; padding: 32px 24px; color: #111; }
    @media print { body { padding: 0; } }
  </style>
  </head><body>
  <div style="margin-bottom:28px;border-bottom:2px solid #111;padding-bottom:16px;">
    <div style="font-size:11px;color:#888;letter-spacing:0.1em;font-weight:600;">MOMENTUM SCANNER</div>
    <div style="font-size:20px;font-weight:700;margin-top:4px;">Top 3 Picks — ${dateStr}</div>
    <div style="font-size:12px;color:#888;margin-top:4px;">Generated at ${timeStr} · Scored on RSI, volume, 5d momentum, SMA20</div>
  </div>
  ${cards}
  <div style="font-size:10px;color:#bbb;text-align:center;margin-top:24px;">For informational purposes only. Not financial advice.</div>
  </body></html>`;

  const win = window.open('', '_blank');
  win.document.write(html);
  win.document.close();
  setTimeout(() => win.print(), 500);
}

async function loadData() {
  document.getElementById('status').textContent = 'Fetching live data...';
  document.getElementById('refresh').textContent = '↻ Loading...';
  try {
    const r = await fetch('/api/scan');
    const j = await r.json();
    data = j.data;
    const now = new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
    document.getElementById('status').textContent = `Updated ${now} — ${data.length} stocks loaded`;
    document.getElementById('refresh').textContent = '↻ Refresh';
    render();
  } catch(e) {
    document.getElementById('status').textContent = 'Error loading data. Is the server running?';
    document.getElementById('refresh').textContent = '↻ Refresh';
  }
}

loadData();
</script>
</body>
</html>"""

@app.route('/')
def index():
    return render_template_string(HTML)

@app.route('/api/scan')
def scan():
    results = []
    for ticker in TICKERS:
        d = analyze_ticker(ticker)
        if d:
            results.append(d)
    results.sort(key=lambda x: x['score'], reverse=True)
    return jsonify({"data": results, "updated": datetime.now().isoformat()})

if __name__ == '__main__':
    print("\n🚀 Momentum Scanner running!")
    print("👉 Open your browser and go to: http://localhost:5000\n")
    app.run(debug=False, port=5000)
