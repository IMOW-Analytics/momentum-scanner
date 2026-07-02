from flask import Flask, jsonify
import yfinance as yf
import pandas as pd
import numpy as np
import logging
import time
from datetime import datetime
from zoneinfo import ZoneInfo

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

TICKERS = ['QBTS','QUBT','RGTI','CWAN','ENVX','IBIT','EZBC','EOSE','PLTR','NVDA',
           'LUMN','SNOW','DG','DLTR','UTEN','DIS','FITB','MLGO','AMPX','CABA',
           'IREN','HUMA','MSOX','ONDS','VTGN']

MARKET_TZ = ZoneInfo("America/New_York")
SESSION_SECONDS = 6.5 * 3600  # 9:30 to 16:00 ET

CACHE_TTL = 180  # seconds; protects against Yahoo rate limits on rapid refreshes
_cache = {"payload": None, "ts": 0.0}


def calc_rsi(closes, period=14):
    """Wilder-smoothed RSI, matching what brokerages and TradingView display."""
    deltas = np.diff(closes)
    if len(deltas) < period:
        return None
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])
    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_gain == 0 and avg_loss == 0:
        return 50.0
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return round(100 - (100 / (1 + rs)), 1)


def session_fraction(last_bar_ts):
    """Fraction of the regular session elapsed, if the last bar is today's live
    bar during market hours. Returns 1.0 for completed bars."""
    now = datetime.now(MARKET_TZ)
    bar_date = last_bar_ts.date()
    if bar_date != now.date():
        return 1.0
    session_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
    session_close = now.replace(hour=16, minute=0, second=0, microsecond=0)
    if now <= session_open or now >= session_close:
        return 1.0
    frac = (now - session_open).total_seconds() / SESSION_SECONDS
    # Clamp so the first minutes of the session don't produce absurd multipliers
    return max(frac, 0.1)


def analyze_ticker(ticker, hist):
    try:
        if len(hist) < 22:
            logging.warning("%s: only %d bars of history, skipping", ticker, len(hist))
            return None
        closes = hist['Close'].values
        volumes = np.nan_to_num(hist['Volume'].values)

        price = closes[-1]
        prev = closes[-2]
        change = ((price - prev) / prev) * 100

        # Pro-rate today's partial volume when running intraday, and keep the
        # partial bar out of the 20-day average so the ratio compares like-for-like
        frac = session_fraction(hist.index[-1])
        partial_day = frac < 1.0
        vol_today = volumes[-1] / frac
        vol_base = volumes[:-1] if partial_day else volumes
        avg_vol = np.mean(vol_base[-20:])
        vol_ratio = vol_today / avg_vol if avg_vol > 0 else 1

        rsi = calc_rsi(closes)
        if rsi is None:
            return None

        sma20 = np.mean(closes[-20:])
        above_sma = price > sma20
        sma_gap = ((price - sma20) / sma20) * 100

        mom5 = ((closes[-1] - closes[-6]) / closes[-6]) * 100
        mom20 = ((closes[-1] - closes[-21]) / closes[-21]) * 100

        # Scoring (max 105, clamped to 100):
        #   RSI 25 · volume 25 · SMA20 15 · 5d momentum 20 · 20d trend 15 · day move 5
        score = 0
        if 50 <= rsi <= 70: score += 25
        elif 70 < rsi <= 80: score += 12
        elif 40 <= rsi < 50: score += 8

        if vol_ratio >= 2: score += 25
        elif vol_ratio >= 1.5: score += 18
        elif vol_ratio >= 1.2: score += 10
        elif vol_ratio < 0.8: score -= 5  # dead volume is a negative for momentum

        if above_sma: score += 15

        if mom5 > 5: score += 20
        elif mom5 > 2: score += 14
        elif mom5 > 0: score += 8
        elif mom5 > -2: score += 2

        if mom20 > 10: score += 15
        elif mom20 > 5: score += 10
        elif mom20 > 0: score += 5
        elif mom20 < -5: score -= 5

        if change > 2: score += 5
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
    except Exception:
        logging.exception("%s: analysis failed", ticker)
        return None


def scan_all():
    raw = yf.download(TICKERS, period="3mo", group_by="ticker",
                      auto_adjust=True, threads=True, progress=False)
    results, failed = [], []
    last_bar = None
    for ticker in TICKERS:
        try:
            hist = raw[ticker].dropna(subset=["Close"])
        except KeyError:
            logging.warning("%s: no data returned", ticker)
            failed.append(ticker)
            continue
        if hist.empty:
            logging.warning("%s: empty history", ticker)
            failed.append(ticker)
            continue
        d = analyze_ticker(ticker, hist)
        if d:
            results.append(d)
            bar_date = hist.index[-1].date()
            if last_bar is None or bar_date > last_bar:
                last_bar = bar_date
        else:
            failed.append(ticker)
    results.sort(key=lambda x: x['score'], reverse=True)
    return results, failed, last_bar.isoformat() if last_bar else None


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
  .warn { color: #EF9F27; }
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
  <button onclick="setSort('mom20',this)">20d Mom</button>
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
  document.querySelectorAll('.controls button:not(#refresh):not(#export-btn)').forEach(b => b.classList.remove('active'));
  if (el && el.tagName === 'BUTTON') el.classList.add('active');
  render();
}

function render() {
  const filter = document.getElementById('filter').value;
  let d = data.filter(x => filter === 'all' || x.sig_class === filter);
  d.sort((a,b) => typeof a[sortKey] === 'string'
    ? a[sortKey].localeCompare(b[sortKey])
    : b[sortKey] - a[sortKey]);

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
  if (d.mom20 > 5) parts.push(`up ${d.mom20.toFixed(1)}% over 20 days`);
  else if (d.mom20 < -5) parts.push(`down ${Math.abs(d.mom20).toFixed(1)}% over 20 days`);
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
    <div style="font-size:12px;color:#888;margin-top:4px;">Generated at ${timeStr} · Scored on RSI, volume, 5d &amp; 20d momentum, SMA20</div>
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
    let status = `Updated ${now} — ${data.length} stocks loaded`;
    if (j.cached) status += ' (cached)';
    if (j.last_bar) status += ` · Last bar: ${j.last_bar}`;
    document.getElementById('status').innerHTML = status +
      (j.failed && j.failed.length ? ` · <span class="warn">${j.failed.length} failed: ${j.failed.join(', ')}</span>` : '');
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
    return HTML


@app.route('/api/scan')
def scan():
    now = time.time()
    if _cache["payload"] is not None and now - _cache["ts"] < CACHE_TTL:
        payload = dict(_cache["payload"])
        payload["cached"] = True
        return jsonify(payload)
    results, failed, last_bar = scan_all()
    payload = {
        "data": results,
        "failed": failed,
        "last_bar": last_bar,
        "updated": datetime.now().isoformat(),
        "cached": False
    }
    _cache["payload"] = payload
    _cache["ts"] = now
    return jsonify(payload)


if __name__ == '__main__':
    print("\n🚀 Momentum Scanner running!")
    print("👉 Open your browser and go to: http://localhost:5000\n")
    app.run(debug=False, port=5000)
