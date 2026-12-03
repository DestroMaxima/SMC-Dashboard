import json
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
import smc

st.set_page_config(page_title="SMC Stock Dashboard", layout="wide")
if getattr(smc, "VERSION", 0) < 5:
    st.error("smc.py on GitHub is an old version. Upload the latest smc.py (same folder as app.py), then reboot the app.")
    st.stop()

EXCH = {"nyse": "", "nasdaq": "", "amex": "", "tsx": ".TO", "tsxv": ".V", "cse": ".CN", "lse": ".L",
        "xetra": ".DE", "paris": ".PA", "nse": ".NS", "bse": ".BO", "asx": ".AX", "hkex": ".HK",
        "tokyo": ".T", "singapore": ".SI"}
TF = {  # name: (Yahoo interval, period, regrouping)
    "5m": ("5m", "60d", None), "15m": ("15m", "60d", None), "30m": ("30m", "60d", None),
    "1h": ("1h", "730d", None), "2h": ("1h", "730d", ("intra", 2)), "4h": ("1h", "730d", ("intra", 4)),
    "12h": ("1h", "730d", ("intra", 12)), "1d": ("1d", "10y", None), "1wk": ("1wk", "max", None),
    "2wk": ("1wk", "max", ("wk", 2)), "1mo": ("1mo", "max", None), "1y": ("1mo", "max", ("year", 1))}
LABEL = {"5m": "5 minutes", "15m": "15 minutes", "30m": "30 minutes (0.5 hr)", "1h": "1 hour", "2h": "2 hours",
         "4h": "4 hours", "12h": "12 hours", "1d": "Daily", "1wk": "Weekly", "2wk": "Bi-weekly",
         "1mo": "Monthly", "1y": "Yearly"}
HTF = {"5m": "1h", "15m": "1h", "30m": "4h", "1h": "1d", "2h": "1d", "4h": "1d", "12h": "1wk", "1d": "1wk",
       "1wk": "1mo", "2wk": "1mo", "1mo": "1y", "1y": "1y"}
INTRADAY = {"5m", "15m", "30m", "1h", "2h", "4h", "12h"}
DISCLAIMER = "Research aid only. Not financial advice. Probabilities are historical statistics, not guarantees."

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1400px;}
[data-testid="stMetric"] {background: rgba(128,128,128,.08); border: 1px solid rgba(128,128,128,.18);
  padding: 10px 14px; border-radius: 12px;}
[data-testid="stMetricLabel"] p {font-size: .78rem; opacity: .7;}
.stTabs [data-baseweb="tab-list"] {gap: 4px; overflow-x: auto;}
.stTabs [data-baseweb="tab"] {border-radius: 10px 10px 0 0; padding: 8px 14px; white-space: nowrap;}
.hero {display: flex; flex-wrap: wrap; align-items: baseline; gap: 14px; margin: 4px 0 6px;}
.hero .sym {font-size: 1.4rem; font-weight: 700;}
.hero .px {font-size: 2rem; font-weight: 700;}
.hero .meta {opacity: .6; font-size: .85rem;}
.pill {display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: .78rem; font-weight: 600;
  margin: 0 6px 6px 0; border: 1px solid rgba(128,128,128,.3); background: rgba(128,128,128,.15);}
.pill.g {background: rgba(38,166,154,.16); color: #26a69a; border-color: rgba(38,166,154,.4);}
.pill.r {background: rgba(239,83,80,.16); color: #ef5350; border-color: rgba(239,83,80,.4);}
.pill.y {background: rgba(255,179,0,.16); color: #ffb300; border-color: rgba(255,179,0,.4);}
[data-testid="stMetricValue"] {font-size: 1.5rem;}
[data-testid="stMetricValue"] > div {white-space: normal; overflow: visible; text-overflow: clip;}
.kv {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-top: 6px;}
.kv > div {background: rgba(128,128,128,.08); border: 1px solid rgba(128,128,128,.18); border-radius: 12px; padding: 10px 14px;}
.kv .wide {grid-column: span 2;}
.kv .rr {opacity: .7; font-size: .8rem; margin-left: 6px;}
.kv small {display: block; opacity: .65; font-size: .75rem; margin-bottom: 2px;}
.kv b {font-size: 1.1rem; white-space: nowrap;}
.gauge {height: 14px; border-radius: 8px; overflow: hidden; background: #ef5350; display: flex; margin: 6px 0 4px;}
.gauge > div {background: #26a69a;}
.legend {font-size: .78rem; opacity: .85; margin: 2px 0 10px;}
.legend span {margin-right: 14px;}
.dot {display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px;}
@media (max-width: 640px) {
  [data-testid="stMetricValue"] {font-size: 1.2rem;}
  [data-testid="stMetric"] {padding: 8px 12px;}
  .hero .px {font-size: 1.6rem;}
  .block-container {padding-left: .8rem; padding-right: .8rem;}
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
PRESETS = {"Clean": [], "Structure": ["BOS / CHoCH"], "Zones": ["Order blocks", "Fair value gaps"],
           "Liquidity": ["Liquidity & sweeps"], "All": ["Order blocks", "Fair value gaps", "BOS / CHoCH", "Liquidity & sweeps"]}
LEGEND = {"Order blocks": ("38,166,154", "Order block (green = bullish, red = bearish)"),
          "Fair value gaps": ("66,133,244", "Fair value gap"),
          "BOS / CHoCH": ("136,136,136", "Structure break (BOS = continuation, CHoCH = reversal)"),
          "Liquidity & sweeps": ("171,71,188", "Liquidity pool / sweep")}


def pill(text, kind=""):
    return f'<span class="pill {kind}">{text}</span>'


def trend_kind(t):
    return {"Bullish": "g", "Bearish": "r"}.get(t, "")


def gauge(p):
    return (f'<div class="gauge"><div style="width:{p * 100:.0f}%"></div></div>'
            f'<small>Up <b>{p * 100:.0f}%</b> &nbsp;|&nbsp; Down <b>{100 - p * 100:.0f}%</b></small>')


def px(x):
    return f"{x:,.2f}" if abs(x) >= 1 else f"{x:.4f}"


def render_setup(side, su, live):
    st.markdown(f"**{'🟢' if side == 'Long' else '🔴'} {side} setup**")
    if not su:
        st.caption("No completed swing leg found on this timeframe.")
        return
    st.markdown(pill(su["status"], su["kind"]) + pill(su["alignment"], "g" if su["alignment"] == "With trend" else ""),
                unsafe_allow_html=True)
    tp_name = ["TP1 (prior swing)", "TP2 (127.2% ext)", "TP3 (161.8% ext)"]
    cells = "".join(f'<div><small>{tp_name[i]}</small><b>{px(su["tps"][i])}</b><span class="rr">{su["rr"][i]}R</span></div>' for i in range(3))
    st.markdown(
        '<div class="kv">'
        f'<div class="wide"><small>Entry zone (50% to 78.6%)</small><b>{px(su["zone"][0])} to {px(su["zone"][1])}</b></div>'
        f'<div><small>Entry (limit at {su["entry_r"] * 100:.1f}%)</small><b>{px(su["entry"])}</b></div>'
        f'<div><small>Stop loss</small><b>{px(su["stop"])}</b></div>' + cells + '</div>', unsafe_allow_html=True)
    leg = f"{'Up' if side == 'Long' else 'Down'}-leg: {px(su['A'][1])} to {px(su['B'][1])}"
    d = su["dist_pct"]
    st.caption(f"{leg}. Entry is {abs(d):.1f}% {'below' if d < 0 else 'above'} the current price ({px(live)}).")
    if su["touched"]:
        st.caption("Price already visited this zone since the leg formed.")
    if su["kind"] == "g":
        st.caption("Price is inside the zone. Wait for a reaction candle before entering.")
    elif su["kind"] == "y":
        st.caption("Not active yet. A limit order at the entry, or wait for price to reach the zone.")
    else:
        st.caption("Not actionable now.")


def num(x):
    if x is None:
        return "n/a"
    return f"{x / 1e6:,.1f}M" if abs(x) >= 1e6 else f"{x:,.2f}"


# ---------------- data ----------------
CRYPTO = {"crypto", "binance", "coinbase", "kraken", "bitstamp", "bybit", "okx", "bitfinex"}
PARSE_WARN = []


def parse(txt):
    """'TICKER, EXCHANGE' lines -> (yahoo symbol, display label). Crypto becomes TICKER-USD."""
    out = []
    PARSE_WARN.clear()
    for line in txt.splitlines():
        parts = [p.strip() for p in line.replace("|", ",").split(",") if p.strip()]
        if not parts:
            continue
        s, ex = parts[0].upper(), (parts[1] if len(parts) > 1 else "NASDAQ")
        if ex.lower() in CRYPTO:
            sym = s if "-" in s else f"{s}-USD"
        elif "." in s or "-" in s:
            sym = s
        elif ex.lower() in EXCH:
            sym = f"{s}{EXCH[ex.lower()]}"
        else:
            sym = s
            PARSE_WARN.append(f"Unknown exchange '{ex}' for {s}: using the bare ticker {s}, which may be a different instrument.")
        out.append((sym, f"{s} ({ex})"))
    return out


@st.cache_data(ttl=300, show_spinner=False)
def get_res(symbol, tf, L, drop):
    interval, period, how = TF[tf]
    d = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=True)
    if d is None or d.empty:
        return None
    d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    if d.index.tz is not None:
        d.index = d.index.tz_localize(None)
    if how:
        d = smc.regroup(d, how)
    live, live_t = float(d.close.iloc[-1]), d.index[-1]
    if drop and len(d) > 30:
        d = d.iloc[:-1]
    if len(d) < 30:
        return None
    res = smc.analyze(d, L)
    res["intraday"] = tf in INTRADAY
    res["live"], res["live_t"] = live, live_t
    return res


@st.cache_data(ttl=3600, show_spinner=False)
def get_fund(symbol):
    t = yf.Ticker(symbol)
    out = {}
    for k, attr in (("income", "income_stmt"), ("balance", "balance_sheet"), ("cashflow", "cashflow")):
        try:
            out[k] = getattr(t, attr)
        except Exception:
            out[k] = None
    try:
        out["info"] = t.info or {}
    except Exception:
        out["info"] = {}
    news = []
    try:
        for it in (t.news or [])[:12]:
            c = it.get("content", it)
            news.append(dict(title=c.get("title"), summary=c.get("summary"),
                             source=(c.get("provider") or {}).get("displayName"),
                             url=(c.get("canonicalUrl") or {}).get("url") or c.get("link"),
                             date=c.get("pubDate") or it.get("providerPublishTime")))
    except Exception:
        pass
    out["news"] = [n for n in news if n.get("title")]
    return out


def latest(df, names):
    if df is None or getattr(df, "empty", True):
        return None
    for nme in names:
        if nme in df.index:
            v = df.loc[nme].dropna()
            if len(v):
                return float(v.iloc[0])
    return None


def fin_ratios(f):
    b, cf = f.get("balance"), f.get("cashflow")
    ca, cl = latest(b, ["Current Assets"]), latest(b, ["Current Liabilities"])
    inv = latest(b, ["Inventory"]) or 0
    cash = latest(b, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"])
    debt = latest(b, ["Current Debt", "Current Debt And Capital Lease Obligation"])
    r = dict(current_ratio=ca / cl if ca and cl else None,
             quick_ratio=(ca - inv) / cl if ca and cl else None,
             cash_to_short_term_debt=cash / debt if cash and debt else None,
             operating_cash_flow=latest(cf, ["Operating Cash Flow"]),
             free_cash_flow=latest(cf, ["Free Cash Flow"]),
             total_debt=latest(b, ["Total Debt"]), cash=cash)
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}


def fund_compact(f):
    inc, out = f.get("income"), {}
    for row in ("Total Revenue", "Gross Profit", "Operating Income", "Net Income"):
        if inc is not None and not inc.empty and row in inc.index:
            out[row] = {str(c)[:10]: (None if pd.isna(v) else float(v)) for c, v in inc.loc[row].head(4).items()}
    info = f.get("info", {})
    out["valuation"] = {k: info.get(k) for k in ("trailingPE", "forwardPE", "priceToBook", "debtToEquity",
                                                  "returnOnEquity", "profitMargins", "sector", "industry", "currency")}
    return out


def liquidity(df, info):
    dv = float((df.close * df.volume).tail(20).mean())
    bid, ask = info.get("bid"), info.get("ask")
    spread = (ask - bid) / ((ask + bid) / 2) * 100 if bid and ask and bid > 0 and ask > 0 else None
    if dv >= 50e6 and (spread is None or spread < 0.05):
        score = "High"
    elif dv >= 5e6 and (spread is None or spread < 0.25):
        score = "Medium"
    else:
        score = "Low"
    tp = (df.high + df.low + df.close) / 3
    w = df.tail(200)
    hist, edges = np.histogram(tp.tail(200), bins=40, weights=w.volume)
    mid = (edges[:-1] + edges[1:]) / 2
    order = np.argsort(hist)[::-1]
    cum, keep = 0, []
    for i in order:
        keep.append(i)
        cum += hist[i]
        if cum >= 0.7 * hist.sum():
            break
    return dict(avg_volume_20=float(df.volume.tail(20).mean()), avg_dollar_volume_20=dv, spread_pct=spread,
                score=score, poc=float(mid[order[0]]), vah=float(mid[keep].max()), val=float(mid[keep].min()),
                hist=hist, mid=mid)


# ---------------- chart ----------------
def rect(fig, x0, x1, y0, y1, rgb, alpha, text=None):
    fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=f"rgba({rgb},{alpha})",
                  line_width=0, layer="below", row=1, col=1)
    if text:
        fig.add_annotation(x=x0, y=y1, text=text, showarrow=False, xanchor="left", yanchor="bottom",
                           font=dict(size=9), row=1, col=1)


def fib_levels(fib):
    (_, pa), (_, pb) = fib["A"], fib["B"]
    lv = [(f"{r * 100:.1f}%", pb - r * (pb - pa)) for r in fib["ratios"]]
    if fib["ext"]:
        lv += [(f"{e * 100:.1f}% ext", pa + e * (pb - pa)) for e in (1.272, 1.618)]
    return lv


def make_chart(res, bars, layers, show_vol, show_rsi, fib, height, kmax, lines=None):
    df, n = res["df"], res["n"]
    lab = df.index.strftime("%Y-%m-%d %H:%M" if res["intraday"] else "%Y-%m-%d").tolist()
    s = max(0, n - bars)
    price = float(df.close.iloc[-1])
    G, R = "38,166,154", "239,83,80"
    extra = [k for k, on in (("vol", show_vol), ("rsi", show_rsi)) if on]
    rows = 1 + len(extra)
    heights = [1.0] if rows == 1 else [0.74] + [0.26 / (rows - 1)] * (rows - 1)
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, row_heights=heights, vertical_spacing=.03)
    fig.add_trace(go.Candlestick(x=lab, open=df.open, high=df.high, low=df.low, close=df.close, showlegend=False,
                                 increasing_line_color="#26a69a", decreasing_line_color="#ef5350"), 1, 1)
    for i, k in enumerate(extra, start=2):
        if k == "vol":
            fig.add_trace(go.Bar(x=lab, y=df.volume, showlegend=False,
                                 marker_color=np.where(df.close >= df.open, "#26a69a", "#ef5350")), i, 1)
        else:
            fig.add_trace(go.Scatter(x=lab, y=df.rsi, showlegend=False, line=dict(width=1.2)), i, 1)
            for y in (30, 70):
                fig.add_hline(y=y, row=i, col=1, line_dash="dot", line_width=1, opacity=.5)

    near = lambda items, lo, hi: sorted(items, key=lambda z: min(abs(z[lo] - price), abs(z[hi] - price)))[:kmax]
    if "Order blocks" in layers:
        for ob in near([x for x in res["obs"] if x["status"] != "broken"], "bottom", "top"):
            rect(fig, lab[ob["idx"]], lab[n - 1], ob["bottom"], ob["top"], G if ob["dir"] == 1 else R, .25, "OB")
    if "Fair value gaps" in layers:
        for f in near([x for x in res["fvgs"] if x["status"] != "filled"], "bottom", "top"):
            rect(fig, lab[f["idx"] - 2], lab[n - 1], f["bottom"], f["top"],
                 "66,133,244" if f["dir"] == 1 else "255,167,38", .2, "FVG")
    if "BOS / CHoCH" in layers:
        for e in [x for x in res["events"] if x["idx"] >= s][-6:]:
            fig.add_shape(type="line", x0=lab[e["origin"]], x1=lab[e["idx"]], y0=e["level"], y1=e["level"],
                          line=dict(dash="dot", width=1, color="#888"), row=1, col=1)
            fig.add_annotation(x=lab[(e["origin"] + e["idx"]) // 2], y=e["level"], text=e["type"], showarrow=False,
                               yshift=9 if e["dir"] == 1 else -9, font=dict(size=9, color="#26a69a" if e["dir"] == 1 else "#ef5350"),
                               row=1, col=1)
    if "Liquidity & sweeps" in layers:
        for p in near([x for x in res["pools"] if x["status"] == "active"], "price", "price"):
            fig.add_shape(type="line", x0=lab[p["idx"]], x1=lab[n - 1], y0=p["price"], y1=p["price"],
                          line=dict(dash="dash", width=1, color="#ab47bc"), row=1, col=1)
            fig.add_annotation(x=lab[n - 1], y=p["price"], text=p["side"], showarrow=False, xanchor="left",
                               font=dict(size=9, color="#ab47bc"), row=1, col=1)
        for sw in [x for x in res["sweeps"] if x["idx"] >= s][-3:]:
            yy = float(df.high.iloc[sw["idx"]] if sw["dir"] == -1 else df.low.iloc[sw["idx"]])
            fig.add_annotation(x=lab[sw["idx"]], y=yy, text="sweep", showarrow=True, arrowhead=2,
                               ay=-25 if sw["dir"] == -1 else 25, font=dict(size=9), row=1, col=1)
    if "Candle patterns" in layers:
        for name, d in smc.PATTERN_DIR.items():
            idx = [i for i in np.flatnonzero(res["pats"][name].values) if i >= s]
            if idx:
                fig.add_trace(go.Scatter(x=[lab[i] for i in idx],
                                         y=[df.low.iloc[i] * .997 if d == 1 else df.high.iloc[i] * 1.003 for i in idx],
                                         mode="markers", showlegend=False, hovertext=name,
                                         marker=dict(size=6, color="#26a69a" if d == 1 else "#ef5350")), 1, 1)
    vis = df.iloc[s:]
    lo, hi = float(vis.low.min()), float(vis.high.max())
    if fib:
        (ia, pa), (ib, pb) = fib["A"], fib["B"]
        fig.add_trace(go.Scatter(x=[lab[ia], lab[ib]], y=[pa, pb], mode="lines+markers+text", text=["A", "B"],
                                 textposition="top center", showlegend=False, line=dict(color="#ffb300", width=1, dash="dot"),
                                 marker=dict(size=7, color="#ffb300")), 1, 1)
        for nm, v in fib_levels(fib):
            fig.add_shape(type="line", x0=lab[min(ia, ib)], x1=lab[n - 1], y0=v, y1=v,
                          line=dict(width=1, color="#ffb300"), row=1, col=1)
            fig.add_annotation(x=lab[n - 1], y=v, text=f"{nm}  {v:.2f}", showarrow=False, xanchor="left",
                               font=dict(size=10, color="#ffb300"), row=1, col=1)
            if "ext" not in nm:
                lo, hi = min(lo, v), max(hi, v)
    for nm, v, col in (lines or []):
        if nm in ("Entry", "Stop", "TP1"):
            lo, hi = min(lo, v), max(hi, v)
    span = hi - lo
    for nm, v, col in (lines or []):
        if lo - .3 * span <= v <= hi + .3 * span:
            fig.add_shape(type="line", x0=lab[max(s, 0)], x1=lab[n - 1], y0=v, y1=v, line=dict(width=1.5, color=col, dash="dash"), row=1, col=1)
            fig.add_annotation(x=lab[n - 1], y=v, text=f"{nm} {px(v)}", showarrow=False, xanchor="left",
                               font=dict(size=10, color=col), row=1, col=1)
    fig.update_yaxes(range=[lo - .04 * span, hi + .04 * span], row=1, col=1)
    fig.update_xaxes(type="category", range=[s - .5, n + 8], nticks=6, rangeslider_visible=False, showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    fig.update_layout(height=height, margin=dict(l=5, r=5, t=5, b=5), xaxis_rangeslider_visible=False,
                      dragmode="pan", showlegend=False, template="plotly_dark",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


# ---------------- AI + report ----------------
def gemini(prompt, key, model):
    r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                      headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                      json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.2}}, timeout=120)
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def pct(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def build_report(label, tf, htf, sl, sh, pr, bt, sc, lq, rt, ai, fibtxt=None, setups=None):
    L = [f"# Smart Money Report: {label}", f"*{DISCLAIMER}*", "",
         f"**Last price:** {sl['price']}  |  **Timeframe:** {tf}  |  **Higher timeframe:** {htf}", "",
         "## 1. Market structure",
         f"- {tf}: **{sl['trend']}**, price in **{sl['price_zone']}** of current range, RSI {sl['rsi']}",
         f"- {htf}: **{sh['trend']}**, price in **{sh['price_zone']}**"]
    ev = sl["last_events"]
    L += [f"- Recent: " + ", ".join(f"{e['dir']} {e['type']} @ {e['level']} ({e['bars_ago']} bars ago)" for e in ev) if ev else "- No recent structure events", ""]
    L += ["## 2. Key zones (nearest to price)"]
    for k, t in (("nearest_order_blocks", "Order block"), ("nearest_open_fvgs", "FVG")):
        for z in sl[k]:
            L.append(f"- {'Bull' if z['dir'] == 1 else 'Bear'} {t}: {z['bottom']} to {z['top']} ({z['status']})")
    if fibtxt:
        L += ["", "## Fibonacci (your points)"] + [f"- {t}" for t in fibtxt]
    if setups:
        L += ["", "## Fibonacci trade setups"]
        for sd in ("Long", "Short"):
            x = setups[sd]
            L.append(f"- **{sd}**: " + (f"{x['status']}. Entry {px(x['entry'])} (zone {px(x['zone'][0])} to {px(x['zone'][1])}), "
                     f"stop {px(x['stop'])}, TP1 {px(x['tps'][0])} ({x['rr'][0]}R), TP2 {px(x['tps'][1])} ({x['rr'][1]}R), "
                     f"TP3 {px(x['tps'][2])} ({x['rr'][2]}R). {x['alignment']}." if x else "no completed swing leg on this timeframe"))
    L += ["", "## 3. Liquidity"]
    L += [f"- Active {p['side']} pool at {p['price']}" for p in sl["active_liquidity_pools"]]
    spr = "n/a" if lq["spread_pct"] is None else "%.3f%%" % lq["spread_pct"]
    L += [f"- Recent sweep: {s['side']} at {s['level']} ({s['bars_ago']} bars ago)" for s in sl["recent_sweeps"]]
    L += [f"- Trading liquidity: **{lq['score']}** (avg 20-bar dollar volume {lq['avg_dollar_volume_20']:,.0f}, spread {spr})",
          f"- Volume profile: POC {lq['poc']:.2f}, value area {lq['val']:.2f} to {lq['vah']:.2f}", "", "## 4. Probabilities"]
    L.append(f"- Horizon {pr['horizon_bars']} bars. Unconditional P(up): {pct(pr.get('p_up_all'))} (n={pr['n_all']})")
    if "p_up_cond" in pr:
        L.append(f"- Same trend and zone historically: P(up) {pct(pr['p_up_cond'])} (n={pr['n_cond']})")
    if "vol_band_1sigma" in pr:
        L.append(f"- 1-sigma volatility range: {pr['vol_band_1sigma'][0]:.2f} to {pr['vol_band_1sigma'][1]:.2f}")
    L += ["", "## 5. Trade scenario (mechanical, from the rules above)"]
    L.append(f"- **{sc['side']}**: entry zone {sc['zone'][0]} to {sc['zone'][1]}, entry {sc['entry']}, invalidation {sc['invalidation']}, target {sc['target']}, R:R {sc['rr']}" if sc else "- No clean setup in the direction of the trend right now.")
    L += ["", "## 6. Backtest of setups on this stock"]
    L.append(bt.iloc[:, :10].to_markdown(index=False) if len(bt) else "Not enough signals.")
    L += ["", "## 7. Financial health", "- " + ", ".join(f"{k}: {v}" for k, v in rt.items() if v is not None)]
    if ai:
        L += ["", "## 8. AI interpretation (Gemini, based only on the data above)", ai]
    return "\n".join(L)


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("📋 Watchlist")
    wl = st.text_area("TICKER, EXCHANGE per line", "AAPL, NASDAQ\nSHOP, TSX\nRY, TSX\nBTC, Crypto", height=110,
                      help="Exchanges: NYSE, NASDAQ, TSX, TSXV, CSE, LSE, XETRA, PARIS, NSE, BSE, ASX, HKEX, TOKYO, SINGAPORE. "
                           "Crypto: use Crypto as the exchange (BTC, Crypto becomes BTC-USD). "
                           "Or type the Yahoo ticker directly (e.g. BRK-B, RCI-B.TO).")
    items = parse(wl)
    if not items:
        st.stop()
    for w in PARSE_WARN:
        st.warning(w)
    names = dict((b, a) for a, b in items)
    st.subheader("⚙️ Analysis settings")
    N = st.number_input("Forecast horizon (candles)", 2, 100, 10)
    L = st.slider("Swing sensitivity (bars each side)", 2, 15, 5)
    drop = st.checkbox("Ignore latest (unfinished) candle", True)
    st.subheader("🎯 Setup settings")
    entry_r = st.select_slider("Fibonacci entry level", options=[0.5, 0.618, 0.705, 0.786], value=0.618,
                               format_func=lambda r: f"{r * 100:.1f}%")
    sl_atr = st.slider("Stop buffer beyond swing (x ATR)", 0.0, 1.5, 0.25, 0.05)
    st.subheader("🤖 AI (Gemini, free tier)")
    try:
        key0 = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        key0 = ""
    gkey = st.text_input("API key", key0, type="password")
    gmodel = st.text_input("Model", "gemini-4-hydrogen")

st.markdown("### 📈 SMC Dashboard")
with st.container(border=True):
    cA, cB = st.columns([3, 2])
    label = cA.selectbox("Stock", list(names))
    tf = cB.selectbox("Timeframe", list(TF), index=list(TF).index("1d"), format_func=lambda k: LABEL[k])
symbol, htf = names[label], HTF[tf]

with st.spinner("Loading data..."):
    res = get_res(symbol, tf, L, drop)
    hres = get_res(symbol, htf, L, drop)
if res is None:
    st.error(f"Not enough data for {symbol} on {LABEL[tf]}. Check the ticker/exchange or try a shorter timeframe.")
    st.stop()
if res["n"] < 100:
    st.warning(f"Only {res['n']} candles of history on this timeframe, so statistics are weak.")

sl = smc.summarize(res)
sh = smc.summarize(hres) if hres else dict(trend="n/a", price_zone="n/a")
pr, bt, sc = smc.forward_probs(res, N), smc.backtest(res, N), smc.scenario(res, res["live"])
htr = {"Bullish": 1, "Bearish": -1}.get(sh["trend"])
setups = smc.fib_setups(res, res["live"], entry_r, sl_atr, htr)
lq_f = get_fund(symbol)
lq = liquidity(res["df"], lq_f["info"])
rt = fin_ratios(lq_f)
fib = None

dfm = res["df"]
live = res["live"]
chg = (live / dfm.close.iloc[-1] - 1) * 100 if drop else (dfm.close.iloc[-1] / dfm.close.iloc[-2] - 1) * 100
ccol = "#26a69a" if chg >= 0 else "#ef5350"
asof = res["live_t"].strftime("%d %b %Y %H:%M" if res["intraday"] else "%d %b %Y")
nm = lq_f["info"].get("shortName") or lq_f["info"].get("longName") or ""
st.markdown(f'<div class="hero"><span class="sym">{label}</span><span class="px">{px(live)}</span>'
            f'<span style="color:{ccol};font-weight:600">{chg:+.2f}%</span>'
            f'<span class="meta">{lq_f["info"].get("currency", "")} &middot; {LABEL[tf]} candle of {asof}</span></div>'
            f'<div class="meta" style="opacity:.6;font-size:.8rem;margin-bottom:6px">Yahoo ticker: <b>{symbol}</b>'
            f'{" &middot; " + nm if nm else ""}. Analysis uses closed candles only (last close {px(dfm.close.iloc[-1])}).</div>',
            unsafe_allow_html=True)
zk = "y" if sl["price_zone"] in ("Premium", "Discount") else ""
lk = {"High": "g", "Medium": "y", "Low": "r"}[lq["score"]]
st.markdown(pill(f"{LABEL[tf]}: {sl['trend']}", trend_kind(sl["trend"])) + pill(f"{LABEL[htf]}: {sh['trend']}", trend_kind(sh["trend"]))
            + pill(f"{sl['price_zone']} zone", zk) + pill(f"RSI {sl['rsi']}") + pill(f"Liquidity: {lq['score']}", lk),
            unsafe_allow_html=True)
st.caption(DISCLAIMER + " Yahoo history limits: 5/15/30 min about 60 days; 1h to 12h about 2 years.")

t1, tS, t2, t3, t4, t5, t6 = st.tabs(["📈 Chart", "🎯 Setups", "🎲 Probabilities", "💧 Liquidity", "📰 News & financials", "📄 SMC report", "🔎 Watchlist scan"])

with t1:
    df_, n_ = res["df"], res["n"]
    labs = df_.index.strftime("%Y-%m-%d %H:%M" if res["intraday"] else "%Y-%m-%d").tolist()
    q1, q2 = st.columns([3, 2])
    view = q1.radio("Overlays", list(PRESETS), horizontal=True)
    fmode = q2.radio("Fibonacci", ["Off", "Manual", "Auto", "Long setup", "Short setup"], horizontal=True)
    chart_lines = None
    with st.expander("⚙️ Chart settings"):
        a, b, c = st.columns(3)
        extra = a.multiselect("Extra overlays", ["Order blocks", "Fair value gaps", "BOS / CHoCH", "Liquidity & sweeps", "Candle patterns"], default=[])
        bars = b.slider("Candles shown", 30, 500, 120)
        height = c.slider("Chart height", 350, 900, 600)
        d1, d2, d3 = st.columns(3)
        show_vol = d1.checkbox("Volume", True)
        show_rsi = d2.checkbox("RSI", False)
        kmax = d3.slider("Zones shown (nearest to price)", 1, 10, 3)
    layers = list(dict.fromkeys(PRESETS[view] + extra))
    if fmode != "Off":
        with st.expander("📐 Fibonacci settings", expanded=(fmode == "Manual")):
            ratios = st.multiselect("Levels", [0, .236, .382, .5, .618, .705, .786, 1], default=[.382, .5, .618, .786],
                                    format_func=lambda r: f"{r * 100:.1f}%")
            ext = st.checkbox("Show extensions 127.2% and 161.8%")
            if fmode == "Manual":
                opts = list(range(max(0, n_ - bars), n_))
                fa = lambda i: labs[i]
                ia = st.select_slider("Point A (start of move)", options=opts, value=opts[len(opts) // 3], format_func=fa)
                ib = st.select_slider("Point B (end of move)", options=opts, value=opts[-5], format_func=fa)
                r1, r2 = st.columns(2)
                ta = r1.radio("A uses candle's", ["Low", "High", "Close"], horizontal=True)
                tb = r2.radio("B uses candle's", ["Low", "High", "Close"], index=1, horizontal=True)
                pa, pb = float(df_[ta.lower()].iloc[ia]), float(df_[tb.lower()].iloc[ib])
                if st.checkbox("Type exact prices instead"):
                    e1, e2 = st.columns(2)
                    pa = e1.number_input("Price A", value=round(pa, 4), format="%.4f")
                    pb = e2.number_input("Price B", value=round(pb, 4), format="%.4f")
                if ia == ib or pa == pb:
                    st.warning("Point A and B must differ.")
                else:
                    fib = dict(A=(ia, pa), B=(ib, pb), ratios=ratios, ext=ext)
            elif fmode == "Auto" and res["ph"] and res["pl"] and res["ph"][-1]["price"] > res["pl"][-1]["price"]:
                H, Lw = res["ph"][-1], res["pl"][-1]
                A, B = ((Lw["idx"], Lw["price"]), (H["idx"], H["price"])) if Lw["idx"] < H["idx"] else ((H["idx"], H["price"]), (Lw["idx"], Lw["price"]))
                fib = dict(A=A, B=B, ratios=ratios, ext=ext)
            elif fmode.endswith("setup"):
                su_ = setups[fmode.split()[0]]
                if su_:
                    fib = dict(A=su_["A"], B=su_["B"], ratios=ratios, ext=ext)
                    chart_lines = [("Entry", su_["entry"], "#42a5f5"), ("Stop", su_["stop"], "#ef5350"),
                                   ("TP1", su_["tps"][0], "#26a69a"), ("TP2", su_["tps"][1], "#26a69a"), ("TP3", su_["tps"][2], "#26a69a")]
                else:
                    st.warning("No setup available on this timeframe.")
    st.plotly_chart(make_chart(res, bars, layers, show_vol, show_rsi, fib, height, kmax, chart_lines),
                    use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
    leg = [f'<span><i class="dot" style="background:rgb({LEGEND[k][0]})"></i>{LEGEND[k][1]}</span>' for k in layers if k in LEGEND]
    if fib:
        leg.append('<span><i class="dot" style="background:#ffb300"></i>Fibonacci</span>')
    if leg:
        st.markdown('<div class="legend">' + "".join(leg) + "</div>", unsafe_allow_html=True)
    if fib:
        st.caption("Fibonacci A to B: " + "  |  ".join(f"{nm} {v:.2f}" for nm, v in fib_levels(fib)))

with tS:
    st.markdown(f"#### Fibonacci trade setups on {LABEL[tf]} candles")
    st.caption("Built from the latest swing legs on the selected timeframe, so they change when you change the timeframe. "
               "Long = buy the pullback of the latest up-leg. Short = sell the pullback of the latest down-leg. "
               "Entry level and stop buffer are in the sidebar. Use 'Long setup' / 'Short setup' in the Fibonacci row on the Chart tab to see them drawn.")
    cL, cS_ = st.columns(2)
    with cL, st.container(border=True):
        render_setup("Long", setups["Long"], res["live"])
    with cS_, st.container(border=True):
        render_setup("Short", setups["Short"], res["live"])
    with st.container(border=True):
        st.markdown("**SMC zone scenario** (order block or gap in the trend direction, target = nearest unswept liquidity)")
        if sc:
            sk = "r" if sc["side"] == "Short" else "g"
            st.markdown(
                '<div class="kv">'
                f'<div><small>Side</small><b>{pill(sc["side"], sk)}</b></div>'
                f'<div><small>Reward : risk</small><b>{sc["rr"]}</b></div>'
                f'<div class="wide"><small>Entry zone</small><b>{px(sc["zone"][0])} to {px(sc["zone"][1])}</b></div>'
                f'<div><small>Invalidation (stop)</small><b>{px(sc["invalidation"])}</b></div>'
                f'<div><small>Target</small><b>{px(sc["target"])}</b></div>'
                '</div>', unsafe_allow_html=True)
        else:
            st.caption("No valid zone setup right now (a zone must still be ahead of the live price, with an unswept target beyond it).")
    with st.expander("Compare all timeframes"):
        if st.button("Scan every timeframe for this stock"):
            rows, prog = [], st.progress(0)
            for ii, kk in enumerate(TF):
                r_ = get_res(symbol, kk, L, drop)
                if r_:
                    su2 = smc.fib_setups(r_, r_["live"], entry_r, sl_atr, None)
                    for sd in ("Long", "Short"):
                        x = su2[sd]
                        rows.append({"Timeframe": LABEL[kk], "Side": sd, "Status": x["status"].split(":")[0] if x else "no leg",
                                     "Entry": x["entry"] if x else None, "Stop": x["stop"] if x else None,
                                     "TP1": x["tps"][0] if x else None, "TP2": x["tps"][1] if x else None,
                                     "R:R to TP1": x["rr"][0] if x else None})
                prog.progress((ii + 1) / len(TF))
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Mechanical rules on historical prices, not a prediction or advice. Stops are a rule-based guess. Always size risk yourself.")

with t2:
    st.markdown(f"#### Next {N} candles: historical odds on {LABEL[tf]}")
    if "p_up_all" not in pr:
        st.info("Not enough history for statistics on this timeframe.")
    else:
        g1, g2 = st.columns(2)
        with g1, st.container(border=True):
            st.markdown("**All history**")
            st.markdown(gauge(pr["p_up_all"]), unsafe_allow_html=True)
            st.caption(f"{pr['n_all']} samples")
        with g2, st.container(border=True):
            st.markdown("**Same trend + zone as now**")
            if "p_up_cond" in pr:
                st.markdown(gauge(pr["p_up_cond"]), unsafe_allow_html=True)
                st.caption(f"{pr['n_cond']} samples")
            else:
                st.caption("Too few similar situations in history.")
        m1, m2, m3, m4 = st.columns(4)
        p10, p50, p90 = pr["pct10_50_90"]
        m1.metric("Bad case (10th pct)", f"{p10 * 100:.1f}%")
        m2.metric("Median move", f"{p50 * 100:.1f}%")
        m3.metric("Good case (90th pct)", f"{p90 * 100:.1f}%")
        if "vol_band_1sigma" in pr:
            m4.metric("1-sigma price range", f"{pr['vol_band_1sigma'][0]:.2f} to {pr['vol_band_1sigma'][1]:.2f}")
    st.markdown("#### Setup backtest")
    if len(bt):
        show = bt.rename(columns={"Reliable (n>=30 and CI above baseline)": "Reliable"})
        show["Reliable"] = show["Reliable"].map({True: "✅", False: "—"})
        st.dataframe(show, use_container_width=True, hide_index=True,
                     column_config={"Hit rate %": st.column_config.ProgressColumn("Hit rate %", min_value=0, max_value=100, format="%.1f%%")})
    else:
        st.caption("Not enough signals yet.")
    st.caption("Entry at the next candle's open, no fees. Edge = hit rate minus the baseline. If the 95% interval overlaps the baseline, "
               "there is no proven edge. Under 30 signals is too few to trust. Overlapping signals can overstate confidence.")

with t3:
    a, b, c, d = st.columns(4)
    a.metric("Liquidity score", lq["score"])
    b.metric("Avg volume (20)", f"{lq['avg_volume_20']:,.0f}")
    c.metric("Avg dollar volume", num(lq["avg_dollar_volume_20"]))
    d.metric("Bid-ask spread", "n/a" if lq["spread_pct"] is None else f"{lq['spread_pct']:.3f}%")
    lc1, lc2 = st.columns([3, 2])
    with lc1:
        fig = go.Figure(go.Bar(x=lq["hist"], y=lq["mid"], orientation="h", marker_color="#5c6bc0"))
        fig.add_hline(y=lq["poc"], line_color="#ffb300", annotation_text="POC")
        fig.update_layout(height=380, title="Volume profile (last 200 candles)", margin=dict(l=5, r=5, t=40, b=5),
                          template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Point of control {lq['poc']:.2f}. 70% value area {lq['val']:.2f} to {lq['vah']:.2f}.")
    with lc2:
        st.markdown("**Chart liquidity pools** (unswept highs/lows)")
        pools = pd.DataFrame([p for p in res["pools"] if p["status"] == "active"])
        if len(pools):
            pools["distance %"] = ((pools.price / sl["price"] - 1) * 100).round(2)
            st.dataframe(pools[["side", "price", "distance %"]].sort_values("distance %"), hide_index=True, use_container_width=True, height=340)
        else:
            st.caption("None found.")
    st.markdown("**Company financial liquidity**")
    r1, r2, r3, r4, r5, r6 = st.columns(6)
    r1.metric("Current ratio", num(rt["current_ratio"]))
    r2.metric("Quick ratio", num(rt["quick_ratio"]))
    r3.metric("Cash / ST debt", num(rt["cash_to_short_term_debt"]))
    r4.metric("Operating CF", num(rt["operating_cash_flow"]))
    r5.metric("Free CF", num(rt["free_cash_flow"]))
    r6.metric("Total debt", num(rt["total_debt"]))

with t4:
    st.markdown("#### Latest news")
    for nw in lq_f["news"]:
        with st.container(border=True):
            st.markdown(f"**[{nw['title']}]({nw['url']})**")
            st.caption(f"{nw['source'] or ''}  {str(nw['date'] or '')[:10]}")
            if nw["summary"]:
                st.write(nw["summary"][:300])
    if not lq_f["news"]:
        st.caption("No news returned by the free source.")
    st.markdown("#### Financial statements")
    for k, t in (("income", "Income statement"), ("balance", "Balance sheet"), ("cashflow", "Cash flow")):
        with st.expander(t):
            if lq_f[k] is not None and not lq_f[k].empty:
                st.dataframe(lq_f[k].head(25), use_container_width=True)
            else:
                st.caption("Not available.")
    st.caption("Filings: US companies on SEC EDGAR (sec.gov/edgar). Canadian companies on SEDAR+ (sedarplus.ca).")

with t5:
    key = f"ai_{symbol}_{tf}_{N}"
    if st.button("Generate AI interpretation (Gemini)"):
        if not gkey:
            st.warning("Add a Gemini API key in the sidebar.")
        else:
            payload = dict(symbol=label, timeframe=tf, higher_timeframe=htf, ltf=sl, htf=sh, probabilities=pr,
                           backtest=bt.iloc[:, :10].head(12).to_dict("records") if len(bt) else [], scenario=sc, fib_setups=setups,
                           liquidity={k: v for k, v in lq.items() if k not in ("hist", "mid")}, ratios=rt,
                           fundamentals=fund_compact(lq_f),
                           news=[dict(title=n["title"], summary=(n["summary"] or "")[:300]) for n in lq_f["news"]])
            prompt = ("You are a markets analyst. Use ONLY the JSON data below. Never invent prices, levels, numbers or news. "
                      "If something is missing say 'not enough data'. Write sections: 1) Structure read (higher vs lower timeframe), "
                      "2) Key SMC zones and liquidity, 3) Financial health, 4) News sentiment (bullish/neutral/bearish with reasons), "
                      "5) Bull and bear scenarios using only levels in the data, 6) What would invalidate the view. "
                      "Mention backtest sample sizes and that edges are not guarantees. Be concise. Not financial advice.\n\n"
                      + json.dumps(payload, default=str))
            try:
                with st.spinner("Asking Gemini..."):
                    st.session_state[key] = gemini(prompt, gkey, gmodel)
            except Exception as e:
                st.error(f"Gemini request failed: {e}")
    fibtxt = [f"A {fib['A'][1]:.2f} to B {fib['B'][1]:.2f}"] + [f"{nm}: {v:.2f}" for nm, v in fib_levels(fib)] if fib else None
    rep = build_report(label, LABEL[tf], LABEL[htf], sl, sh, pr, bt, sc, lq, rt, st.session_state.get(key), fibtxt, setups)
    st.markdown(rep)
    st.download_button("Download report (.md)", rep, file_name=f"SMC_report_{symbol}_{tf}.md")

with t6:
    if st.button("Scan whole watchlist"):
        rows, prog = [], st.progress(0)
        for i, (sy, lb) in enumerate(items):
            r1, r2 = get_res(sy, tf, L, drop), get_res(sy, HTF[tf], L, drop)
            if r1:
                s1 = smc.summarize(r1)
                e = r1["events"][-1] if r1["events"] else None
                rows.append({"Symbol": lb, "Price": s1["price"], f"Trend {tf}": s1["trend"],
                             f"Trend {HTF[tf]}": smc.summarize(r2)["trend"] if r2 else "n/a", "Zone": s1["price_zone"],
                             "Last event": ("%s %s (%d bars ago)" % ("Bull" if e["dir"] == 1 else "Bear", e["type"], r1["n"] - 1 - e["idx"])) if e else "-",
                             "Fresh OBs": sum(1 for x in r1["obs"] if x["status"] == "fresh"), "RSI": s1["rsi"]})
            prog.progress((i + 1) / len(items))
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
