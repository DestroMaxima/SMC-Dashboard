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

EXCH = {"nyse": "", "nasdaq": "", "amex": "", "tsx": ".TO", "tsxv": ".V", "cse": ".CN", "lse": ".L",
        "xetra": ".DE", "paris": ".PA", "nse": ".NS", "bse": ".BO", "asx": ".AX", "hkex": ".HK",
        "tokyo": ".T", "singapore": ".SI"}
TF = {"5m": "60d", "15m": "60d", "1h": "730d", "1d": "5y", "1wk": "10y"}
HTF = {"5m": "1h", "15m": "1h", "1h": "1d", "1d": "1wk", "1wk": "1mo"}
PERIOD = {**TF, "1mo": "max"}
INTRADAY = ("5m", "15m", "1h")
DISCLAIMER = "Research aid only. Not financial advice. Probabilities are historical statistics, not guarantees."


# ---------------- data ----------------
def parse(txt):
    out = []
    for line in txt.splitlines():
        parts = [p.strip() for p in line.replace("|", ",").split(",") if p.strip()]
        if not parts:
            continue
        s, ex = parts[0].upper(), (parts[1] if len(parts) > 1 else "NASDAQ")
        suf = "" if "." in s else EXCH.get(ex.lower(), "")
        out.append((f"{s}{suf}", f"{s} ({ex})"))
    return out


@st.cache_data(ttl=300, show_spinner=False)
def get_res(symbol, interval, L, drop):
    d = yf.Ticker(symbol).history(period=PERIOD[interval], interval=interval, auto_adjust=True)
    if d is None or d.empty:
        return None
    d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    if d.index.tz is not None:
        d.index = d.index.tz_localize(None)
    if drop and len(d) > 60:
        d = d.iloc[:-1]
    if len(d) < 60:
        return None
    res = smc.analyze(d, L)
    res["intraday"] = interval in INTRADAY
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


def make_chart(res, bars, o):
    df, n = res["df"], res["n"]
    lab = df.index.strftime("%Y-%m-%d %H:%M" if res["intraday"] else "%Y-%m-%d").tolist()
    s = max(0, n - bars)
    G, R = "38,166,154", "239,83,80"
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[.62, .19, .19], vertical_spacing=.02)
    fig.add_trace(go.Candlestick(x=lab, open=df.open, high=df.high, low=df.low, close=df.close, name="Price",
                                 increasing_line_color="#26a69a", decreasing_line_color="#ef5350"), 1, 1)
    fig.add_trace(go.Bar(x=lab, y=df.volume, marker_color=np.where(df.close >= df.open, "#26a69a", "#ef5350"),
                         name="Volume"), 2, 1)
    fig.add_trace(go.Scatter(x=lab, y=df.rsi, name="RSI", line=dict(width=1)), 3, 1)
    for y in (30, 70):
        fig.add_hline(y=y, row=3, col=1, line_dash="dot", line_width=1)

    if o["ob"]:
        for ob in [x for x in res["obs"] if (x["broke"] or n) >= s][-10:]:
            rect(fig, lab[ob["idx"]], lab[ob["broke"] or n - 1], ob["bottom"], ob["top"],
                 G if ob["dir"] == 1 else R, .15 if ob["broke"] else .3,
                 f"{'Bull' if ob['dir'] == 1 else 'Bear'} OB ({ob['status']})")
    if o["fvg"]:
        for f in [x for x in res["fvgs"] if x["status"] != "filled" and x["idx"] >= s - 50][-10:]:
            rect(fig, lab[f["idx"] - 2], lab[n - 1], f["bottom"], f["top"], "66,133,244" if f["dir"] == 1 else "255,167,38",
                 .2, "FVG" + (" (partial)" if f["status"] == "partial" else ""))
    if o["struct"]:
        for e in [x for x in res["events"] if x["idx"] >= s][-14:]:
            fig.add_shape(type="line", x0=lab[e["origin"]], x1=lab[e["idx"]], y0=e["level"], y1=e["level"],
                          line=dict(dash="dot", width=1, color="#888"), row=1, col=1)
            fig.add_annotation(x=lab[(e["origin"] + e["idx"]) // 2], y=e["level"], text=e["type"], showarrow=False,
                               yshift=9 if e["dir"] == 1 else -9, font=dict(size=9, color="#26a69a" if e["dir"] == 1 else "#ef5350"),
                               row=1, col=1)
        for P, col, sym, yk in ((res["ph"], "#ef5350", "triangle-down", "high"), (res["pl"], "#26a69a", "triangle-up", "low")):
            P = [p for p in P if p["idx"] >= s]
            fig.add_trace(go.Scatter(x=[lab[p["idx"]] for p in P], y=[p["price"] for p in P], mode="markers",
                                     marker=dict(symbol=sym, size=7, color=col), name=f"Swing {yk}", showlegend=False), 1, 1)
    if o["liq"]:
        for p in [x for x in res["pools"] if x["status"] == "active" and x["idx"] >= s - 100][-8:]:
            fig.add_shape(type="line", x0=lab[p["idx"]], x1=lab[n - 1], y0=p["price"], y1=p["price"],
                          line=dict(dash="dash", width=1, color="#ab47bc"), row=1, col=1)
            fig.add_annotation(x=lab[n - 1], y=p["price"], text=p["side"], showarrow=False, xanchor="right",
                               font=dict(size=9, color="#ab47bc"), row=1, col=1)
        for e in res["eq"][-6:]:
            fig.add_annotation(x=lab[e["i1"]], y=e["price"], text=e["kind"], showarrow=False, font=dict(size=9, color="#ab47bc"),
                               yshift=9 if e["kind"] == "EQH" else -9, row=1, col=1)
        for sw in [x for x in res["sweeps"] if x["idx"] >= s][-6:]:
            fig.add_annotation(x=lab[sw["idx"]], y=float(df.high.iloc[sw["idx"]] if sw["dir"] == -1 else df.low.iloc[sw["idx"]]),
                               text="sweep", showarrow=True, arrowhead=2, ay=-25 if sw["dir"] == -1 else 25,
                               font=dict(size=9), row=1, col=1)
    fb = res["fib"]
    if o["fib"] and fb:
        for r, v in fb["levels"].items():
            fig.add_shape(type="line", x0=lab[fb["i0"]], x1=lab[n - 1], y0=v, y1=v,
                          line=dict(width=1, color="#ffb300" if r in (.618, .786, .705) else "#9e9e9e", dash="dot"), row=1, col=1)
            fig.add_annotation(x=lab[n - 1], y=v, text=f"{r * 100:.1f}%  {v:.2f}", showarrow=False, xanchor="left",
                               font=dict(size=9, color="#ffb300"), row=1, col=1)
    if o["pat"]:
        for name, d in smc.PATTERN_DIR.items():
            idx = [i for i in np.flatnonzero(res["pats"][name].values) if i >= s]
            if idx:
                fig.add_trace(go.Scatter(x=[lab[i] for i in idx], y=[df.low.iloc[i] * .997 if d == 1 else df.high.iloc[i] * 1.003 for i in idx],
                                         mode="markers+text", text=[name.split()[0][:4]] * len(idx), textfont=dict(size=8),
                                         marker=dict(symbol="circle", size=5, color="#26a69a" if d == 1 else "#ef5350"),
                                         name=name, textposition="bottom center" if d == 1 else "top center"), 1, 1)
    vis = df.iloc[s:]
    span = vis.high.max() - vis.low.min()
    fig.update_yaxes(range=[vis.low.min() - .04 * span, vis.high.max() + .04 * span], row=1, col=1)
    fig.update_xaxes(type="category", range=[s - .5, n + 6], nticks=8, rangeslider_visible=False)
    fig.update_layout(height=780, margin=dict(l=10, r=10, t=10, b=10), xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.02), dragmode="pan")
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


def build_report(label, tf, htf, sl, sh, pr, bt, sc, lq, rt, ai):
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
    st.header("Watchlist")
    wl = st.text_area("TICKER, EXCHANGE per line", "AAPL, NASDAQ\nSHOP, TSX\nRY, TSX", height=110,
                      help="Exchanges: NYSE, NASDAQ, TSX, TSXV, CSE, LSE, XETRA, PARIS, NSE, BSE, ASX, HKEX, TOKYO, SINGAPORE. "
                           "Or type the Yahoo ticker directly (e.g. BRK-B, RCI-B.TO).")
    items = parse(wl)
    if not items:
        st.stop()
    names = dict((b, a) for a, b in items)
    label = st.selectbox("Analyse", list(names))
    symbol = names[label]
    tf = st.selectbox("Timeframe (candle size)", list(TF), index=3)
    N = st.number_input("Forecast horizon (bars)", 2, 100, 10)
    L = st.slider("Swing sensitivity (bars each side)", 2, 15, 5)
    bars = st.slider("Bars shown", 60, 500, 200)
    drop = st.checkbox("Ignore latest (unfinished) bar", True)
    st.subheader("Chart layers")
    o = dict(ob=st.checkbox("Order blocks", True), fvg=st.checkbox("Fair value gaps", True),
             struct=st.checkbox("BOS / CHoCH / swings", True), liq=st.checkbox("Liquidity & sweeps", True),
             fib=st.checkbox("Fibonacci", True), pat=st.checkbox("Candle patterns", False))
    st.subheader("AI (Gemini, free tier)")
    try:
        key0 = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        key0 = ""
    gkey = st.text_input("API key", key0, type="password")
    gmodel = st.text_input("Model", "gemini-2.5-flash")

st.title(f"SMC Dashboard: {label}")
st.caption(DISCLAIMER)

with st.spinner("Loading data..."):
    res = get_res(symbol, tf, L, drop)
    htf = HTF[tf]
    hres = get_res(symbol, htf, L, drop)
if res is None:
    st.error(f"No data for {symbol} on {tf}. Check the ticker/exchange, or the timeframe's history limit.")
    st.stop()

sl = smc.summarize(res)
sh = smc.summarize(hres) if hres else dict(trend="n/a", price_zone="n/a")
pr, bt, sc = smc.forward_probs(res, N), smc.backtest(res, N), smc.scenario(res)
lq_f = get_fund(symbol)
lq = liquidity(res["df"], lq_f["info"])
rt = fin_ratios(lq_f)

t1, t2, t3, t4, t5, t6 = st.tabs(["Chart + SMC", "Probabilities & backtest", "Liquidity", "News & financials", "SMC report", "Watchlist scan"])

with t1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Trend ({tf})", sl["trend"])
    c2.metric(f"Trend ({htf})", sh["trend"])
    c3.metric("Price zone", sl["price_zone"], None if sl["range_position"] is None else f"{sl['range_position'] * 100:.0f}% of range", delta_color="off")
    c4.metric("RSI", sl["rsi"])
    st.plotly_chart(make_chart(res, bars, o), use_container_width=True)
    if res["fib"]:
        fb = res["fib"]
        st.caption(f"Fibonacci leg: {'up' if fb['up'] else 'down'} from {fb['lo']:.2f} to {fb['hi']:.2f}. OTE zone (61.8 to 78.6%): "
                   f"{min(fb['levels'][.618], fb['levels'][.786]):.2f} to {max(fb['levels'][.618], fb['levels'][.786]):.2f}")
    if sc:
        st.info(f"Mechanical scenario: **{sc['side']}** from {sc['zone'][0]} to {sc['zone'][1]}, invalidation {sc['invalidation']}, target {sc['target']}, R:R {sc['rr']}")

with t2:
    st.subheader(f"Next {N} bars: historical statistics for this stock and timeframe")
    a, b, c = st.columns(3)
    a.metric("P(up), all history", pct(pr.get("p_up_all")), f"n={pr['n_all']}", delta_color="off")
    b.metric("P(up), same trend + zone", pct(pr.get("p_up_cond")), f"n={pr.get('n_cond', 0)}", delta_color="off")
    if "vol_band_1sigma" in pr:
        c.metric("1-sigma range", f"{pr['vol_band_1sigma'][0]:.2f} to {pr['vol_band_1sigma'][1]:.2f}")
    if "pct10_50_90" in pr:
        p = pr["pct10_50_90"]
        st.write(f"Typical {N}-bar move: 10th pct {p[0] * 100:.1f}%, median {p[1] * 100:.1f}%, 90th pct {p[2] * 100:.1f}%")
    st.subheader("Setup backtest (entry at next bar's open, no costs)")
    if len(bt):
        st.dataframe(bt, use_container_width=True, hide_index=True)
    st.caption("Read 'Edge' against the 95% interval: if the interval overlaps the baseline, the setup shows no proven edge. "
               "Fewer than 30 signals is too small to trust. Overlapping signals can overstate confidence. Fees and slippage are not included.")

with t3:
    a, b, c, d = st.columns(4)
    a.metric("Liquidity score", lq["score"])
    b.metric("Avg volume (20 bars)", f"{lq['avg_volume_20']:,.0f}")
    c.metric("Avg dollar volume", f"{lq['avg_dollar_volume_20']:,.0f}")
    d.metric("Bid-ask spread", "n/a" if lq["spread_pct"] is None else f"{lq['spread_pct']:.3f}%")
    fig = go.Figure(go.Bar(x=lq["hist"], y=lq["mid"], orientation="h", marker_color="#5c6bc0"))
    fig.add_hline(y=lq["poc"], line_color="#ffb300", annotation_text="POC")
    fig.update_layout(height=420, title="Volume profile (last 200 bars)", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.write(f"Value area (70%): {lq['val']:.2f} to {lq['vah']:.2f}")
    st.subheader("Chart liquidity pools (unswept swing highs/lows)")
    pools = pd.DataFrame([p for p in res["pools"] if p["status"] == "active"])
    if len(pools):
        pools["distance %"] = ((pools.price / sl["price"] - 1) * 100).round(2)
        st.dataframe(pools[["side", "price", "distance %"]].sort_values("distance %"), hide_index=True)
    st.subheader("Company financial liquidity")
    st.json({k: v for k, v in rt.items()})

with t4:
    st.subheader("News")
    for nw in lq_f["news"]:
        st.markdown(f"**[{nw['title']}]({nw['url']})**  \n{nw['source'] or ''}  \n{(nw['summary'] or '')[:300]}")
    if not lq_f["news"]:
        st.write("No news returned by the free source.")
    for k, t in (("income", "Income statement"), ("balance", "Balance sheet"), ("cashflow", "Cash flow")):
        st.subheader(t)
        if lq_f[k] is not None and not lq_f[k].empty:
            st.dataframe(lq_f[k].head(25))
        else:
            st.write("Not available.")
    st.caption("Filings: US companies on SEC EDGAR (sec.gov/edgar). Canadian companies on SEDAR+ (sedarplus.ca).")

with t5:
    key = f"ai_{symbol}_{tf}_{N}"
    if st.button("Generate AI interpretation (Gemini)"):
        if not gkey:
            st.warning("Add a Gemini API key in the sidebar.")
        else:
            payload = dict(symbol=label, timeframe=tf, higher_timeframe=htf, ltf=sl, htf=sh, probabilities=pr,
                           backtest=bt.iloc[:, :10].head(12).to_dict("records") if len(bt) else [], scenario=sc,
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
    rep = build_report(label, tf, htf, sl, sh, pr, bt, sc, lq, rt, st.session_state.get(key))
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
