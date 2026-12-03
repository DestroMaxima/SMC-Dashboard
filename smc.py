"""Smart Money Concepts engine. Pure pandas/numpy.

Accuracy rules used everywhere:
- Swing pivots are only "known" L bars after they form (no lookahead / no repainting).
- Every signal is stamped at the bar where it became known (bar close).
- Backtests enter at the NEXT bar's open, never at the signal bar's close.
"""
from __future__ import annotations
from math import sqrt
import numpy as np
import pandas as pd

FIB = [0, 0.236, 0.382, 0.5, 0.618, 0.705, 0.786, 1]
EXT = [1.272, 1.618]
PATTERN_DIR = {"Hammer": 1, "Bullish engulfing": 1, "Morning star": 1,
               "Shooting star": -1, "Bearish engulfing": -1, "Evening star": -1}
TREND = {1: "Bullish", -1: "Bearish", 0: "Undefined"}


# ---------- indicators ----------
def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=1).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def candle_patterns(df):
    o, h, l, c = df.open, df.high, df.low, df.close
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    up = h - np.maximum(o, c)
    lo = np.minimum(o, c) - l
    down, upt = c.shift(1) < c.shift(4), c.shift(1) > c.shift(4)
    b2 = c.shift(2) - o.shift(2)
    p = pd.DataFrame(index=df.index)
    p["Doji"] = body <= 0.1 * rng
    p["Hammer"] = (lo >= 2 * body) & (up <= 0.25 * rng) & (body > 0) & down
    p["Shooting star"] = (up >= 2 * body) & (lo <= 0.25 * rng) & (body > 0) & upt
    p["Bullish engulfing"] = (c.shift(1) < o.shift(1)) & (c > o) & (c >= o.shift(1)) & (o <= c.shift(1))
    p["Bearish engulfing"] = (c.shift(1) > o.shift(1)) & (c < o) & (c <= o.shift(1)) & (o >= c.shift(1))
    small = body.shift(1) <= 0.3 * b2.abs()
    big = b2.abs() > 0.5 * rng.shift(2)
    p["Morning star"] = (b2 < 0) & big & small & (c > o) & (c > (o.shift(2) + c.shift(2)) / 2)
    p["Evening star"] = (b2 > 0) & big & small & (c < o) & (c < (o.shift(2) + c.shift(2)) / 2)
    return p.fillna(False).astype(bool)


# ---------- structure ----------
def pivots(df, L):
    h, l = df.high.values, df.low.values
    hi, lo = [], []
    for i in range(L, len(df) - L):
        wh, wl = h[i - L:i + L + 1], l[i - L:i + L + 1]
        if h[i] == wh.max() and wh.argmax() == L:
            hi.append(dict(idx=i, price=float(h[i]), confirm=i + L))
        if l[i] == wl.min() and wl.argmin() == L:
            lo.append(dict(idx=i, price=float(l[i]), confirm=i + L))
    return hi, lo


def analyze(df, L=5):
    df = df.copy()
    df["atr"], df["rsi"] = atr(df), rsi(df.close)
    n = len(df)
    o, h, l, c, a = (df[k].values for k in ("open", "high", "low", "close", "atr"))
    ph, pl = pivots(df, L)
    ch = {p["confirm"]: p for p in ph}
    cl = {p["confirm"]: p for p in pl}

    trend = np.zeros(n, int)
    zone = np.full(n, np.nan)
    events, obs = [], []
    cur, sh, sl = 0, None, None
    for t in range(n):
        if t in ch:
            sh = dict(ch[t], broken=False)
        if t in cl:
            sl = dict(cl[t], broken=False)
        if sh and not sh["broken"] and c[t] > sh["price"]:
            typ = "CHoCH" if cur == -1 else "BOS"
            events.append(dict(idx=t, type=typ, dir=1, level=sh["price"], origin=sh["idx"]))
            start = sl["idx"] if sl else max(0, t - 50)
            cand = [i for i in range(start, t) if c[i] < o[i]]
            if cand:
                i = min(cand, key=lambda k: l[k])
                if not any(x["dir"] == 1 and x["idx"] == i for x in obs):
                    obs.append(dict(dir=1, idx=i, top=float(h[i]), bottom=float(l[i]), formed=t, cause=typ))
            sh["broken"], cur = True, 1
        elif sl and not sl["broken"] and c[t] < sl["price"]:
            typ = "CHoCH" if cur == 1 else "BOS"
            events.append(dict(idx=t, type=typ, dir=-1, level=sl["price"], origin=sl["idx"]))
            start = sh["idx"] if sh else max(0, t - 50)
            cand = [i for i in range(start, t) if c[i] > o[i]]
            if cand:
                i = max(cand, key=lambda k: h[k])
                if not any(x["dir"] == -1 and x["idx"] == i for x in obs):
                    obs.append(dict(dir=-1, idx=i, top=float(h[i]), bottom=float(l[i]), formed=t, cause=typ))
            sl["broken"], cur = True, -1
        trend[t] = cur
        if sh and sl and sh["price"] > sl["price"]:
            zone[t] = (c[t] - sl["price"]) / (sh["price"] - sl["price"])

    for ob in obs:  # mitigation status
        ob.update(status="fresh", touch=None, broke=None)
        for j in range(ob["formed"] + 1, n):
            if ob["dir"] == 1:
                if c[j] < ob["bottom"]:
                    ob.update(status="broken", broke=j); break
                if l[j] <= ob["top"] and ob["touch"] is None:
                    ob.update(status="tested", touch=j)
            else:
                if c[j] > ob["top"]:
                    ob.update(status="broken", broke=j); break
                if h[j] >= ob["bottom"] and ob["touch"] is None:
                    ob.update(status="tested", touch=j)

    fvgs = []
    for i in range(2, n):
        if l[i] > h[i - 2] and (l[i] - h[i - 2]) > 0.1 * a[i]:
            fvgs.append(dict(dir=1, idx=i, bottom=float(h[i - 2]), top=float(l[i])))
        elif h[i] < l[i - 2] and (l[i - 2] - h[i]) > 0.1 * a[i]:
            fvgs.append(dict(dir=-1, idx=i, bottom=float(h[i]), top=float(l[i - 2])))
    for f in fvgs:
        f.update(status="open", touch=None, filled=None)
        for j in range(f["idx"] + 1, n):
            if f["dir"] == 1:
                if l[j] <= f["bottom"]:
                    f.update(status="filled", filled=j); break
                if l[j] < f["top"] and f["touch"] is None:
                    f.update(status="partial", touch=j)
            else:
                if h[j] >= f["top"]:
                    f.update(status="filled", filled=j); break
                if h[j] > f["bottom"] and f["touch"] is None:
                    f.update(status="partial", touch=j)

    pools, sweeps = [], []
    for p in ph:
        st = "active"
        for j in range(p["confirm"] + 1, n):
            if h[j] > p["price"]:
                if c[j] < p["price"]:
                    sweeps.append(dict(idx=j, dir=-1, level=p["price"], side="buy-side")); st = "swept"
                else:
                    st = "broken"
                break
        pools.append(dict(side="buy-side", price=p["price"], idx=p["idx"], status=st))
    for p in pl:
        st = "active"
        for j in range(p["confirm"] + 1, n):
            if l[j] < p["price"]:
                if c[j] > p["price"]:
                    sweeps.append(dict(idx=j, dir=1, level=p["price"], side="sell-side")); st = "swept"
                else:
                    st = "broken"
                break
        pools.append(dict(side="sell-side", price=p["price"], idx=p["idx"], status=st))

    tol, eq = 0.25 * float(np.nanmedian(a)), []
    for P, kind, fn in ((ph, "EQH", max), (pl, "EQL", min)):
        rec = P[-20:]
        for x in range(len(rec)):
            for y in range(x + 1, len(rec)):
                if abs(rec[x]["price"] - rec[y]["price"]) <= tol:
                    eq.append(dict(kind=kind, i0=rec[x]["idx"], i1=rec[y]["idx"],
                                   price=fn(rec[x]["price"], rec[y]["price"])))

    fib = None
    if ph and pl and ph[-1]["price"] > pl[-1]["price"]:
        H, Lw = ph[-1], pl[-1]
        hi, lo = H["price"], Lw["price"]
        up = Lw["idx"] < H["idx"]
        fib = dict(up=up, hi=hi, lo=lo, i0=min(H["idx"], Lw["idx"]),
                   levels={r: (hi - r * (hi - lo) if up else lo + r * (hi - lo)) for r in FIB},
                   ext={e: (lo + e * (hi - lo) if up else hi - e * (hi - lo)) for e in EXT})

    pats = candle_patterns(df)
    sig = []
    for e in events:
        sig.append((f"{'Bull' if e['dir'] == 1 else 'Bear'} {e['type']}", e["idx"], e["dir"]))
    for ob in obs:
        t = ob["touch"]
        if t is not None and ((ob["dir"] == 1 and c[t] >= ob["bottom"]) or (ob["dir"] == -1 and c[t] <= ob["top"])):
            sig.append((f"{'Bull' if ob['dir'] == 1 else 'Bear'} order block: first retest", t, ob["dir"]))
    for f in fvgs:
        t = f["touch"]
        if t is not None and ((f["dir"] == 1 and c[t] >= f["bottom"]) or (f["dir"] == -1 and c[t] <= f["top"])):
            sig.append((f"{'Bull' if f['dir'] == 1 else 'Bear'} FVG: first retest", t, f["dir"]))
    for s in sweeps:
        sig.append((f"{'Bull' if s['dir'] == 1 else 'Bear'} liquidity sweep", s["idx"], s["dir"]))
    for name, d in PATTERN_DIR.items():
        for t in np.flatnonzero(pats[name].values):
            sig.append((f"Candle: {name}", int(t), d))

    return dict(df=df, L=L, n=n, trend=trend, zone=zone, events=events, obs=obs, fvgs=fvgs,
                pools=pools, sweeps=sweeps, eq=eq, fib=fib, pats=pats, signals=sig, ph=ph, pl=pl)


# ---------- statistics ----------
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return cen - half, cen + half


def fwd_returns(df, N):
    """Return from NEXT bar's open to close N bars ahead, aligned to the signal bar."""
    o, c, n = df.open.values, df.close.values, len(df)
    r = np.full(n, np.nan)
    for t in range(n - N):
        r[t] = c[t + N] / o[t + 1] - 1
    return r


def backtest(res, N):
    df, r = res["df"], fwd_returns(res["df"], N)
    by = {}
    for name, t, d in res["signals"]:
        by.setdefault(name, []).append((t, d))
    rows = []
    for name, lst in by.items():
        d = lst[0][1]
        rs = np.array([r[t] * d for t, _ in lst if not np.isnan(r[t])])
        valid = r[~np.isnan(r)] * d
        if len(rs) == 0:
            continue
        k, n = int((rs > 0).sum()), len(rs)
        lo, hi = wilson(k, n)
        base = float((valid > 0).mean())
        rows.append({"Setup": name, "Direction": "Long" if d == 1 else "Short", "Signals": n,
                     "Hit rate %": round(100 * k / n, 1), "95% CI low": round(100 * lo, 1),
                     "95% CI high": round(100 * hi, 1), "Baseline hit %": round(100 * base, 1),
                     "Edge (pp)": round(100 * (k / n - base), 1),
                     "Avg return %": round(100 * rs.mean(), 2), "Median %": round(100 * np.median(rs), 2),
                     "Reliable (n>=30 and CI above baseline)": bool(n >= 30 and lo > base)})
    out = pd.DataFrame(rows)
    return out.sort_values("Signals", ascending=False).reset_index(drop=True) if len(out) else out


def forward_probs(res, N):
    df, r = res["df"], fwd_returns(res["df"], N)
    ok = ~np.isnan(r)
    out = dict(horizon_bars=N, n_all=int(ok.sum()))
    if ok.sum() < 20:
        return out
    out["p_up_all"] = float((r[ok] > 0).mean())
    out["pct10_50_90"] = [float(np.percentile(r[ok], q)) for q in (10, 50, 90)]
    z = res["zone"]
    side = lambda x: np.where(np.isnan(x), 0, np.where(x > 0.5, 1, -1))
    m = ok & (res["trend"] == res["trend"][-1]) & (side(z) == side(z)[-1])
    out["n_cond"] = int(m.sum())
    if m.sum() >= 20:
        out["p_up_cond"] = float((r[m] > 0).mean())
        out["cond_pct10_50_90"] = [float(np.percentile(r[m], q)) for q in (10, 50, 90)]
    lr = np.log(df.close).diff().dropna().tail(250)
    sig = float(lr.std() * sqrt(N))
    px = float(df.close.iloc[-1])
    out["vol_band_1sigma"] = [px * float(np.exp(-sig)), px * float(np.exp(sig))]
    return out


# ---------- summaries ----------
def _near(items, price, key_lo, key_hi, k=3):
    items = sorted(items, key=lambda x: min(abs(x[key_lo] - price), abs(x[key_hi] - price)))
    return items[:k]


def summarize(res):
    df = res["df"]
    price, a = float(df.close.iloc[-1]), float(df.atr.iloc[-1])
    z = res["zone"][-1]
    zl = "n/a" if np.isnan(z) else ("Premium" if z > 0.5 else "Discount")
    ob = [o for o in res["obs"] if o["status"] != "broken"]
    fv = [f for f in res["fvgs"] if f["status"] != "filled"]
    pools = [p for p in res["pools"] if p["status"] == "active"]
    fmt = lambda d, lo="bottom", hi="top": {k: (round(v, 4) if isinstance(v, float) else v)
                                            for k, v in d.items() if k in ("dir", "bottom", "top", "status", "price", "side", lo, hi)}
    last = df.index[-1]
    pats = [n for n in PATTERN_DIR if res["pats"][n].iloc[-3:].any()]
    return dict(
        price=round(price, 4), atr=round(a, 4), rsi=round(float(df.rsi.iloc[-1]), 1),
        trend=TREND[int(res["trend"][-1])], price_zone=zl,
        range_position=None if np.isnan(z) else round(float(z), 3),
        last_events=[dict(type=e["type"], dir="bull" if e["dir"] == 1 else "bear", level=round(e["level"], 4),
                          bars_ago=res["n"] - 1 - e["idx"]) for e in res["events"][-4:]],
        nearest_order_blocks=[fmt(o) for o in _near(ob, price, "bottom", "top")],
        nearest_open_fvgs=[fmt(f) for f in _near(fv, price, "bottom", "top")],
        active_liquidity_pools=[fmt(p) for p in _near(pools, price, "price", "price", 4)],
        recent_sweeps=[dict(side=s["side"], level=round(s["level"], 4), bars_ago=res["n"] - 1 - s["idx"])
                       for s in res["sweeps"][-3:]],
        candle_patterns_last3=pats, last_bar=str(last),
        fib=None if not res["fib"] else dict(
            leg="up" if res["fib"]["up"] else "down", high=round(res["fib"]["hi"], 4), low=round(res["fib"]["lo"], 4),
            levels={str(k): round(v, 4) for k, v in res["fib"]["levels"].items()}))


def scenario(res):
    df = res["df"]
    price, a = float(df.close.iloc[-1]), float(df.atr.iloc[-1])
    tr = int(res["trend"][-1])
    if tr == 0:
        return None
    zones = [x for x in res["obs"] if x["status"] != "broken" and x["dir"] == tr]
    zones += [x for x in res["fvgs"] if x["status"] != "filled" and x["dir"] == tr]
    pools = [p for p in res["pools"] if p["status"] == "active"]
    if tr == 1:
        zs = [z for z in zones if z["top"] <= price]
        if not zs:
            return None
        z = max(zs, key=lambda x: x["top"])
        tg = [p["price"] for p in pools if p["side"] == "buy-side" and p["price"] > price]
        if not tg:
            return None
        entry, stop, target = z["top"], z["bottom"] - 0.2 * a, min(tg)
        side = "Long"
    else:
        zs = [z for z in zones if z["bottom"] >= price]
        if not zs:
            return None
        z = min(zs, key=lambda x: x["bottom"])
        tg = [p["price"] for p in pools if p["side"] == "sell-side" and p["price"] < price]
        if not tg:
            return None
        entry, stop, target = z["bottom"], z["top"] + 0.2 * a, max(tg)
        side = "Short"
    risk = abs(entry - stop)
    return dict(side=side, zone=[round(z["bottom"], 4), round(z["top"], 4)], entry=round(entry, 4),
                invalidation=round(stop, 4), target=round(target, 4),
                rr=round(abs(target - entry) / risk, 2) if risk > 0 else None)


# ---------- timeframe regrouping ----------
def regroup(d, how):
    """Build custom candles from a finer Yahoo interval.
    ("intra", k): k hourly bars per session day (2h, 4h, 12h)
    ("wk", k): k weekly bars, anchored so the NEWEST bar is complete (bi-weekly)
    ("year", 1): calendar years from monthly bars
    """
    kind, k = how
    agg = dict(open="first", high="max", low="min", close="last", volume="sum")
    if kind == "intra":
        day = d.index.normalize()
        keys = [day.values, (d.groupby(day).cumcount() // k).values]
    elif kind == "wk":
        n = len(d)
        keys = [(n - 1 - np.arange(n)) // k]
    else:
        keys = [d.index.year.values]
    g = d.groupby(keys, sort=True)
    out = g.agg(agg)
    out.index = pd.DatetimeIndex(d.index.to_series().groupby(keys, sort=True).first().values)
    if kind == "wk":  # drop the oldest group if incomplete
        size = g.size().values
        out = out[size == k]
    return out.sort_index()
