"""Rebuild the bot's daily NAS GEX levels for past dates (backfill), using the SAME maths as cme_auto.py.

Downloads NQ options + NQ futures definitions and statistics (open interest + settlements) from Databento
month by month, then replays one "bot run" per trading day at RUN_UTC (default 06:00 UTC) using only data
that was published before that moment (no look-ahead).

Output (committed to the repo + uploaded as an artifact):
  gex_history.csv  one row per day: flip, call wall, put wall, POS/NEG levels, 0DTE big-OI strikes, gamma regime
  gex_history.txt  same days as TradingView paste lines:  2024-03-05 FLIP ...; PUT ...; CALL ...; FUT CME_MINI:NQH2024

Env: DATABENTO_API_KEY, START (YYYY-MM-DD), END (YYYY-MM-DD), MAX_COST (USD, default 50), RUN_UTC (HH:MM, default 06:00)
"""
import json, math, os, sys, tempfile
import numpy as np, pandas as pd
import databento as db
from cme_auto import DATASET, PRODUCTS, GEX_DAYS, retry, gamma, implied, trading_years, pick_levels

NAME = "NAS"
P = PRODUCTS[NAME]
BAND = 0.12
START = pd.Timestamp(os.environ.get("START", "2023-01-01"), tz="UTC")
END = pd.Timestamp(os.environ.get("END", "2026-12-12"), tz="UTC")
MAX_COST = float(os.environ.get("MAX_COST", "50"))
RUN_UTC = os.environ.get("RUN_UTC", "06:00")
UNDEF = 9.0e18


def client():
    k = os.environ.get("DATABENTO_API_KEY")
    if not k:
        sys.exit("DATABENTO_API_KEY missing (GitHub secret)")
    return db.Historical(k)


CACHE = "gexcache"


def cfile(kw):
    tag = "-".join(x.replace(".", "") for x in kw["symbols"])
    return os.path.join(CACHE, f"{kw['schema']}_{kw['start']:%Y%m%d}_{kw['end']:%Y%m%d}_{tag}.parquet")


def cached(kw):
    return os.path.exists(cfile(kw)) or os.path.exists(cfile(kw) + ".empty")


def months(a, b):
    out, cur = [], a.normalize().replace(day=1)
    while cur < b:
        nxt = cur + pd.offsets.MonthBegin(1)
        out.append((max(cur, a), min(nxt, b)))
        cur = nxt
    return out


def chunks(lst, n):
    return [lst[i:i + n] for i in range(0, len(lst), n)]


def s_(x):
    return x.decode(errors="ignore").rstrip("\x00") if isinstance(x, (bytes, np.bytes_)) else str(x)


def main():
    c = client()
    prods = json.load(open("products.json"))[NAME]
    parents = [f"{a}.OPT" for a in prods] + [f"{P['root']}.FUT"]
    # Data must start a little before START so the first days have OI / settlements and listings
    # definitions are re-sent every session and OI/settlements are looked up 5 days back → a 7-day lead-in is enough
    d0 = START - pd.Timedelta(days=int(os.environ.get("LEAD_DAYS", "7")))
    reqs = []
    for schema in ("definition", "statistics"):
        for (a, b) in months(d0, END + pd.Timedelta(days=1)):
            for grp in chunks(parents, 4):
                reqs.append(dict(schema=schema, symbols=grp, stype_in="parent", start=a, end=b))

    # 1) price everything first
    os.makedirs(CACHE, exist_ok=True)
    total, ok = 0.0, []
    def price(kw):
        if cached(kw):
            return 0.0                      # already downloaded in an earlier run → free
        return retry(lambda: c.metadata.get_cost(dataset=DATASET, **kw), "cost")
    for kw in reqs:
        try:
            total += price(kw); ok.append(kw)
        except db.BentoClientError:
            # one code in the group did not exist yet → try each code on its own
            for sym in kw["symbols"]:
                k1 = {**kw, "symbols": [sym]}
                try:
                    total += price(k1); ok.append(k1)
                except db.BentoClientError as e:
                    print(f"skip {kw['schema']} {sym} {kw['start']:%Y-%m}: {str(e)[:80]}")
    print(f"[cache] {sum(cached(k) for k in ok)} of {len(ok)} chunks already downloaded (free)")
    print(f"[cost] TOTAL for {len(ok)} requests: ${total:.2f} (cap ${MAX_COST:.0f})")
    if total > MAX_COST:
        sys.exit(f"Stopped: backfill would cost ${total:.2f} (> MAX_COST ${MAX_COST}). Raise MAX_COST or shorten START.")

    # 2) download month by month, keep only what the GEX maths needs
    defs, stats = [], []
    tmp = tempfile.mkdtemp()
    for i, kw in enumerate(ok):
        cf = cfile(kw)
        if os.path.exists(cf + ".empty"):
            continue
        if os.path.exists(cf):
            (defs if kw["schema"] == "definition" else stats).append(pd.read_parquet(cf))
            print(f"{i + 1}/{len(ok)} {kw['schema']} {kw['start']:%Y-%m} {kw['symbols']} (cached)")
            continue
        path = os.path.join(tmp, "chunk.dbn")

        def dl():
            if os.path.exists(path):
                os.remove(path)             # a dropped stream leaves a partial file behind
            return c.timeseries.get_range(dataset=DATASET, path=path, **kw)
        try:
            retry(dl, "get_range")
        except db.BentoClientError as e:
            print(f"skip {kw['schema']} {kw['symbols']}: {str(e)[:90]}")
            continue
        part = []
        store = db.DBNStore.from_file(path)
        for arr in store.to_ndarray(count=2_000_000):
            if len(arr) == 0:
                continue
            if kw["schema"] == "definition":
                part.append(pd.DataFrame({
                    "iid": arr["instrument_id"].astype(np.int64),
                    "ts": arr["ts_recv"].astype(np.int64),
                    "sym": [s_(x) for x in arr["raw_symbol"]],
                    "cls": [s_(x) for x in arr["instrument_class"]],
                    "strike": np.where(arr["strike_price"] >= UNDEF, np.nan, arr["strike_price"] / 1e9),
                    "exp": arr["expiration"].astype(np.int64),
                    "asset": [s_(x) for x in arr["asset"]],
                    "und": [s_(x) for x in arr["underlying"]],
                }).drop_duplicates(["iid", "sym"]))
            else:
                m = np.isin(arr["stat_type"], (3, 9))
                a = arr[m]
                part.append(pd.DataFrame({
                    "ts": a["ts_recv"].astype(np.int64),
                    "ref": a["ts_ref"].astype(np.int64),
                    "iid": a["instrument_id"].astype(np.int64),
                    "st": a["stat_type"].astype(np.int8),
                    "price": np.where(a["price"] >= UNDEF, np.nan, a["price"] / 1e9),
                    "qty": a["quantity"].astype(np.float64),
                }))
        os.remove(path)
        if part:
            df = pd.concat(part)
            df.to_parquet(cf)                   # saved → a later run will not pay for this chunk again
            (defs if kw["schema"] == "definition" else stats).append(df)
        else:
            open(cf + ".empty", "w").close()
        print(f"{i + 1}/{len(ok)} {kw['schema']} {kw['start']:%Y-%m} {kw['symbols']}")

    # instrument ids can be recycled by CME years later → keep one row per (id, symbol); only one is active on a given day
    D = pd.concat(defs).sort_values("ts").groupby(["iid", "sym"]).first().reset_index()
    D["exp"] = pd.to_datetime(D["exp"], utc=True)
    D["listed"] = pd.to_datetime(D["ts"], utc=True)
    S = pd.concat(stats).sort_values("ts").reset_index(drop=True)
    S.loc[S.qty > 1e9, "qty"] = np.nan
    ts = S["ts"].values
    print(f"{len(D)} instruments, {len(S)} OI/settlement records")

    FUT = D[D["cls"] == "F"]
    OPT = D[D["asset"].isin(prods) & D["cls"].isin(["C", "P"])]

    rows, lines = [], []
    days = pd.bdate_range(START, END, tz="UTC")
    hh, mm = map(int, RUN_UTC.split(":"))
    for day in days:
        now = day + pd.Timedelta(hours=hh, minutes=mm)
        lo = np.searchsorted(ts, (now - pd.Timedelta(days=5)).value)
        hi = np.searchsorted(ts, now.value, side="right")
        W = S.iloc[lo:hi]
        if W.empty:
            continue
        oi = W[W.st == 9].groupby("iid").last()
        st = W[W.st == 3].groupby("iid").last()
        # futures reference price (median settle of listed NQ futures)
        fr = FUT[FUT["sym"].str.match(rf"^{P['root']}[FGHJKMNQUVXZ]\d$") & (FUT["exp"] > now) & (FUT["listed"] <= now)]
        sym2iid = dict(zip(fr["sym"], fr["iid"]))
        fpx = st["price"].reindex(fr["iid"]).dropna()
        if fpx.empty:
            continue
        ref = float(fpx.median())
        o = OPT[(OPT["listed"] <= now) & (OPT["exp"] > now) & (OPT["exp"] < now + pd.Timedelta(days=GEX_DAYS))
                & (OPT["strike"] > ref * (1 - BAND)) & (OPT["strike"] < ref * (1 + BAND))]
        o = o.drop_duplicates("iid", keep="last").set_index("iid")
        if o.empty:
            continue
        o["oi"] = oi["qty"].reindex(o.index).fillna(0)
        o["settle"] = st["price"].reindex(o.index)
        exps = []
        for (exp, und), g in o.groupby(["exp", "und"]):
            fi = sym2iid.get(und)
            if fi is None or fi not in st.index or pd.isna(st.loc[fi, "price"]):
                continue
            F = float(st.loc[fi, "price"])
            sdt = pd.to_datetime(st.loc[fi, "ref"], utc=True)
            tset = sdt.normalize() + pd.Timedelta(P["settle_utc"] + ":00")
            T = trading_years(tset, exp)
            g = g.dropna(subset=["settle"])
            if g.empty:
                continue
            K = g.iloc[(g.strike - F).abs().argsort()].strike.iloc[0]
            c_ = g[(g.strike == K) & (g.cls == "C")].settle
            p_ = g[(g.strike == K) & (g.cls == "P")].settle
            legs, tgt = [], 0.0
            if len(c_): legs.append(True); tgt += float(c_.iloc[0])
            if len(p_): legs.append(False); tgt += float(p_.iloc[0])
            if not legs or tgt <= 0:
                continue
            s = implied(tgt, F, K, T, legs)
            exps.append(dict(exp=exp, und=und, F=F, ty=trading_years(now, exp), vol=s))
        if not exps:
            continue
        ex = pd.DataFrame(exps).sort_values("exp")
        front = ex.iloc[0]
        F0 = float(front.F)
        vmap = {(r.exp, r.und): r for r in ex.itertuples()}
        live = [(r, vmap.get((r.exp, r.und))) for r in o.itertuples()]
        live = [(r, e) for r, e in live if e is not None and r.oi > 0]
        if not live:
            continue
        rws = [(r.strike, r.oi * gamma(e.F, r.strike, e.vol, e.ty) * P["mult"] * e.F * e.F * 0.01 if r.cls == "C" else 0.0,
                -r.oi * gamma(e.F, r.strike, e.vol, e.ty) * P["mult"] * e.F * e.F * 0.01 if r.cls == "P" else 0.0) for r, e in live]
        g = pd.DataFrame(rws, columns=["strike", "c", "p"]).groupby("strike").sum()
        g["net"] = g.c + g.p
        K = np.array([r.strike for r, e in live]); Wt = np.array([r.oi if r.cls == "C" else -r.oi for r, e in live])
        FE = np.array([e.F for r, e in live]); VO = np.array([e.vol for r, e in live]); TY = np.array([e.ty for r, e in live])

        def tot(Sx):
            Se = Sx + (FE - F0)
            sq = VO * np.sqrt(TY)
            d1 = (np.log(Se / K) + 0.5 * sq * sq) / sq
            gm = np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) / (Se * sq)
            return float(np.sum(Wt * gm * P["mult"] * Se * Se * 0.01))
        xs = np.linspace(F0 * 0.97, F0 * 1.03, 241)
        ys = [tot(x) for x in xs]
        flips = sorted([xs[i] - ys[i] * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i]) for i in range(len(xs) - 1)
                        if np.sign(ys[i]) != np.sign(ys[i + 1])], key=lambda q: abs(q - F0))[:2]
        callW, putW, pos, neg = pick_levels(g, F0)
        tod = o[(o.exp > now) & (o.exp <= now + pd.Timedelta(hours=24)) & (o.oi > 0)]
        big = list(tod.groupby("strike").oi.sum().sort_values(ascending=False).head(3).index) if len(tod) else []
        reg = "+" if tot(F0) > 0 else "-"
        pad = lambda L, n: (list(L) + [np.nan] * n)[:n]
        rows.append(dict(date=f"{day:%Y-%m-%d}", run_utc=f"{now:%Y-%m-%dT%H:%M}", fut=front.und, F0=round(F0, 2), reg=reg,
                         flip1=pad(flips, 2)[0], flip2=pad(flips, 2)[1], call=callW, put=putW,
                         **{f"pos{i+1}": v for i, v in enumerate(pad(pos, 3))}, **{f"neg{i+1}": v for i, v in enumerate(pad(neg, 3))},
                         **{f"exp{i+1}": v for i, v in enumerate(pad(big, 3))}))
        f = lambda x: f"{x:.2f}"
        m_ = str(front.und)
        tv = f"{P['tv']}:{m_[:-2]}{m_[-2]}202{m_[-1]}" if len(m_) >= 4 else "AUTO"
        lines.append(f"{day:%Y-%m-%d} " + "; ".join(x for x in [
            ("FLIP " + " ".join(f(x) for x in flips)) if flips else "", "PUT " + f(putW), "CALL " + f(callW),
            ("POS " + " ".join(f(x) for x in pos)) if pos else "", ("NEG " + " ".join(f(x) for x in neg)) if neg else "",
            f"FUT {tv}"] if x))
        if len(rows) % 50 == 0:
            print(f"... {day:%Y-%m-%d} done ({len(rows)} days)")

    out = pd.DataFrame(rows)
    out.to_csv("gex_history.csv", index=False)
    open("gex_history.txt", "w").write("\n".join(lines) + "\n")
    print(f"Saved {len(out)} days to gex_history.csv / gex_history.txt")

    # 3) sanity check against the live bot's own log (same days)
    try:
        log = [e for e in json.load(open("state.json"))["log"] if e["p"] == NAME]
        chk = []
        for e in log:
            d = pd.Timestamp(e["end"]).tz_convert("UTC").strftime("%Y-%m-%d")
            r = out[out.date == d]
            if len(r) and e["lv"].get("CALL"):
                chk.append((d, e["lv"]["CALL"][0], r.call.iloc[0], e["lv"]["PUT"][0], r.put.iloc[0],
                            (e["lv"].get("FLIP") or [np.nan])[0], r.flip1.iloc[0]))
        if chk:
            ck = pd.DataFrame(chk, columns=["date", "bot_call", "bf_call", "bot_put", "bf_put", "bot_flip", "bf_flip"])
            print("\nCheck vs live bot (same days):")
            print(ck.to_string(index=False))
            print(f"call wall match {np.mean(ck.bot_call == ck.bf_call):.0%} · put wall match {np.mean(ck.bot_put == ck.bf_put):.0%}"
                  f" · median flip gap {np.nanmedian(np.abs(ck.bot_flip - ck.bf_flip)):.0f} pts")
    except Exception as e:
        print("check vs bot skipped:", e)


if __name__ == "__main__":
    main()
